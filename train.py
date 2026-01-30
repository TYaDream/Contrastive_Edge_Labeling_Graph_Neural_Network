import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import self_Dataset
from model import EmbeddingCNN, GraphNetwork, MLP
from utils import *
import numpy as np
import random
import numpy as np

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed) # CPU
    torch.cuda.manual_seed(seed) # GPU
    torch.cuda.manual_seed_all(seed) # All GPU
    os.environ['PYTHONHASHSEED'] = str(seed) # 禁止hash随机化
    torch.backends.cudnn.deterministic = True # 确保每次返回的卷积算法是确定的
    torch.backends.cudnn.benchmark = False # True的话会自动寻找最适合当前配置的高效算法，来达到优化运行效率的问题。False保证实验结果可复现

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
#DEVICE = 'cpu'

loss_list = []
def train(parameter):
    # 设置训练参数
    num_ways = parameter['num_ways_train']
    num_shots = parameter['num_shots_train']
    num_queries_train = parameter['num_queries_train']
    learning_rate = parameter['learning_rate']
    train_episode = parameter['train_episode']
    train_folder_name = parameter['train_folder_name']
    meta_training = parameter['meta_training']
    train_batch_size = parameter['train_batch_size']
    use_late = parameter['use_late']

    #text记录运行信息
    text = ''

    num_all_supports = num_shots * num_ways
    num_all_queries = num_queries_train * num_ways
    num_all_samples = num_all_supports + num_all_queries

    # 加载数据集
    train_dataset = self_Dataset(num_ways=num_ways, num_shots_per_class=num_shots, num_queries_per_class=num_queries_train, folder_name=train_folder_name)
    train_dataloader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=False)

    # 初始化模型
    cnn_query_model = EmbeddingCNN().to(DEVICE)
    cnn_key_model = EmbeddingCNN().to(DEVICE)
    gnn_model = GraphNetwork(in_features=128, node_features=32, edge_features=32, num_layers=6,dropout=0.2).to(DEVICE)

    if use_late:
        cnn_query_model.load_state_dict(torch.load('cnn_query_model.txt'))
        cnn_key_model.load_state_dict(torch.load('cnn_key_model.txt'))
        gnn_model.load_state_dict(torch.load('gnn_model.txt'))

    if parameter['test'] != True:
        cnn_key_model.load_state_dict(cnn_query_model.state_dict())
    # 初始化优化器
    cnn_query_model_optim = torch.optim.Adam(cnn_query_model.parameters(), lr=learning_rate)
    cnn_key_model_optim = torch.optim.Adam(cnn_key_model.parameters(), lr=learning_rate)
    gnn_model_optim = torch.optim.Adam(gnn_model.parameters(), lr=learning_rate)
    cnn_query_scheduler = torch.optim.lr_scheduler.StepLR(cnn_query_model_optim, step_size=20, gamma=0.98)
    cnn_key_scheduler = torch.optim.lr_scheduler.StepLR(cnn_key_model_optim, step_size=20, gamma=0.98)
    gnn_scheduler = torch.optim.lr_scheduler.StepLR(gnn_model_optim, step_size=20, gamma=0.98)

    # 定义损失函数
    edge_loss = nn.BCELoss(reduction='none').to(DEVICE)

    support_edge_mask = torch.eye(num_all_supports * 2, num_all_supports * 2).to(DEVICE)
    # support_edge_mask[:, :num_all_supports, :num_all_supports] = 1
    # support_edge_mask[:, num_all_supports:, num_all_supports:] = 1
    query_edge_mask = 1 - support_edge_mask
    evaluation_mask = torch.ones(train_batch_size, num_all_supports * 2, num_all_supports * 2).to(DEVICE)

    support_edge_mask_2 = torch.eye(num_all_supports * 2, num_all_supports * 2).to(DEVICE)
    query_edge_mask_2 = 1 - support_edge_mask_2  # support_num都是0，query_num都是1
    evaluation_mask_2 = torch.ones(train_batch_size, num_all_supports * 2, num_all_supports * 2).to(DEVICE)

    # 开始训练
    text = text + "Training..." + '\n'
    print("Training...")
    for episode in range(train_episode):
        data = train_dataloader.__iter__().__next__()
        [support_data, support_label, query_data, query_label] = data
        # 将数据转换为张量并移动到设备上
        support_data = support_data.to(torch.float32).to(DEVICE)

        support_label = support_label.to(torch.float32).to(DEVICE)
        support_label_2 = torch.arange(support_label.shape[1]).unsqueeze(0).repeat(support_label.shape[0], 1)
        query_data = query_data.to(torch.float32).to(DEVICE)
        query_label = query_label.to(torch.float32).to(DEVICE)

        data1 = train_dataloader.__iter__().__next__()
        [support_data1, support_label, query_data, query_label] = data1
        # 将数据转换为张量并移动到设备上
        support_data1 = support_data1.to(torch.float32).to(DEVICE)
        data2 = train_dataloader.__iter__().__next__()
        [support_data2, support_label, query_data, query_label] = data2
        # 将数据转换为张量并移动到设备上
        support_data2 = support_data2.to(torch.float32).to(DEVICE)

        support_data = swap_dim2(support_data)
        support_data1 = swap_dim2(support_data1)
        support_data2 = swap_dim2(support_data2)

        support_key_data = support_data * 0.9 + support_data1 * 0.1
        support_query_data = support_data * 0.8 + support_data1 * 0.2

        temp_num = support_key_data.shape[1]

        full_label = torch.cat([support_label_2, support_label_2], 1).to(torch.float32).to(DEVICE)
        full_edge = label2edge(full_label).to(torch.float32)

        # 生成初始边
        init_edge_ss = full_edge.clone()
        init_edge_ss[:, 0, :, :] = 0.5
        init_edge_ss[:, 1, :, :] = 0.5
        for i in range(num_all_supports * 2):
            init_edge_ss[:, 0, i, i] = 1
            init_edge_ss[:, 1, i, i] = 0

        # 编码数据
        support_key_data = [cnn_key_model(data.squeeze(0)).unsqueeze(0) for data in support_key_data.chunk(support_key_data.size(0), dim=0)]
        support_key_data = torch.cat(support_key_data, dim=0)
        support_query_data = [cnn_query_model(data.squeeze(0)).unsqueeze(0) for data in support_query_data.chunk(support_query_data.size(0), dim=0)]
        support_query_data = torch.cat(support_query_data, dim=0)
        support_key_data = support_key_data.detach()
        full_data = torch.cat([support_key_data, support_query_data], 1).to(torch.float32).to(DEVICE)

        # 预测边
        full_logit_layers_ss = gnn_model(node_feat=full_data, edge_feat=init_edge_ss)

        # 计算边损失#full_edge_loss_layers是一个列表，包含多个形状为(num_tasks x 2 x num_samples x num_samples)的向量,每一个full_logit_layer是torch.Size([train_batch_size, 2, num, num])
        full_edge_loss_layers_ss = [edge_loss((1 - full_logit_layer[:, 0]), (1 - full_edge[:, 0])) for
                                    full_logit_layer in full_logit_layers_ss]

        pos_query_edge_loss_layers_ss = [
            torch.sum(
                full_edge_loss_layer * query_edge_mask * full_edge[:, 0] * evaluation_mask) / torch.sum(
                query_edge_mask * full_edge[:, 0] * evaluation_mask) for full_edge_loss_layer in
            full_edge_loss_layers_ss]
        neg_query_edge_loss_layers_ss = [
            torch.sum(full_edge_loss_layer * query_edge_mask * (
                    1 - full_edge[:, 0]) * evaluation_mask) / torch.sum(
                query_edge_mask * (1 - full_edge[:, 0]) * evaluation_mask) for full_edge_loss_layer in
            full_edge_loss_layers_ss]
        query_edge_loss_layers_ss = [pos_query_edge_loss_layer + neg_query_edge_loss_layer for
                                     (pos_query_edge_loss_layer, neg_query_edge_loss_layer) in
                                     zip(pos_query_edge_loss_layers_ss, neg_query_edge_loss_layers_ss)]
        total_loss_layers_ss = query_edge_loss_layers_ss
        # 更新模型
        total_loss_ss = []
        for l in range(len(total_loss_layers_ss) - 1):
            total_loss_ss += [total_loss_layers_ss[l].view(-1) * 0.5]
        total_loss_ss += [total_loss_layers_ss[-1].view(-1) * 1.0]
        total_loss_ss = torch.mean(torch.cat(total_loss_ss, 0))

        total_loss = total_loss_ss #* 0.5 + total_loss_ss_2 * 0.5
        cnn_query_model.zero_grad()
        gnn_model.zero_grad()
        total_loss.backward(retain_graph=True)
        cnn_query_model_optim.step()
        gnn_model_optim.step()
        cnn_query_scheduler.step()
        gnn_scheduler.step()

        if parameter['test'] == False:
            with torch.no_grad():  # 关闭梯度计算
                for cnn_key_param, cnn_query_param in zip(cnn_key_model.parameters(), cnn_query_model.parameters()):
                    cnn_key_param.data = 0.99 * cnn_key_param.data + 0.01 * cnn_query_param.data

        torch.save(cnn_query_model.state_dict(), 'cnn_query_model.txt')
        torch.save(cnn_key_model.state_dict(), 'cnn_key_model.txt')
        torch.save(gnn_model.state_dict(), 'gnn_model.txt')

        if (episode + 1) % 10 == 0:
            text = text + "episode:" + str(episode + 1) + "loss" + str(total_loss.data.data) + '\n'
            print("episode:", episode + 1, "loss", total_loss.data.data)
        if (episode + 1) % 50 == 0 or episode == 0:

            # 测试模型
            accr = test(parameter, cnn_key_model, gnn_model)
            text = text + 'query_edge_accr:' + str(accr['query_edge_accr']) + '\n'
            text = text + 'query_node_accr:' + str(accr['query_node_accr']) + '\n'

    return  accr,text
def test(parameter, cnn_model, gnn_model):
    #cnn_model.eval()
    gnn_model.eval()
    with torch.no_grad():
        # 设置测试参数
        num_ways = parameter['num_ways_test']
        num_shots = parameter['num_shots_test']
        num_queries_test = parameter['num_queries_test']
        test_folder_name = parameter['test_folder_name']
        num_unlabeled = parameter['num_unlabeled']
        test_batch_size = parameter['test_batch_size']
        transductive = parameter['transductive']

        num_all_supports = num_ways * num_shots
        num_all_queries_test = num_ways * num_queries_test
        num_all_samples = num_all_supports + num_all_queries_test

        support_edge_mask = torch.zeros(test_batch_size, num_all_samples, num_all_samples).to(DEVICE)
        support_edge_mask[:, :num_all_supports, :num_all_supports] = 1
        query_edge_mask = 1 - support_edge_mask
        evaluation_mask = torch.ones(test_batch_size, num_all_samples, num_all_samples).to(DEVICE)

        # for semi-supervised setting, ignore unlabeled support sets for evaluation
        for c in range(num_ways):
            evaluation_mask[:, ((c + 1) * num_shots - num_unlabeled):(c + 1) * num_shots, :num_all_supports] = 0
            evaluation_mask[:, :num_all_supports, ((c + 1) * num_shots - num_unlabeled):(c + 1) * num_shots] = 0

        # 初始化变量
        query_edge_losses = []
        query_edge_accrs = []
        query_node_accrs = []

        # 加载数据集
        test_dataset = self_Dataset(num_ways=num_ways, num_shots_per_class=num_shots, num_queries_per_class=num_queries_test, folder_name=test_folder_name)
        test_dataloader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=False)

        # 测试模型
        data = test_dataloader.__iter__().__next__()
        [support_data, support_label, query_data, query_label] = data
        # 将数据转换为张量并移动到设备上
        support_data = support_data.to(torch.float32).to(DEVICE)
        support_label = support_label.to(torch.float32).to(DEVICE)
        query_data = query_data.to(torch.float32).to(DEVICE)
        query_label = query_label.to(torch.float32).to(DEVICE)

        # set as single data
        full_data = torch.cat([support_data, query_data], 1).to(DEVICE)
        full_label = torch.cat([support_label, query_label], 1).to(DEVICE)
        full_edge = label2edge(full_label)

        # set init edge
        init_edge = full_edge.clone()
        init_edge[:, :, num_all_supports:, :] = 0.5
        init_edge[:, :, :, num_all_supports:] = 0.5

        for i in range(num_queries_test):
            init_edge[:, 0, num_all_supports + i, num_all_supports + i] = 1.0
            init_edge[:, 1, num_all_supports + i, num_all_supports + i] = 0.0

        # for semi-supervised setting,
        for c in range(num_ways):
            init_edge[:, :, ((c + 1) * num_shots - num_unlabeled):(c + 1) * num_shots, :num_all_supports] = 0.5
            init_edge[:, :, :num_all_supports, ((c + 1) * num_shots - num_unlabeled):(c + 1) * num_shots] = 0.5

        # (1) encode data
        full_data = [cnn_model(data.squeeze(0)) for data in full_data.chunk(full_data.size(0), dim=0)]
        full_data = torch.stack(full_data, dim=0)
        # (2) predict edge logit (consider only the last layer logit, num_tasks x 2 x num_samples x num_samples)

        if transductive:
            full_logit_all = gnn_model(node_feat=full_data, edge_feat=init_edge)
            full_logit = full_logit_all[-1]
        else:
            evaluation_mask[:, num_all_supports:, num_all_supports:] = 0  # ignore query-query edges, since it is non-transductive setting

            full_logit = torch.zeros(test_batch_size, 2, num_all_samples, num_all_samples).to(DEVICE)

            # input_node_feat: (batch_size x num_queries) x (num_support + 1) x featdim
            # input_edge_feat: (batch_size x num_queries) x 2 x (num_support + 1) x (num_support + 1)
            support_data = full_data[:, :num_all_supports]  # batch_size x num_support x featdim
            query_data = full_data[:, num_all_supports:]  # batch_size x num_query x featdim
            support_data_tiled = support_data.unsqueeze(1).repeat(1, num_all_queries_test, 1,
                                                                  1)  # batch_size x num_queries x num_support x featdim
            support_data_tiled = support_data_tiled.view(test_batch_size * num_all_queries_test, num_all_supports,
                                                         -1)  # (batch_size x num_queries) x num_support x featdim
            query_data_reshaped = query_data.contiguous().view(test_batch_size * num_all_queries_test, -1).unsqueeze(
                1)  # (batch_size x num_queries) x 1 x featdim
            input_node_feat = torch.cat([support_data_tiled, query_data_reshaped],
                                        1)  # (batch_size x num_queries) x (num_support + 1) x featdim

            input_edge_feat = 0.5 * torch.ones(test_batch_size, 2, num_all_supports + 1, num_all_supports + 1).to(
                DEVICE)  # batch_size x 2 x (num_support + 1) x (num_support + 1)

            input_edge_feat[:, :, :num_all_supports, :num_all_supports] = init_edge[:, :, :num_all_supports,
                                                                  :num_all_supports]  # batch_size x 2 x (num_support + 1) x (num_support + 1)
            input_edge_feat = input_edge_feat.repeat(num_all_queries_test, 1, 1,
                                                     1)  # (batch_size x num_queries) x 2 x (num_support + 1) x (num_support + 1)

            # logit: (batch_size x num_queries) x 2 x (num_support + 1) x (num_support + 1)
            logit = gnn_model(node_feat=input_node_feat, edge_feat=input_edge_feat)[-1]

            logit = logit.view(test_batch_size, num_all_queries_test, 2, num_all_supports + 1, num_all_supports + 1)

            # batch_size x num_queries x 2 x (num_support + 1) x (num_support + 1)
            # logit --> full_logit (batch_size x 2 x num_samples x num_samples)
            full_logit[:, :, :num_all_supports, :num_all_supports] = logit[:, :, :, :num_all_supports, :num_all_supports].mean(1)
            full_logit[:, :, :num_all_supports, num_all_supports:] = logit[:, :, :, :num_all_supports, -1].transpose(1, 2).transpose(2,
                                                                                                                         3)
            full_logit[:, :, num_all_supports:, :num_all_supports] = logit[:, :, :, -1, :num_all_supports].transpose(1, 2)
        # (4) compute loss
        edge_loss = nn.BCELoss(reduction='none').to(DEVICE)
        full_edge_loss = edge_loss(1 - full_logit[:, 0], 1 - full_edge[:, 0])

        query_edge_loss = torch.sum(full_edge_loss * query_edge_mask * evaluation_mask) / torch.sum(
            query_edge_mask * evaluation_mask)

        # weighted loss for balancing pos/neg
        pos_query_edge_loss = torch.sum(
            full_edge_loss * query_edge_mask * full_edge[:, 0] * evaluation_mask) / torch.sum(
            query_edge_mask * full_edge[:, 0] * evaluation_mask)
        neg_query_edge_loss = torch.sum(
            full_edge_loss * query_edge_mask * (1 - full_edge[:, 0]) * evaluation_mask) / torch.sum(
            query_edge_mask * (1 - full_edge[:, 0]) * evaluation_mask)
        query_edge_loss = pos_query_edge_loss + neg_query_edge_loss

        # compute accuracy
        full_edge_accr = hit(full_logit, 1 - full_edge[:, 0].long())
        query_edge_accr = torch.sum(full_edge_accr * query_edge_mask * evaluation_mask) / torch.sum(
            query_edge_mask * evaluation_mask)

        # compute node accuracy (num_tasks x num_quries x num_ways)
        query_node_pred = torch.bmm(full_logit[:, 0, num_all_supports:, :num_all_supports],
                                    one_hot_encode(num_ways,
                                                   support_label.long()))  # (num_tasks x num_quries x num_supports) * (num_tasks x num_supports x num_ways)
        query_node_accr = torch.eq(torch.max(query_node_pred, -1)[1],
                                   query_label.long().to(DEVICE)).float().mean()

        query_edge_losses += [query_edge_loss.item()]
        query_edge_accrs += [query_edge_accr.item()]
        query_node_accrs += [query_node_accr.item()]

        print('query_edge_accr:', np.mean(query_edge_accrs))
        print('query_node_accr:', np.mean(query_node_accrs))

        accr = {'query_edge_accr': np.mean(query_edge_accrs),
                'query_node_accr': np.mean(query_node_accrs)}
    cnn_model.train()
    gnn_model.train()
    return accr

def run(batch1,batch2,n1,n2,k1,k2,learning_rate,episode,use_late,transductive,test,u):
    parameter = {
        'num_ways_train': n1,#5
        'num_ways_test': n2,#5
        'num_shots_train': k1,#5
        'num_shots_test': k2,  # 5
        'num_queries_train': 5,
        'num_queries_test': u,
        'learning_rate': learning_rate,#0.008
        'train_episode': episode,#250
        'train_folder_name': 'E:\科研项目\漂移_度量网络\漂移_度量网络_代码\数据集\漂移数据csv5类\\batch'+str(batch1)+'.csv',
        'test_folder_name': 'E:\科研项目\漂移_度量网络\漂移_度量网络_代码\数据集\漂移数据csv5类\\batch'+str(batch2)+'.csv',
        'num_unlabeled': 0,
        'train_batch_size': 32,
        'test_batch_size': 64,
        'meta_training': False,
        'use_late': use_late,#False
        'transductive': transductive,#True
        'test':test,#False
    }

    set_seed(2048)
    accr, text = train(parameter)
    return accr['query_node_accr']

run(1,10,5,5,4,4,0.005,600,False,True,False,5)
#4
#4

#4
#4