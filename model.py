import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
import numpy as np
import math

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
#DEVICE = 'cpu'



class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()

        self.fc1 = nn.Linear(128, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 128)
        self.drop = nn.Dropout(0.3)

    def forward(self, x):
        x = x.reshape(-1,128)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = x.reshape(-1,128)
        return x


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()

        # 断言法：kernel_size必须为3或7
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        # 三元操作：如果kernel_size的值等于7，则padding被设置为3；否则（即kernel_size的值为3），padding被设置为1。
        padding = 3 if kernel_size == 7 else 1
        # 定义一个卷积层，输入通道数为2，输出通道数为1
        self.conv1 = nn.Conv1d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # (N, C, H, W)，dim=1沿着通道维度C，计算张量的平均值和最大值
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        # 将平均值和最大值在通道维度上拼接
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class se_block(nn.Module):
    def __init__(self, channel, ratio=4):
        super(se_block, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
                nn.Linear(channel, channel // ratio, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(channel // ratio, channel, bias=False),
                nn.Sigmoid()
        )

    def forward(self, x):#x例如[batch,8,240]
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b,c)#[batch,8]
        y = self.fc(y).view(b,c,1)
        return x * y

class EmbeddingCNN(nn.Module):

    def __init__(self, init_weights=True):
        super(EmbeddingCNN, self).__init__()

        self.BN0 = nn.BatchNorm1d(16)
        self.se0 = se_block(16)
        self.sa0 = SpatialAttention()

        self.BN11 = nn.BatchNorm1d(32)
        self.BN12 = nn.BatchNorm1d(32)
        self.BN13 = nn.BatchNorm1d(32)
        self.BN14 = nn.BatchNorm1d(32)
        self.BN15 = nn.BatchNorm1d(32)
        self.sa1 = SpatialAttention()
        self.conv11 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=4, stride=2, padding=1)
        self.conv12 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=4, stride=2, padding=1)
        self.conv13 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.conv14 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.conv15 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=3, stride=1, padding=1)

        self.BN21 = nn.BatchNorm1d(64)
        self.BN22 = nn.BatchNorm1d(64)
        self.BN23 = nn.BatchNorm1d(64)
        self.BN24 = nn.BatchNorm1d(64)
        self.BN25 = nn.BatchNorm1d(64)
        self.sa2 = SpatialAttention()
        self.conv21 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=4, stride=2, padding=1)
        self.conv22 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=4, stride=2, padding=1)
        self.conv23 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv24 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv25 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)

        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x):
        x = self.BN0(x)
        attention_value0 = self.sa0(x)
        x = x.mul(attention_value0)
        x = self.se0(x)

        x1 = F.leaky_relu(self.BN11(self.conv11(x)))
        x1 = F.leaky_relu(self.BN13(self.conv13(x1)))
        x1 = F.leaky_relu(self.BN14(self.conv14(x1)))
        x1 = F.leaky_relu(self.BN15(self.conv15(x1)))
        x = x1 + self.BN12(self.conv12(x))


        x1 = F.leaky_relu(self.BN21(self.conv21(x)))
        x1 = F.leaky_relu(self.BN23(self.conv23(x1)))
        x1 = F.leaky_relu(self.BN24(self.conv24(x1)))
        x1 = F.leaky_relu(self.BN25(self.conv25(x1)))
        x = x1 + self.BN22(self.conv22(x))
        #x = self.dropout(x)
        x = x.reshape(-1, 64 * 2)
        return x

d_model = 32  # Embedding Size
d_ff = 64 # FeedForward dimension
d_k = d_v = 16  # dimension of K(=Q), V
#n_layers = 6  # number of Encoder of Decoder Layer
n_heads = 16  # number of heads in Multi-Head Attention

class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super(ScaledDotProductAttention, self).__init__()

    def forward(self, Q, K, V):
        '''
        Q: [batch_size, n_heads, len_q, d_k]
        K: [batch_size, n_heads, len_k, d_k]
        V: [batch_size, n_heads, len_v(=len_k), d_v]
        attn_mask: [batch_size, n_heads, seq_len, seq_len]
        '''
        scores = torch.matmul(Q, K.transpose(-1, -2)) / np.sqrt(d_k)  # scores : [batch_size, n_heads, len_q, len_k]
        attn = nn.Softmax(dim=-1)(scores)
        context = torch.matmul(attn, V)  # [batch_size, n_heads, len_q, d_v]
        return context, attn

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super(MultiHeadAttention, self).__init__()
        self.W_Q = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_K = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_V = nn.Linear(d_model, d_v * n_heads, bias=False)
        self.fc = nn.Linear(n_heads * d_v, d_model, bias=False)

    def forward(self, input_Q, input_K, input_V):
        '''
        input_Q: [batch_size, len_q, d_model]
        input_K: [batch_size, len_k, d_model]
        input_V: [batch_size, len_v(=len_k), d_model]
        attn_mask: [batch_size, seq_len, seq_len]
        '''

        residual, batch_size = input_Q, input_Q.size(0)
        # (B, S, D) -proj-> (B, S, D_new) -split-> (B, S, H, W) -trans-> (B, H, S, W)
        Q = self.W_Q(input_Q).view(batch_size, -1, n_heads, d_k).transpose(1,2)  # Q: [batch_size, n_heads, len_q, d_k]
        K = self.W_K(input_K).view(batch_size, -1, n_heads, d_k).transpose(1,2)  # K: [batch_size, n_heads, len_k, d_k]
        V = self.W_V(input_V).view(batch_size, -1, n_heads, d_v).transpose(1,2)  # V: [batch_size, n_heads, len_v(=len_k), d_v]

        # context: [batch_size, n_heads, len_q, d_v], attn: [batch_size, n_heads, len_q, len_k]
        context, attn = ScaledDotProductAttention()(Q, K, V)
        context = context.transpose(1, 2).reshape(batch_size, -1, n_heads * d_v) # context: [batch_size, len_q, n_heads * d_v]
        output = self.fc(context) # [batch_size, len_q, d_model]
        return nn.LayerNorm(d_model).cuda()(output + residual), attn


class NodeUpdateNetwork(nn.Module):
    def __init__(self,
                 in_features,
                 num_features,
                 ratio=[2, 1],
                 dropout=0.0):
        super(NodeUpdateNetwork, self).__init__()
        # set size
        self.in_features = in_features
        self.num_features_list = [num_features * r for r in ratio]
        self.dropout = dropout

        # layers
        layer_list = OrderedDict()
        for l in range(len(self.num_features_list)):

            layer_list['conv{}'.format(l)] = nn.Conv1d(
                in_channels=self.num_features_list[l - 1] if l > 0 else self.in_features * 3,
                out_channels=self.num_features_list[l],
                kernel_size=1,
                bias=False)
            layer_list['norm{}'.format(l)] = nn.BatchNorm1d(num_features=self.num_features_list[l],
                                                            )
            layer_list['relu{}'.format(l)] = nn.LeakyReLU()

            if self.dropout > 0 and l == (len(self.num_features_list) - 1):
                layer_list['drop{}'.format(l)] = nn.Dropout1d(p=self.dropout)

        self.network = nn.Sequential(layer_list)

    def forward(self, node_feat, edge_feat):
        # get size
        num_tasks = node_feat.size(0)
        num_data = node_feat.size(1)

        # get eye matrix (batch_size x 2 x num_samples x num_samples)
        diag_mask = 1.0 - torch.eye(num_data).unsqueeze(0).unsqueeze(0).repeat(num_tasks, 2, 1, 1).to(DEVICE)

        # set diagonal as zero and normalize, edge_feat是batch_size x 2 x num_samples x num_samples
        edge_feat = F.normalize(edge_feat * diag_mask, p=1, dim=-1)

        # compute attention and aggregate (batch_size, 2 x num_samples, num_samples) * (batch_size, num_samples, feature_size),得到了(batch_size, 2 x num_samples, feature_size)
        aggr_feat = torch.bmm(torch.cat(torch.split(edge_feat, 1, 1), 2).squeeze(1), node_feat)
        '''
        特征聚合:
        aggr_feat.split(num_samples, 1): 这个操作将aggr_feat沿其第二维（索引为1的维度）分割成多个块，每个块的大小为num_samples。
        这里的num_samples对应于图中的节点数。因为aggr_feat的形状是[batch_size, 2 x num_samples, feature_size]，分割后，你会得到一个形状为[batch_size, num_samples, 
        feature_size]的张量列表，列表中有两个元素，分别对应两组加权特征。
        特征合并:
        torch.cat(aggr_feat.split(num_samples, 1), -1): 接着，这些分割后的特征块沿最后一个维度（即特征维度）拼接起来，结果是一个形状为[batch_size, num_samples, 
        2*feature_size]的张量。这样做是为了将两组特征合并为一个更丰富的特征表示。与原始节点特征结合:
        torch.cat([node_feat, ...], -1): 然后，将这个合并后的特征张量与原始的节点特征node_feat沿最后一个维度拼接。由于node_feat的形状为[batch_size, num_samples, feature_size]，
        拼接后得到的新特征张量形状为[batch_size, num_samples, 3*feature_size]，即原始特征与两组加权特征合并的结果。
        维度调整:
        .transpose(1, 2): 最后，对结果张量进行转置操作，交换第二和第三维度。这是为了使得特征张量的布局符合后续处理的需要，转置后的形状变为[batch_size, 3*feature_size, num_samples]。
        '''
        node_feat = torch.cat([node_feat, torch.cat(aggr_feat.split(num_data, 1), -1)], -1).transpose(1, 2)

        # non-linear transform,输入[batch_size, 3*feature_size, num_samples,1],输出[batch_size, num_samples, num_feature]
        node_feat = self.network(node_feat).transpose(1, 2)

        return node_feat

class EdgeUpdateNetwork(nn.Module):
    def __init__(self,
                 in_features,
                 num_features,
                 ratio=[2, 2, 1, 1],
                 separate_dissimilarity=False,
                 dropout=0.0):
        super(EdgeUpdateNetwork, self).__init__()
        # set size
        self.in_features = in_features
        self.num_features_list = [num_features * r for r in ratio]
        self.separate_dissimilarity = separate_dissimilarity
        self.dropout = dropout

        # layers
        layer_list = OrderedDict()
        for l in range(len(self.num_features_list)):
            # set layer
            layer_list['conv{}'.format(l)] = nn.Conv2d(in_channels=self.num_features_list[l-1] if l > 0 else self.in_features,
                                                       out_channels=self.num_features_list[l],
                                                       kernel_size=1,
                                                       bias=False)
            layer_list['norm{}'.format(l)] = nn.BatchNorm2d(num_features=self.num_features_list[l],
                                                            )
            layer_list['relu{}'.format(l)] = nn.LeakyReLU()

            if self.dropout > 0:
                layer_list['drop{}'.format(l)] = nn.Dropout2d(p=self.dropout)

        layer_list['conv_out'] = nn.Conv2d(in_channels=self.num_features_list[-1],
                                           out_channels=1,
                                           kernel_size=1)
        self.sim_network = nn.Sequential(layer_list)

        if self.separate_dissimilarity:
            # layers
            layer_list = OrderedDict()
            for l in range(len(self.num_features_list)):
                # set layer
                layer_list['conv{}'.format(l)] = nn.Conv2d(in_channels=self.num_features_list[l-1] if l > 0 else self.in_features,
                                                           out_channels=self.num_features_list[l],
                                                           kernel_size=1,
                                                           bias=False)
                layer_list['norm{}'.format(l)] = nn.BatchNorm2d(num_features=self.num_features_list[l],
                                                                )
                layer_list['relu{}'.format(l)] = nn.LeakyReLU()

                if self.dropout > 0:
                    layer_list['drop{}'.format(l)] = nn.Dropout(p=self.dropout)

            layer_list['conv_out'] = nn.Conv2d(in_channels=self.num_features_list[-1],
                                               out_channels=1,
                                               kernel_size=1)
            self.dsim_network = nn.Sequential(layer_list)
        self.mha = MultiHeadAttention()

    def forward(self, node_feat, edge_feat):
        # compute abs(x_i, x_j)
        node_feat, _ = self.mha(node_feat, node_feat, node_feat)
        x_i = node_feat.unsqueeze(2)
        x_j = torch.transpose(x_i, 1, 2)
        x_ij = torch.abs(x_i - x_j)
        x_ij = torch.transpose(x_ij, 1, 3)

        # compute similarity/dissimilarity (batch_size x feat_size x num_samples x num_samples)
        sim_val = F.sigmoid(self.sim_network(x_ij))#(batch_size x 1 x num_samples x num_samples)

        if self.separate_dissimilarity:
            dsim_val = F.sigmoid(self.dsim_network(x_ij))
        else:
            dsim_val = 1.0 - sim_val#(batch_size x 1 x num_samples x num_samples)

        diag_mask = 1.0 - torch.eye(node_feat.size(1)).unsqueeze(0).unsqueeze(0).repeat(node_feat.size(0), 2, 1, 1).to(DEVICE)#(batch_size x 2 x num_samples x num_samples)
        edge_feat = edge_feat * diag_mask#(batch_size x 1 x num_samples x num_samples)
        merge_sum = torch.sum(edge_feat, -1, True)#(batch_size,1,num_samples,1)
        # set diagonal as zero and normalize
        edge_feat = F.normalize(torch.cat([sim_val, dsim_val], 1) * edge_feat, p=1, dim=-1) * merge_sum#(batch_size x 2 x num_samples x num_samples)
        #下一步得到[batch_size, 2, num_samples, num_samples]
        force_edge_feat = torch.cat((torch.eye(node_feat.size(1)).unsqueeze(0), torch.zeros(node_feat.size(1), node_feat.size(1)).unsqueeze(0)), 0).unsqueeze(0).repeat(node_feat.size(0), 1, 1, 1).to(DEVICE)
        edge_feat = edge_feat + force_edge_feat
        edge_feat = edge_feat + 1e-6
        #最后仍然是[batch_size, 2, num_samples, num_samples]
        edge_feat = edge_feat / torch.sum(edge_feat, dim=1).unsqueeze(1).repeat(1, 2, 1, 1)

        return node_feat, edge_feat

class GraphNetwork(nn.Module):
    def __init__(self,
                 in_features,
                 node_features,
                 edge_features,
                 num_layers,
                 dropout=0.0):
        super(GraphNetwork, self).__init__()
        # set size
        self.in_features = in_features
        self.node_features = node_features
        self.edge_features = edge_features
        self.num_layers = num_layers
        self.dropout = dropout

        # for each layer
        for l in range(self.num_layers):
            # set edge to node
            edge2node_net = NodeUpdateNetwork(in_features=self.in_features if l == 0 else self.node_features,
                                              num_features=self.node_features,
                                              dropout=self.dropout if l < self.num_layers-1 else 0.0)

            # set node to edge
            node2edge_net = EdgeUpdateNetwork(in_features=self.node_features,
                                              num_features=self.edge_features,
                                              separate_dissimilarity=False,
                                              dropout=self.dropout if l < self.num_layers-1 else 0.0)

            self.add_module('edge2node_net{}'.format(l), edge2node_net)
            self.add_module('node2edge_net{}'.format(l), node2edge_net)

    # forward
    def forward(self, node_feat, edge_feat):
        # for each layer
        edge_feat_list = []
        for l in range(self.num_layers):
            # (1) edge to node
            node_feat = self._modules['edge2node_net{}'.format(l)](node_feat, edge_feat)

            # (2) node to edge
            node_feat, edge_feat = self._modules['node2edge_net{}'.format(l)](node_feat, edge_feat)

            # save edge feature
            edge_feat_list.append(edge_feat)

        # if tt.arg.visualization:
        #     for l in range(self.num_layers):
        #         ax = sns.heatmap(tt.nvar(edge_feat_list[l][0, 0, :, :]), xticklabels=False, yticklabels=False, linewidth=0.1,  cmap="coolwarm",  cbar=False, square=True)
        #         ax.get_figure().savefig('./visualization/edge_feat_layer{}.png'.format(l))

        return edge_feat_list

