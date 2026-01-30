import torch
import random
import numpy as np
import pandas as pd
from DistanceMetric import calculate_distance_multi_dims, calculate_distance
from copy import deepcopy
import sys

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
#DEVICE = 'cpu'
DEVICE = 'cpu'

def one_hot_encode(num_classes, class_idx):
    return torch.eye(num_classes)[class_idx].to(DEVICE)

def label2edge(label):
    # get size
    num_samples = label.size(1)

    # reshape
    label_i = label.unsqueeze(-1).repeat(1, 1, num_samples)
    label_j = label_i.transpose(1, 2)

    # compute edge
    edge = torch.eq(label_i, label_j).float().to(DEVICE)#[task,num_samples,num_samples]

    # expand
    edge = edge.unsqueeze(1)#[task,1,num_samples,num_samples]
    edge = torch.cat([edge, 1 - edge], 1)#[task,2,num_samples,num_samples]
    return edge

def hit(logit, label):
    pred = logit.max(1)[1]
    hit = torch.eq(pred, label).float()
    return hit

def one_hot_encode(num_classes, class_idx):
    return torch.eye(num_classes).to(DEVICE)[class_idx.to(DEVICE)]

def random_dim():
    # 创建原始列表
    # 创建原始列表
    original_list = list(range(16))
    # 将列表转换为4x4的二维数组
    array_2d = np.array_split(np.array(original_list), 4)
    # 对每一行（或列）进行随机重排
    for row in array_2d:
        np.random.shuffle(row)
    # 将重排后的二维数组重新展平为一维列表
    rearranged = torch.tensor(np.concatenate(array_2d))

    print(rearranged)
    return rearranged


def swap_dim(samples):
    batch_size, sample_num, dim_size, seq_len = samples.size()

    for i in range(batch_size):
        for j in range(sample_num):
            # 随机选择两个不同的列进行交换
            idx1, idx2 = torch.randperm(dim_size)[:2]

            # 交换这两个列
            samples[i, j, [idx1, idx2], :] = samples[i, j, [idx2, idx1], :]

    return samples


def swap_dim2(samples):
    batch_size, sample_num, dim_size, seq_len = samples.size()
    shuffled_x = torch.empty_like(samples)

    for i in range(batch_size):
        for j in range(sample_num):
            shuffle_indices = torch.randperm(dim_size)
            expanded_indices = shuffle_indices.unsqueeze(-1).expand(-1, seq_len).to(samples.device)
            shuffled_x[i, j] = torch.gather(samples[i, j], 0, expanded_indices)

    return shuffled_x


def swap_dim2_limit(samples):
    batch_size, sample_num, dim_size, seq_len = samples.size()

    # Create a random pair of indices to swap for each (batch_size, sample_num) element
    idx1 = torch.randint(dim_size, (batch_size, sample_num, 1, 1))
    idx2 = torch.randint(dim_size, (batch_size, sample_num, 1, 1))

    # Expand indices to cover the whole sequence length
    idx1 = idx1.expand(-1, -1, -1, seq_len)
    idx2 = idx2.expand(-1, -1, -1, seq_len)

    # Perform the swap
    samples_clone = samples.clone()  # Clone to avoid in-place operations
    for i in range(batch_size):
        for j in range(sample_num):
            temp = samples_clone[i, j, idx1[i, j], :].clone()
            samples_clone[i, j, idx1[i, j], :] = samples_clone[i, j, idx2[i, j], :]
            samples_clone[i, j, idx2[i, j], :] = temp

    return samples_clone

def perturb(samples):
    batch_size, sample_num, dim_size, seq_len = samples.size()

    # 扰动因子的值在1的附近，例如在0.9到1.1之间
    perturb_factor = 1 + (torch.rand(1, 1, dim_size, seq_len) - 0.5) * 0.4
    perturb_factor1 = perturb_factor.expand(batch_size, sample_num, -1, -1)

    # 通过乘法应用扰动因子
    samples = samples * perturb_factor1.to(DEVICE)

    return samples

def perturb2(samples,std_dev = 0.2, device=DEVICE):
    batch_size, sample_num, dim_size, seq_len = samples.size()

    # 使用均值为1，标准差为0.1的正态分布生成扰动因子
    mean = 1.0
    perturb_factor = torch.normal(mean, std_dev, size=(1, 1, dim_size, seq_len))

    # 扩展扰动因子以匹配样本的批次大小和样本数
    perturb_factor1 = perturb_factor.expand(batch_size, sample_num, -1, -1)

    # 将扰动因子应用于样本
    samples = samples * perturb_factor1.to(device)

    return samples

def perturb3(samples, std_dev = 0.03, device=DEVICE):
    batch_size, sample_num, dim_size, seq_len = samples.size()

    # 使用均值为1，标准差为0.1的正态分布生成扰动因子
    mean = 1.0
    perturb_factor = torch.normal(mean, std_dev, size=(batch_size, sample_num, dim_size, seq_len))

    # 将扰动因子应用于样本
    samples = samples * perturb_factor.to(device)

    return samples

def mask_random_elements(samples, p=0.2):#0.15
    """
    随机扣掉张量中一些元素的函数。

    参数:
    samples (torch.Tensor): 输入的张量，形状为 (batch_size, sample_num, dim_size, seq_len)
    p (float): 每个元素被扣掉的概率

    返回:
    torch.Tensor: 扣掉一些元素后的张量
    """
    # 创建一个与samples相同形状的随机张量
    random_mask = torch.rand(samples.shape) < p

    # 使用0来mask掉选中的元素
    samples_masked = samples.masked_fill(random_mask.to(DEVICE), 0)

    return samples_masked


# 计算欧拉距离
def calcDis(dataSet, centroids, k):
    clalist = []
    for data in dataSet:
        diff = np.tile(data, (k, 1)) - centroids  # 相减
        squaredDiff = diff ** 2  # 平方
        squaredDist = np.sum(squaredDiff, axis=1)  # 和
        distance = squaredDist ** 0.5  # 开根号
        clalist.append(distance)
    clalist = np.array(clalist)  # 返回一个每个点到质点的距离len(dataSet)*k的数组
    return clalist

# 计算质心

def classify(dataSet, centroids, k):
    # 计算样本到质心的距离
    clalist = calcDis(dataSet, centroids, k)

    # 分组并计算新的质心
    minDistIndices = np.argmin(clalist, axis=1)  # axis=1 表示求出每行的最小值的下标
    newCentroids_df = pd.DataFrame(dataSet).groupby(minDistIndices).mean()  # 分组并求均值

    # 初始化新的质心数组
    newCentroids = np.zeros_like(centroids)

    # 更新新的质心数组
    for idx in range(k):
        if idx in newCentroids_df.index:
            newCentroids[idx] = newCentroids_df.loc[idx].values
        else:
            newCentroids[idx] = centroids[idx]  # 保持原始质心位置不变
    # 计算变化量
    changed = newCentroids - centroids

    return changed, newCentroids

# 使用k-means分类
def kmeans(dataSet, k):
    # 随机取质心
    indices = np.random.choice(dataSet.shape[0], k, replace=False)
    centroids = dataSet[indices]

    # 更新质心 直到变化量全为0
    changed, newCentroids = classify(dataSet, centroids, k)
    while np.any(changed != 0):
        changed, newCentroids = classify(dataSet, newCentroids, k)

    centroids = sorted(newCentroids.tolist())  # 排序

    # 根据质心计算每个集群
    cluster = [[] for _ in range(k)]
    clalist = calcDis(dataSet, centroids, k)  # 调用欧拉距离
    minDistIndices = np.argmin(clalist, axis=1)
    for i, j in enumerate(minDistIndices):
        cluster[j].append(dataSet[i])

    return centroids, cluster

def swap_tensor(tensor1,tensor2):
    batch_size = tensor1.shape[0]
    samples_num = tensor1.shape[1]
    # 创建一个随机索引来选择要交换的样本
    indices_to_swap = np.random.choice(samples_num, size=int(samples_num / 2), replace=False)

    # 交换样本
    for batch_index in range(batch_size):
        for sample_index in indices_to_swap:
            tensor1[batch_index, sample_index, :, :], tensor2[batch_index, sample_index, :, :] = tensor2[batch_index, sample_index, :, :].clone(), tensor1[batch_index, sample_index, :, :].clone()
    return tensor1, tensor2