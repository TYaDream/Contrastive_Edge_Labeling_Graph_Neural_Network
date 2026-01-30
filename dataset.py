import os
import numpy as np
from torch.utils.data import Dataset
import torch
import pandas as pd

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class self_Dataset(Dataset):
    def __init__(self, num_ways, num_shots_per_class, num_queries_per_class, folder_name):
        super(self_Dataset, self).__init__()

        self.num_ways = num_ways
        self.num_shots_per_class = num_shots_per_class
        self.num_queries_per_class = num_queries_per_class
        self.data_dict = self.load_data(folder_name)

    def load_data(self, folder_name):
        dataset = pd.read_csv(folder_name).values
        all_labels = dataset[:, 0]
        all_datas = (dataset[:, 1:].reshape(-1, 16, 8))
        unique_labels = np.unique(all_labels)
        data_dict = {label: all_datas[np.where(all_labels == label)[0]] for label in unique_labels}
        return data_dict

    def load_batch_data(self, num_ways, num_shots_per_class, num_queries_per_class, data_dict):
        support_data = torch.zeros(num_ways * num_shots_per_class, 16, 8)
        query_data = torch.zeros(num_ways * num_queries_per_class, 16, 8)
        support_label = torch.zeros(num_ways * num_shots_per_class)
        query_label = torch.zeros(num_ways * num_queries_per_class)

        # sample the class to train
        sampled_classes = list(data_dict.keys())[:num_ways]  # 应该是['0','1',...,'nway-1']，这个nway就取5或者6了

        for j, _class in enumerate(sampled_classes):  # j是0,1,2,3,4,5 _class是'0','1','2','3','4','5'

            sampled_data_no = np.random.choice(data_dict[_class].shape[0], num_shots_per_class + num_queries_per_class,
                                               replace=False)
            shots_data = torch.tensor(data_dict[_class][sampled_data_no])
            support_data[j * num_shots_per_class:(j + 1) * num_shots_per_class] = shots_data[:num_shots_per_class]
            support_label[j * num_shots_per_class:(j + 1) * num_shots_per_class] = j
            query_data[j * num_queries_per_class:(j + 1) * num_queries_per_class] = shots_data[num_shots_per_class:]
            query_label[j * num_queries_per_class:(j + 1) * num_queries_per_class] = j

        shuffle_index_shots = torch.randperm(num_shots_per_class * num_ways)
        shuffle_index_queries = torch.randperm(num_queries_per_class * num_ways)

        support_data = support_data[shuffle_index_shots]
        support_label = support_label[shuffle_index_shots]
        query_data = query_data[shuffle_index_queries]
        query_label = query_label[shuffle_index_queries]

        return [support_data, support_label, query_data, query_label]

    def __len__(self):
        return 1024

    def __getitem__(self, idx):
        return self.load_batch_data(num_ways=self.num_ways, num_shots_per_class=self.num_shots_per_class, num_queries_per_class=self.num_queries_per_class, data_dict=self.data_dict)
