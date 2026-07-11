import glob
import os
import pandas as pd
import torch
import torch.utils.data
import torchvision.transforms as transforms
import numpy as np
from multiprocessing import Process
import multiprocessing
from PIL import Image
from collections import defaultdict, Counter
import slideio
from tqdm import tqdm, trange

class MyDataset_pt(Dataset):
    def __init__(self, pt_dir: str, label_csv: str, up_weight=None, patch_alpha=None, transform=None,is_HCC = False):
        """
        初始化MyDataset_pt类，读取保存的pt文件
        :param pt_dir: 保存pt文件的目录
        :param label_csv: 包含WSI和bag_id对应的标签的CSV文件
        :param up_weight: 用于调整样本权重的参数
        :param patch_alpha: 可选参数，控制patch的alpha值
        :param transform: 数据增强或预处理的transform
        """
        self.pt_dir = pt_dir
        self.transform = transform
        self.patch_alpha = patch_alpha

        # 读取标签文件
        t = pd.read_csv(label_csv)
        self.label = list(t['type'])  # 标签
        self.bag_id = list(t['bag_id'])  # bag ID
        self.wsi_path = list(t['wsi'])  # WSI 路径

        # WSI的名称列表
        if is_HCC:
            self.wsi_name = [os.path.basename(w).split('/')[-1][:-5] for w in self.wsi_path]
        else:
            self.wsi_name = [os.path.basename(w).split('/')[-1][:-4] for w in self.wsi_path]
        self.wsi_name_set = list(set(self.wsi_name))
        self.num_wsi = len(self.wsi_name_set)  # WSI的总数

        # 创建WSI ID -> 索引的映射
        d = {name: idx for idx, name in enumerate(set(self.wsi_name))}
        self.wsi_id = [d[name] for name in self.wsi_name]

        # 记录所有bag的路径
        self.pt_files = [os.path.join(pt_dir, wsi_name, f"{bag_id}.pt") for wsi_name, bag_id in zip(self.wsi_name, self.bag_id)]

        self.up_weight = up_weight if up_weight is not None else defaultdict(lambda: 1.0)

        # 计算loss的权重
        s1 = set([(i, j) for i, j in zip(self.wsi_path, self.label)])
        counter = Counter([i[1] for i in s1])
        self.loss_weight = torch.Tensor([counter[1], counter[0]])
        self.loss_weight /= self.loss_weight.sum()

    def __len__(self):
        """
        返回bag的总数
        """
        return len(self.pt_files)

    def __getitem__(self, index):
        """
        根据索引返回bag的数据
        :param index: 数据索引
        :return: 图像, WSI ID, bag ID, 标签, 文件路径, 样本权重, 索引, patch alpha值
        """
        # 加载pt文件
        global img
        try:
            img = torch.load(self.pt_files[index])
            # print(img.shape)
        except Exception as e:
            print(f"Failed to load {self.pt_files[index]} : {e}")
        
        # 应用transform
        if self.transform is not None:
            img = self.transform(img)
        

        # 获取其他相关信息
        wsi_id = self.wsi_id[index]
        bag_id = self.bag_id[index]
        label = self.label[index]
        path = self.pt_files[index]

        # 处理patch_alpha
        if self.patch_alpha is None:
            patch_alpha_i = -1
        else:
            key_patch_alpha = self.wsi_name[index] + '_' + str(self.bag_id[index])
            patch_alpha_i = torch.tensor(self.patch_alpha[key_patch_alpha])

        # 获取样本权重
        weight = torch.tensor(self.up_weight[path])
        
        return img.type(torch.float16), wsi_id, bag_id, label, path, weight, index, patch_alpha_i


class MyDataset(torch.utils.data.Dataset):
    def __init__(self, path: str, transform=None, up_weight=None, len_bagid=4, bag_size=2048, patch_alpha=None):
        t = pd.read_csv(path)
        self.bag_size = bag_size
        self.use_loc = 1 if 'x' in list(t) else 0
        if not self.use_loc:
            self.label = list(t['type'])
            self.li_path = list(t['path'])
            li_wsi = list(t['wsi_name'])
            self.wsi_name = list(set(t['wsi_name']))
            self.num_wsi = len(self.wsi_name)
            d = {i: j for i, j in zip(self.wsi_name, range(self.num_wsi))}
            self.wsi_id = [d[i] for i in li_wsi]  # todo check
            self.num_bag = len(self.li_path)
            self.transform = transform

            self.bag_id = [int(i[-(4 + len_bagid):-4]) for i in self.li_path]

            self.up_weight = up_weight if up_weight is not None else defaultdict(lambda: 1.0)

            # todo class weight by bag ,or class weight by wsi
            # counter = dict(Counter(self.label))
            s1 = set([(i, j) for i, j in zip(li_wsi, self.label)])
            counter = Counter([i[1] for i in s1])

            self.loss_weight = torch.Tensor([counter[1], counter[0]])
            self.loss_weight /= self.loss_weight.sum()
        else:
            self.x = list(t['x'])
            self.y = list(t['y'])
            self.label = list(t['type'])
            self.bag_id = list(t['bag_id'])
            self.wsi_path = list(t['wsi'])
            self.li_wsi_name = [i.split('/')[-1][:-4] for i in self.wsi_path]
            self.li_path = [i + '_' + str(j) for i, j in zip(self.li_wsi_name, self.bag_id)]
            self.wsi_name = list(set(self.li_wsi_name))
            self.num_wsi = len(self.wsi_name)
            d = {i: j for i, j in zip(self.wsi_name, range(self.num_wsi))}
            self.wsi_id = [d[i] for i in self.li_wsi_name]
            self.num_bag = len(self.label)
            self.transform = transform
            self.up_weight = up_weight if up_weight is not None else defaultdict(lambda: 1.0)

            s1 = set([(i, j) for i, j in zip(self.wsi_path, self.label)])
            counter = Counter([i[1] for i in s1])

            self.loss_weight = torch.Tensor([counter[1], counter[0]])
            self.loss_weight /= self.loss_weight.sum()
        self.patch_alpha = patch_alpha

    def __getitem__(self, index):
        if not self.use_loc:
            img = Image.open(self.li_path[index])
            if self.transform is not None:
                img = self.transform(img)
            else:
                img = transforms.ToTensor()(img)
        else:
            slide = slideio.open_slide(self.wsi_path[index], "SVS")
            scene = slide.get_scene(0)
            img = scene.read_block((self.x[index], self.y[index], self.bag_size, self.bag_size),
                                   (self.bag_size, self.bag_size))
            img = self.transform(img)
        if self.patch_alpha is None:
            patch_alpha_i = -1
        else:
            key_patch_alpha = self.wsi_path[index].split('/')[-1][:-4] + '_' + str(self.bag_id[index])
            patch_alpha_i = torch.tensor(self.patch_alpha[key_patch_alpha])

        return img.type(dtype=torch.float16), self.wsi_id[index], self.bag_id[index], self.label[index], self.li_path[
            index], torch.tensor(self.up_weight[self.li_path[index]]), index, patch_alpha_i

    def __len__(self):
        return self.num_bag


class Data_embedding(torch.utils.data.Dataset):
    def __init__(self, path=None, data=None):
        if data is not None:
            self.embedding, self.label, self.bag_id, self.wsi_name = data
        else:
            data = torch.load(path)
            self.embedding = data['embedding']
            self.label = data['label']
            self.bag_id = data['bag_id']
            self.wsi_name = data['wsi_name']

        self.len = len(self.label)
        counter = dict(Counter(self.label))
        self.loss_weight = torch.Tensor([counter[1], counter[0]])
        self.loss_weight /= self.loss_weight.sum()

        for i in range(len(self.embedding)):
            self.embedding[i] = torch.tensor(self.embedding[i])

    def __getitem__(self, index):
        return self.embedding[index], self.label[index], torch.tensor(self.bag_id[index]), \
               self.wsi_name[index], index

    def __len__(self):
        return self.len


class abmil_MyDataset(torch.utils.data.Dataset):
    def __init__(self, path: str, transform=None, up_weight=None, len_bagid=4, bag_size=2048, patch_alpha=None):
        t = pd.read_csv(path)
        self.bag_size = bag_size
        self.use_loc = 1 if 'x' in list(t) else 0

        self.label = list(t['type'])
        self.li_path = list(t['path'])
        li_wsi = list(t['wsi_name'])
        self.wsi_name = list(set(t['wsi_name']))
        self.num_wsi = len(self.wsi_name)
        d = {i: j for i, j in zip(self.wsi_name, range(self.num_wsi))}
        self.wsi_id = [d[i] for i in li_wsi]  # todo check
        self.num_bag = len(self.li_path)
        self.transform = transform

        self.bag_id = [int(i[-(4 + len_bagid):-4]) for i in self.li_path]

        # check "Memory Leak"
        # self.li_path = np.array(self.li_path)
        # self.wsi_id = np.array(self.wsi_id)
        # self.bag_id = np.array(self.bag_id)
        # self.label = np.array(self.label)
        # self.li_path = np.array(self.li_path)

    def __getitem__(self, index):
        img = Image.open(self.li_path[index])
        if self.transform is not None:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)

        return img.type(dtype=torch.float16), self.wsi_id[index], self.bag_id[index], self.label[index], self.li_path[
            index], index

    def __len__(self):
        return self.num_bag



