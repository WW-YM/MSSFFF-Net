import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as torch_models
import numpy as np
from .backbones import Conv_4,ResNet
from .backbones.FSRM import FSRM
from .backbones.FMRM import FMRM
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ['CUDA_VISIBLE_DEVICES']='0,1,2'

class BiFRN(nn.Module):

    def __init__(self,way=None,shots=None,resnet=False):

        super().__init__()


        self.resolution = 5*5
        if resnet:
            self.num_channel = 640
            self.feature_extractor = ResNet.resnet12()
            self.feature_extractor = nn.DataParallel(self.feature_extractor, device_ids=[0,1,2])
            self.dim = self.num_channel*5*5


        else:
            self.num_channel = 64
            self.feature_extractor = Conv_4.BackBone(self.num_channel)
            self.dim = self.num_channel*5*5
        # self.inner_size = 64

        self.fsrm = FSRM(
                sequence_length=self.resolution,
                embedding_dim=self.num_channel,
                num_layers=1,
                num_heads=1,
                mlp_dropout_rate=0.,
                attention_dropout=0.,
                positional_embedding='sine')

        self.fmrm = FMRM(hidden_size=self.num_channel, inner_size=self.num_channel, num_patch=self.resolution, drop_prob=0.1)

        self.shots = shots
        self.way = way
        self.resnet = resnet

        # temperature scaling, correspond to gamma in the paper
        self.scale = nn.Parameter(torch.FloatTensor([1.0]),requires_grad=True)

          #定义了两个初始值为 0.5 的可学习参数 w1 和 w2
        self.w1 = nn.Parameter(torch.FloatTensor([0.5]),requires_grad=True)
        self.w2 = nn.Parameter(torch.FloatTensor([0.5]),requires_grad=True)


    def get_feature_vector(self,inp):

        batch_size = inp.size(0)#获取批量大小
        feature_map = self.feature_extractor(inp)#基础特征提取
        #特征图处理与重塑
        feature_map = self.fsrm(feature_map).transpose(1, 2).view(batch_size, self.num_channel, 5, 5)

        return feature_map


    def get_neg_l2_dist(self,inp,way,shot,query_shot):

        feature_map = self.get_feature_vector(inp) #
        #数据划分
        support = feature_map[:way*shot].view(way, shot, *feature_map.size()[1:]).permute(0, 2, 1, 3, 4).contiguous()
        #提取前 way*shot 个样本作为支持集
        query = feature_map[way*shot:] # way*query_shot,dim
        #相似度计算与融合
        sq_similarity, qs_similarity = self.fmrm(support, query)
        # sq_similarity = sq_similarity/self.dim*self.scale
        # qs_similarity = qs_similarity/self.dim*self.scale

        # l2_dist = sq_similarity
        # l2_dist = qs_similarity
        l2_dist = self.w1*sq_similarity + self.w2*qs_similarity

        return l2_dist




    def meta_test(self,inp,way,shot,query_shot):

        neg_l2_dist = self.get_neg_l2_dist(inp=inp,
                                        way=way,
                                        shot=shot,
                                        query_shot=query_shot)

        # _,max_index = torch.max(neg_l2_dist,1)

        logits = neg_l2_dist/self.dim*self.scale

        prediction = F.softmax(logits,dim=1)

        return prediction

    def meta_val(self,inp,way,shot,query_shot):

        neg_l2_dist = self.get_neg_l2_dist(inp=inp,
                                        way=way,
                                        shot=shot,
                                        query_shot=query_shot)

        _,max_index = torch.max(neg_l2_dist,1)


        return max_index


    def forward(self,inp):

        logits = self.get_neg_l2_dist(inp=inp,
                                        way=self.way,
                                        shot=self.shots[0],
                                        query_shot=self.shots[1])
        logits = logits/self.dim*self.scale

        log_prediction = F.log_softmax(logits,dim=1)

        return log_prediction