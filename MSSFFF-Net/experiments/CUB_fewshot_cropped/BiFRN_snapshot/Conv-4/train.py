import os
import sys
import torch
import yaml
from functools import partial
sys.path.append('../../../../')
from trainers import trainer_snapshot_n, bifrn_train
from datasets import dataloaders
from models.BiFRN_snapshot import BiFRN

# 解析训练参数
args = trainer_snapshot_n.train_parser()

# 加载配置文件
with open('../../../../config.yml', 'r') as f:
    temp = yaml.safe_load(f)

# 获取数据路径
data_path = os.path.abspath(temp['data_path'])
fewshot_path = os.path.join(data_path, 'CUB_fewshot_cropped')

# 初始化路径管理器
pm = trainer_snapshot_n.Path_Manager(fewshot_path=fewshot_path, args=args)

# 设置训练参数
train_way = args.train_way
shots = [args.train_shot, args.train_query_shot]

# 创建训练数据加载器
train_loader = dataloaders.meta_train_dataloader(
    data_path=pm.train,
    way=train_way,
    shots=shots,
    transform_type=args.train_transform_type
)

# 初始化模型
model = BiFRN(
    way=train_way,
    shots=[args.train_shot, args.train_query_shot],
    resnet=args.resnet
)

# 检查 GPU 是否可用，并将模型和数据移动到 GPU 上
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# 定义训练函数
train_func = partial(bifrn_train.default_train, train_loader=train_loader)

# 初始化训练管理器
tm = trainer_snapshot_n.Train_Manager(args, path_manager=pm, train_func=train_func)

# 训练模型
tm.train(model)

# 评估模型
tm.evaluate(model) 