"""数据加载模块"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from .processor import preprocess


class Augmentation(torch.utils.data.Dataset):
    """时间序列数据增强"""
    
    def __init__(self, dataset, nodes, seqlen, factor=1.5, techniques=None):
        self.dataset = dataset
        self.nodes, self.seqlen = nodes, seqlen
        self.origSize = len(dataset)
        self.totalSize = int(self.origSize * factor)
        self.techniques = techniques or ['scaling']
        
    def __len__(self):
        return self.totalSize
    
    def __getitem__(self, idx):
        if idx < self.origSize:
            return self.dataset[idx]
        
        x, y = self.dataset[idx % self.origSize]
        tech = np.random.choice(self.techniques)
        
        if tech == 'noise':
            noise = torch.randn_like(x) * np.random.uniform(0.01, 0.05)
            return x + noise, y + noise
        elif tech == 'scaling':
            scale = np.random.uniform(0.8, 1.2)
            return x * scale, y * scale
        return x, y


def loadData(config):
    """加载并预处理PFNO数据"""
    dataCfg = config['data']
    prepCfg = dataCfg['preprocessing']
    
    # 读取数据
    path = dataCfg['file_path']
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")
    
    rawDf = pd.read_csv(path)
    origData = rawDf.copy()
    
    # 限制时间步
    maxSteps = dataCfg.get('max_time_steps')
    if maxSteps and maxSteps < len(rawDf):
        rawDf = rawDf.iloc[:maxSteps]
    
    # 预处理
    processed, proc, info = preprocess(rawDf, prepCfg)
    
    # 生成序列样本
    seqlen = dataCfg['sequence_length']
    nodes = processed.shape[1]
    vals = processed.values
    
    samples = np.array([vals[i:i+seqlen] for i in range(len(vals) - seqlen)])
    targets = np.array([vals[i+1:i+seqlen+1] for i in range(len(vals) - seqlen)])
    
    # 转换维度: (N, seqlen, nodes) -> (N, nodes, seqlen) -> (N, nodes*seqlen)
    x = samples.transpose(0, 2, 1).reshape(-1, nodes * seqlen)
    y = targets.transpose(0, 2, 1).reshape(-1, nodes * seqlen)
    
    # 划分数据集
    ratio = dataCfg['train_ratio']
    split = int(len(x) * ratio)
    
    xTrain = torch.tensor(x[:split], dtype=torch.float32)
    yTrain = torch.tensor(y[:split], dtype=torch.float32)
    xVal = torch.tensor(x[split:], dtype=torch.float32)
    yVal = torch.tensor(y[split:], dtype=torch.float32)
    
    trainSet = TensorDataset(xTrain, yTrain)
    valSet = TensorDataset(xVal, yVal)
    
    # 数据增强
    if dataCfg.get('augment'):
        augCfg = dataCfg.get('augmentation', {})
        trainSet = Augmentation(trainSet, nodes, seqlen, 
                                factor=augCfg.get('factor', 1.5),
                                techniques=augCfg.get('techniques', ['scaling']))
    
    # 创建DataLoader
    bs = config['training']['batch']
    trainLoader = DataLoader(trainSet, batch_size=bs, shuffle=True, num_workers=0)
    valLoader = DataLoader(valSet, batch_size=bs, shuffle=False, num_workers=0)
    
    return trainLoader, valLoader, seqlen, nodes, proc, origData, info


def loadExpData(config):
    """加载实验数据（含真实邻接矩阵）"""
    trainLoader, valLoader, seqlen, nodes, proc, rawData, info = loadData(config)
    
    # 加载真实邻接矩阵
    gtPath = config['data']['ground_truth_file']
    groundTruth = None
    
    if os.path.exists(gtPath):
        try:
            gtDf = pd.read_csv(gtPath, index_col=0, header=0)
            groundTruth = gtDf.values
            if groundTruth.shape[0] != nodes:
                print(f"Warning: GT shape {groundTruth.shape} != nodes {nodes}")
                if groundTruth.shape[0] == groundTruth.shape[1]:
                    nodes = groundTruth.shape[0]
        except Exception as e:
            print(f"Error loading ground truth: {e}")
    
    return trainLoader, valLoader, seqlen, nodes, groundTruth, rawData

