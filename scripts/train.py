"""
训练PFNO模型进行因果发现
用法: python scripts/train.py --config configs/default.yaml
"""
import sys
import os
import argparse
import datetime
import json
import torch
import numpy as np
from pathlib import Path

# 添加src到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import PFNOPlus
from src.data import loadExpData
from src.train import Trainer
from src.eval import evalCausal, findBestThreshold, rocAnalysis
from src.utils import loadConfig


def setSeed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--output', default='experiments')
    parser.add_argument('--seed', type=int, default=21)
    parser.add_argument('--no-viz', action='store_true')
    args = parser.parse_args()
    
    # 加载配置
    cfg = loadConfig(args.config)
    setSeed(args.seed)
    
    # 设置输出目录
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    outDir = os.path.join(args.output, f"run_{timestamp}")
    os.makedirs(outDir, exist_ok=True)
    
    print(f"=== PFNO Causal Discovery ===")
    print(f"Config: {args.config}")
    print(f"Output: {outDir}")
    print(f"Seed: {args.seed}")
    
    # 加载数据
    trainLoader, valLoader, seqlen, nodes, groundTruth, rawData = loadExpData(cfg)
    print(f"Data: {nodes} nodes, {seqlen} sequence length")
    
    # 创建模型
    m = cfg['model']
    model = PFNOPlus(
        modes=m['modes'], hidden=m['hidden'], nodes=nodes, seqlen=seqlen,
        lifting=m.get('lifting', 256), projection=m.get('projection', 256),
        nLayers=m.get('layers', 2), dropout=m.get('dropout', 0.3),
        heads=m.get('heads', 4)
    )
    
    paramCount = sum(p.numel() for p in model.parameters())
    print(f"Model: PFNOPlus ({paramCount:,} params)")
    
    # 检查CUDA
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Warning: Training on CPU (will be slow!)")
    
    # 训练
    trainer = Trainer(model, cfg, outDir)
    history = trainer.fit(trainLoader, valLoader)
    
    # 评估
    if groundTruth is not None:
        device = next(model.parameters()).device
        testData = next(iter(valLoader))[0][:1].to(device)
        
        causalProbs = model.getCausalProbs(testData, nSamples=cfg['eval'].get('samples', 100))
        causalProbs = causalProbs.cpu().numpy()
        
        # 寻找最优阈值
        bestThr, bestF1 = findBestThreshold(causalProbs, groundTruth)
        metrics = evalCausal(causalProbs, groundTruth, threshold=bestThr)
        
        print(f"\n=== Evaluation ===")
        print(f"Best F1: {bestF1:.4f} (threshold={bestThr:.2f})")
        print(f"Precision: {metrics['precision']:.4f}, Recall: {metrics['recall']:.4f}")
        print(f"AUROC: {metrics['auroc']:.4f}, SHD: {metrics['shd']}")
        
        # 保存结果
        def toNative(obj):
            if isinstance(obj, (np.integer, np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: toNative(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [toNative(i) for i in obj]
            return obj
        
        results = {
            'best_f1': float(bestF1), 
            'best_threshold': float(bestThr),
            'metrics': toNative(metrics),
            'roc': toNative(rocAnalysis(causalProbs, groundTruth))
        }
        with open(os.path.join(outDir, 'results.json'), 'w') as f:
            json.dump(results, f, indent=2)
        
        np.save(os.path.join(outDir, 'causal_probs.npy'), causalProbs)
    
    print(f"\nResults saved to: {outDir}")


if __name__ == "__main__":
    main()

