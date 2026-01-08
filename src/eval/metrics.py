"""因果发现评估指标"""
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, roc_auc_score, roc_curve


def evalCausal(pred, true, threshold=0.5, ignoreDiag=True):
    """评估因果发现结果"""
    if pred.shape != true.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {true.shape}")
    
    pred, true = pred.copy(), true.copy()
    if ignoreDiag:
        np.fill_diagonal(pred, 0)
        np.fill_diagonal(true, 0)
    
    predBin = (pred > threshold).astype(int)
    
    # 展平（忽略对角线）
    if ignoreDiag:
        mask = ~np.eye(true.shape[0], dtype=bool)
        yTrue, yPred, yProb = true[mask].flatten(), predBin[mask].flatten(), pred[mask].flatten()
    else:
        yTrue, yPred, yProb = true.flatten(), predBin.flatten(), pred.flatten()
    
    # 基本指标
    prec, rec, f1, _ = precision_recall_fscore_support(yTrue, yPred, average='binary', zero_division=0)
    tn, fp, fn, tp = confusion_matrix(yTrue, yPred, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    # AUROC
    try:
        auroc = roc_auc_score(yTrue, yProb)
    except:
        auroc = -1
    
    # SHD
    shd = np.sum(predBin != true)
    
    return {
        'precision': prec, 'recall': rec, 'f1': f1,
        'tpr': tpr, 'fpr': fpr, 'auroc': auroc, 'shd': shd,
        'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn)
    }


def findBestThreshold(pred, true, metric='f1', thresholds=None):
    """寻找最优阈值"""
    thresholds = thresholds or np.linspace(0.05, 0.95, 19).tolist()
    bestScore, bestThr = 0, 0.5
    
    for thr in thresholds:
        result = evalCausal(pred, true, threshold=thr)
        score = result.get(metric, 0)
        if score > bestScore:
            bestScore, bestThr = score, thr
    
    return bestThr, bestScore


def rocAnalysis(pred, true, ignoreDiag=True):
    """ROC曲线分析"""
    pred, true = pred.copy(), true.copy()
    if ignoreDiag:
        np.fill_diagonal(pred, 0)
        np.fill_diagonal(true, 0)
        mask = ~np.eye(true.shape[0], dtype=bool)
        yTrue, yProb = true[mask].flatten(), pred[mask].flatten()
    else:
        yTrue, yProb = true.flatten(), pred.flatten()
    
    try:
        fprs, tprs, thrs = roc_curve(yTrue, yProb)
        auc = roc_auc_score(yTrue, yProb)
        return {'fpr': fprs.tolist(), 'tpr': tprs.tolist(), 'thresholds': thrs.tolist(), 'auc': auc}
    except:
        return {'fpr': [0, 1], 'tpr': [0, 1], 'thresholds': [], 'auc': 0.5}

