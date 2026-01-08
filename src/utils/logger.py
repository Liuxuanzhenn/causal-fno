"""日志工具"""
import logging
import sys
from datetime import datetime


def getLogger(name="pfno", level=logging.INFO, logFile=None):
    """获取配置好的logger"""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        fmt = logging.Formatter('[%(asctime)s] %(levelname)s - %(message)s', datefmt='%H:%M:%S')
        
        # 控制台handler
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)
        
        # 文件handler
        if logFile:
            fh = logging.FileHandler(logFile, encoding='utf-8')
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    
    return logger


class TrainLogger:
    """训练日志记录器"""
    
    def __init__(self, logDir=None):
        self.history = {'train_loss': [], 'val_loss': [], 'metrics': []}
        self.logger = getLogger()
        self.startTime = datetime.now()
    
    def log(self, epoch, trainLoss, valLoss, metrics=None, lr=None):
        self.history['train_loss'].append(trainLoss)
        self.history['val_loss'].append(valLoss)
        if metrics:
            self.history['metrics'].append(metrics)
        
        msg = f"Epoch {epoch:3d} | Train: {trainLoss:.4f} | Val: {valLoss:.4f}"
        if lr:
            msg += f" | LR: {lr:.6f}"
        self.logger.info(msg)
    
    def summary(self):
        elapsed = datetime.now() - self.startTime
        self.logger.info(f"Training completed in {elapsed}")
        self.logger.info(f"Best val loss: {min(self.history['val_loss']):.4f}")

