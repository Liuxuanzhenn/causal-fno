"""模型训练器"""
import os
import torch
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm


class Trainer:
    """PFNO训练器"""
    
    def __init__(self, model, config, outputDir):
        self.model = model
        self.config = config
        self.outputDir = outputDir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        os.makedirs(outputDir, exist_ok=True)
        self._setupOptimizer()
        
        # 检测复数参数后决定是否使用AMP
        hasComplex = any(p.is_complex() for p in self.model.parameters())
        self.useAmp = torch.cuda.is_available() and not hasComplex
        self.scaler = GradScaler() if self.useAmp else None
        if hasComplex and torch.cuda.is_available():
            print("Note: AMP disabled (model has complex parameters)")
    
    def _setupOptimizer(self):
        cfg = self.config['training']
        
        # 分离复数和实数参数
        self.realParams = [p for p in self.model.parameters() if not p.is_complex()]
        self.complexParams = [p for p in self.model.parameters() if p.is_complex()]
        
        groups = []
        if self.realParams:
            groups.append({'params': self.realParams, 'lr': cfg['lr'], 'weight_decay': cfg.get('weight_decay', 0)})
        if self.complexParams:
            groups.append({'params': self.complexParams, 'lr': cfg['lr'], 'weight_decay': 0, 'amsgrad': False})
        
        self.optimizer = torch.optim.AdamW(groups or [{'params': self.model.parameters()}])
        
        # 学习率调度器
        schedCfg = cfg.get('scheduler', {})
        if schedCfg.get('name') == 'CosineAnnealingWarmRestarts':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer, T_0=schedCfg.get('T_0', 15), T_mult=schedCfg.get('T_mult', 2)
            )
        else:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 'min')
    
    def fit(self, trainLoader, valLoader):
        cfg = self.config['training']
        epochs = cfg['epochs']
        patience = cfg.get('patience', 10)
        weights = cfg.get('weights', {})
        
        bestLoss = float('inf')
        noImprove = 0
        history = {'train': [], 'val': []}
        
        for epoch in range(epochs):
            trainLoss = self._trainEpoch(trainLoader, weights, epoch)
            valLoss = self._valEpoch(valLoader, weights)
            
            history['train'].append(trainLoss)
            history['val'].append(valLoss)
            
            # 学习率调度
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(valLoss)
            else:
                self.scheduler.step()
            
            lr = self.optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch+1:3d}/{epochs} | Train: {trainLoss:.4f} | Val: {valLoss:.4f} | LR: {lr:.6f}")
            
            # 早停
            if valLoss < bestLoss - cfg.get('min_delta', 1e-4):
                bestLoss = valLoss
                noImprove = 0
                self._saveModel('best.pth', epoch, bestLoss)
            else:
                noImprove += 1
            
            if noImprove >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        return history
    
    def _trainEpoch(self, loader, weights, epoch):
        self.model.train()
        totalLoss = 0
        
        pbar = tqdm(loader, desc=f"Train", leave=False)
        for x, y in pbar:
            x, y = x.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()
            
            if self.useAmp:
                with autocast():
                    result = self.model(x)
                    loss, _ = self.model.getLoss(
                        result['prediction_mean'], result['prediction_log_var'],
                        y, result['causal_matrix'], result['causal_logits'], weights
                    )
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                result = self.model(x)
                loss, _ = self.model.getLoss(
                    result['prediction_mean'], result['prediction_log_var'],
                    y, result['causal_matrix'], result['causal_logits'], weights
                )
                loss.backward()
                self.optimizer.step()
            
            totalLoss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        return totalLoss / len(loader)
    
    def _valEpoch(self, loader, weights):
        self.model.eval()
        totalLoss = 0
        
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                result = self.model(x)
                loss, _ = self.model.getLoss(
                    result['prediction_mean'], result['prediction_log_var'],
                    y, result['causal_matrix'], result['causal_logits'], weights
                )
                totalLoss += loss.item()
        
        return totalLoss / len(loader)
    
    def _saveModel(self, name, epoch, loss):
        path = os.path.join(self.outputDir, name)
        torch.save({
            'epoch': epoch, 'loss': loss,
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict()
        }, path)

