"""
超参数优化脚本
用法: python scripts/optimize.py
"""
import sys
import os
import json
import datetime
import subprocess
from pathlib import Path

import optuna
import yaml

projectRoot = Path(__file__).parent.parent
sys.path.insert(0, str(projectRoot))


def loadBaseConfig(path='configs/default.yaml'):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def updateConfig(base, params):
    cfg = base.copy()
    for k, v in params.items():
        if isinstance(v, dict) and k in cfg and isinstance(cfg[k], dict):
            cfg[k] = updateConfig(cfg[k], v)
        else:
            cfg[k] = v
    return cfg


def objective(trial, baseCfg):
    params = {
        "model": {
            "hidden": trial.suggest_categorical("hidden", [64, 128]),
            "lifting": trial.suggest_categorical("lifting", [128, 256]),
            "projection": trial.suggest_categorical("projection", [128, 256]),
        },
        "data": {
            "sequence_length": trial.suggest_categorical("seqlen", [30, 50]),
        },
        "training": {
            "lr": trial.suggest_categorical("lr", [0.001, 0.0005, 0.0002]),
            "batch": trial.suggest_categorical("batch", [100, 200]),
            "weights": {
                "l1_regularization": trial.suggest_categorical("l1", [0.001, 0.0005]),
                "dag_constraint": trial.suggest_categorical("dag", [0.01, 0.05]),
            }
        }
    }
    
    trialCfg = updateConfig(baseCfg, params)
    
    # 创建试验目录
    runId = f"trial_{trial.number}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    trialDir = os.path.join("experiments", "hpo", runId)
    os.makedirs(trialDir, exist_ok=True)
    
    cfgPath = os.path.join(trialDir, "config.yaml")
    outJson = os.path.join(trialDir, "results.json")
    
    with open(cfgPath, 'w', encoding='utf-8') as f:
        yaml.dump(trialCfg, f, default_flow_style=False)
    
    # 运行训练
    cmd = [sys.executable, "scripts/train.py", "--config", cfgPath, "--output", trialDir, "--no-viz"]
    
    try:
        subprocess.run(cmd, check=True, text=True, encoding='utf-8')
    except subprocess.CalledProcessError:
        raise optuna.exceptions.TrialPruned()
    
    # 读取结果
    if not os.path.exists(outJson):
        return 0.0
    
    with open(outJson, 'r') as f:
        results = json.load(f)
    
    return results.get('best_f1', 0.0)


def main():
    studyName = "pfno-hpo"
    storage = f"sqlite:///{projectRoot.joinpath('hpo.db').as_posix()}"
    
    baseCfg = loadBaseConfig()
    
    study = optuna.create_study(
        study_name=studyName, storage=storage,
        direction="maximize", load_if_exists=True,
        pruner=optuna.pruners.MedianPruner()
    )
    
    try:
        study.optimize(lambda t: objective(t, baseCfg), n_trials=50)
    except KeyboardInterrupt:
        print("Optimization stopped by user")
    
    print("\n=== Optimization Complete ===")
    print(f"Trials: {len(study.trials)}")
    
    try:
        best = study.best_trial
        print(f"Best F1: {best.value:.4f}")
        print("Best params:")
        for k, v in best.params.items():
            print(f"  {k}: {v}")
    except ValueError:
        print("No completed trials")


if __name__ == "__main__":
    main()

