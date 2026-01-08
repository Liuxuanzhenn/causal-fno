"""配置管理"""
import yaml
import json
import copy
from pathlib import Path


def loadConfig(path):
    """加载配置文件"""
    p = Path(path)
    with open(p, 'r', encoding='utf-8') as f:
        if p.suffix in ['.yaml', '.yml']:
            return yaml.safe_load(f)
        return json.load(f)


def saveConfig(config, path):
    """保存配置文件"""
    p = Path(path)
    with open(p, 'w', encoding='utf-8') as f:
        if p.suffix in ['.yaml', '.yml']:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        else:
            json.dump(config, f, indent=2, ensure_ascii=False)


def validateConfig(config, cfgType="pfno"):
    """验证配置"""
    required = ['model', 'training', 'data'] if cfgType == "basic" else ['model', 'training', 'data', 'eval']
    
    for key in required:
        if key not in config:
            print(f"Missing config key: {key}")
            return False
    
    m = config.get('model', {})
    if m.get('hidden', 0) <= 0:
        return False
    
    t = config.get('training', {})
    if t.get('epochs', 0) <= 0 or t.get('lr', 0) <= 0:
        return False
    
    return True


def mergeConfig(base, override):
    """递归合并配置"""
    result = copy.deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = mergeConfig(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result

