# PFNO因果发现

概率傅里叶神经算子(PFNO)用于时间序列因果关系发现。

## 项目结构

```
改进pfno算法/
├── configs/              # 配置文件
│   └── default.yaml      # 默认配置
├── src/                  # 核心源码
│   ├── models/           # 模型定义
│   │   ├── pfnoplus.py   # PFNOPlus增强版模型
│   │   └── layers.py     # FNO共享层
│   ├── data/             # 数据处理
│   │   ├── loader.py     # 数据加载
│   │   └── processor.py  # 预处理器
│   ├── train/            # 训练模块
│   │   └── trainer.py    # 训练器
│   ├── eval/             # 评估模块
│   │   └── metrics.py    # 评估指标
│   └── utils/            # 工具函数
│       ├── config.py     # 配置管理
│       └── logger.py     # 日志工具
├── scripts/              # 可执行脚本
│   ├── train.py          # 训练入口
│   └── optimize.py       # 超参数优化
├── data/                 # 数据文件
├── experiments/          # 实验结果
└── requirements.txt      # 依赖包
```

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 训练模型

```bash
python scripts/train.py --config configs/default.yaml
```

### 超参数优化

```bash
python scripts/optimize.py
```

## 模型说明

**PFNOPlus**: 增强版PFNO模型，结合FNO频谱卷积、滑动窗口特征提取和注意力机制，用于因果关系发现。

核心特性：
- 2D傅里叶神经算子(FNO)进行频谱特征提取
- 滑动窗口编码器捕捉局部时序模式
- 多头注意力机制实现因果引导的时空重构
- DAG约束确保因果图的有向无环性

## 配置说明

配置文件位于 `configs/default.yaml`，包含：
- `model`: 模型架构参数
- `training`: 训练参数和损失权重
- `data`: 数据路径和预处理方法
- `eval`: 评估参数

## 命名规范

代码遵循简洁命名原则：
- 变量名使用驼峰命名(camelCase)
- 函数/方法名简短清晰
- 避免冗余注释

## 性能优化

代码已优化：
- 向量化操作优先于循环
- 批处理GPU并行计算
- 数值稳定性检查

## 清理冗余文件

项目已重构，以下旧目录是冗余的：
- `models/` - 已迁移到 `src/models/`
- `pfno/` - 已迁移到 `src/`
- `fno/` - 已整合到 `src/models/`
- `plot/` - 已整合到可视化工具
- `scalers/` - 旧版缓存

**一键清理：**
```bash
python cleanup_old_dirs.py
```

详见 `CLEANUP_GUIDE.md`

## 旧版本迁移说明

主要变更：
- `EnhancedProbabilisticCausalPFNO` → `PFNOPlus`
- `run_probabilistic_causal.py` → `scripts/train.py`
- `pfno_config.yaml` → `configs/default.yaml`

详见 `MIGRATION_GUIDE.md`（如需恢复可查看Git历史）

