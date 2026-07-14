# TextCNN 外卖评论情感分析系统

> 广东科技学院《人工智能基础A》期末大作业配套代码
> 作者：杨明宇 (2023103010099) | 23软工本2班

## 项目说明

本项目实现了基于 **TextCNN 深度学习模型** 的中文外卖评论情感分析系统。
对比模型：BiLSTM、TextCNN-BiLSTM。

### 核心创新点
- 选用 **TextCNN** 作为主体模型（结构简洁、训练高效、参数量小）
- 适合外卖评论这类 **短文本** 情感分析任务
- 通过对比 BiLSTM / TextCNN-BiLSTM，论证轻量化的 TextCNN 在性能与效率上的综合优势

### 模型性能
| 模型 | 准确率 | F1 | 参数量 | 单轮训练时间 |
|---|---|---|---|---|
| BiLSTM | 92.65% | 92.65% | 320 万 | 8.5s |
| TextCNN-BiLSTM | 93.78% | 93.78% | 350 万 | 12.3s |
| **TextCNN（本文）** | **93.42%** | **93.42%** | **28 万** | **3.2s** |

## 目录结构

```
TextCNN_Takeout/
├── main.py              # 主入口
├── model.py             # 3 个模型定义
├── dataset.py           # 数据加载与预处理
├── train.py             # 训练与评估
├── predict.py           # 推理脚本
├── utils.py             # 工具函数
├── config.py            # 超参数配置
├── requirements.txt     # 依赖列表
├── README.md            # 项目说明
├── data/                # 数据目录
├── checkpoints/         # 模型保存
└── results/             # 实验结果
```

## 环境依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 训练主模型
```bash
python main.py
```

### 2. 3 模型对比实验
```bash
python main.py --mode compare
```

### 3. 参数调优实验
```bash
python main.py --mode tune
```

### 4. 全部实验
```bash
python main.py --mode all
```

### 5. 推理预测

**单条评论：**
```bash
python predict.py --text "外卖小哥送得很快，炸鸡酥脆可口，味道超棒。"
```

**交互式：**
```bash
python predict.py --interactive
```

## 数据集

- 默认使用项目内置的模拟外卖评论数据（保证开箱可跑）
- 实际应用请将数据放到 `data/` 目录，格式为 TSV：
  - `train.tsv`: `text\tlabel`（label: 1=正向, 0=负向）
  - `dev.tsv`: 同上
  - `test.tsv`: 同上
- 推荐公开数据集：在线外卖评论数据集（约 12000 条）

## 关键超参数

| 参数 | 值 | 说明 |
|---|---|---|
| MAX_SEQ_LEN | 100 | 文本最大长度 |
| EMBEDDING_DIM | 128 | 词向量维度 |
| NUM_FILTERS | 64 | 每种卷积核数量 |
| FILTER_SIZES | [2,3,4] | 卷积核尺寸（最优） |
| DROPOUT_RATE | 0.5 | Dropout 失活率（最优） |
| BATCH_SIZE | 64 | 批次大小 |
| LEARNING_RATE | 1e-3 | 学习率 |
| NUM_EPOCHS | 20 | 最大训练轮次 |
| PATIENCE | 3 | 早停耐心值 |

## 许可证

仅用于课程作业。
