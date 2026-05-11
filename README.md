# Task3: RNN 文本分类

## 项目概述

本项目基于RNN（循环神经网络）实现 IMDB 电影评论情感分类任务。通过学习和理解 RNN 原理，实现数据处理、模型构建、训练和评估的完整流程。

## 数据集

- **名称**：IMDB 电影评论情感数据集
- **来源**：[https://ai.stanford.edu/~amaas/data/sentiment/](https://ai.stanford.edu/~amaas/data/sentiment/)
- **规模**：50,000 条电影评论
  - 训练集：25,000 条（正负各 12,500）
  - 测试集：25,000 条（正负各 12,500）

## 运行说明

### 1. 训练模型

```bash
cd src/
python train.py
```

训练完成后，模型将保存到 `models/model.pth`。

### 2. 评估模型

```bash
cd src/
python evaluate.py
```

## 模型架构

输入层 → 词嵌入层 → LSTM层 → Dropout → 全连接层 → 输出层


### 各层参数

| 层名称 | 参数 | 说明 |
|--------|------|------|
| 词嵌入层 | 词汇表大小: 30000, 嵌入维度: 128 | 将单词索引转换为稠密向量 |
| LSTM层 | 输入维度: 128, 隐藏维度: 128 | 捕捉序列上下文信息 |
| Dropout | 概率: 0.3 | 防止过拟合 |
| 全连接层 | 输入维度: 128, 输出维度: 2 | 分类输出 |

## 训练配置

```python
BATCH_SIZE = 32           # 批次大小
EMBED_DIM = 128           # 词嵌入维度
HIDDEN_DIM = 128          # LSTM 隐藏层维度
OUTPUT_DIM = 2            # 输出类别数（正/负）
EPOCHS = 5                # 训练轮数
LR = 0.001                # 学习率
MAX_VOCAB_SIZE = 30000    # 词汇表最大大小
```

## 核心代码

### 模型定义

```python
class RNNClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, (hidden, cell) = self.lstm(embedded)
        out = self.dropout(hidden[-1])
        return self.fc(out)
```

### 数据预处理

```python
def collate_batch(batch, vocab):
    texts, labels = [], []
    for label, text in batch:
        texts.append(torch.tensor(text_pipeline(text, vocab)))
        labels.append(label_pipeline(label))
    
    texts = torch.nn.utils.rnn.pad_sequence(
        texts, batch_first=True, padding_value=0
    )
    return texts, torch.tensor(labels)
```

## 预期结果

经过训练后，模型在测试集上的准确率预期达到 **85% 以上**。

## 学习笔记

详细的 RNN 学习笔记请参考 `notes.md` 文件，包括：

1. RNN 的基本概念和原理
2. LSTM 的门控机制
3. 文本分类任务的数据处理流程
4. 模型训练与优化技巧
5. 常见问题及解决方案

## 自主学习与创新建议

1. **尝试不同模型结构**：
   - 使用 GRU 替代 LSTM
   - 尝试双向 LSTM（BiLSTM）
   - 结合 CNN 和 LSTM

2. **使用预训练词向量**：
   - GloVe 词向量
   - BERT 预训练模型

3. **优化技巧**：
   - 学习率调度器
   - 早停机制
   - 正则化方法

4. **实验分析**：
   - 不同超参数对模型性能的影响
   - 模型可视化（隐藏状态分析）
   - 错误案例分析