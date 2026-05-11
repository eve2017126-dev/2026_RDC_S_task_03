# RNN 文本分类学习笔记

## 一、RNN（循环神经网络）概述

### 1.1 RNN 的基本概念

RNN（Recurrent Neural Network，循环神经网络）是一类专门用于处理序列数据的神经网络。与前馈神经网络不同，RNN 能够保留先前时间步的信息，通过循环连接实现对序列数据的建模。

**核心思想**：在序列的每个位置，网络不仅使用当前输入，还使用前一个时间步的隐藏状态（hidden state）。

### 1.2 RNN 的结构

**数学表达式**：
- 隐藏状态：$h_t = f(W_{hh} h_{t-1} + W_{xh} x_t + b_h)$
- 输出：$y_t = g(W_{hy} h_t + b_y)$

其中：
- $W_{hh}$：隐藏层到隐藏层的权重矩阵
- $W_{xh}$：输入层到隐藏层的权重矩阵
- $W_{hy}$：隐藏层到输出层的权重矩阵
- $f$：激活函数（通常为 tanh 或 ReLU）
- $g$：输出激活函数（如 softmax）

### 1.3 RNN 的类型

| 类型 | 输入 | 输出 | 应用场景 |
|------|------|------|----------|
| 一对一 | 单个向量 | 单个向量 | 传统神经网络 |
| 一对多 | 单个向量 | 序列 | 图像描述生成 |
| 多对一 | 序列 | 单个向量 | 文本分类、情感分析 |
| 多对多 | 序列 | 序列 | 机器翻译、文本摘要 |

---

## 二、LSTM（长短期记忆网络）

### 2.1 梯度消失问题

传统 RNN 在处理长序列时存在梯度消失问题，导致难以学习到长期依赖关系。LSTM 通过引入门控机制解决了这一问题。

### 2.2 LSTM 的结构

LSTM 单元包含三个门控：

1. **遗忘门（Forget Gate）**：决定从细胞状态中丢弃哪些信息
   - $f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$

2. **输入门（Input Gate）**：决定哪些新信息存储到细胞状态中
   - $i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)$
   - $\tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C)$

3. **输出门（Output Gate）**：决定输出什么
   - $o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)$
   - $h_t = o_t \cdot \tanh(C_t)$

**细胞状态更新**：
- $C_t = f_t \cdot C_{t-1} + i_t \cdot \tilde{C}_t$

### 2.3 LSTM 与 RNN 的对比

| 特性 | 传统 RNN | LSTM |
|------|----------|------|
| 长期依赖 | 差 | 好 |
| 梯度消失 | 严重 | 缓解 |
| 参数数量 | 少 | 多 |
| 训练难度 | 适中 | 较大 |

---

## 三、文本分类任务

### 3.1 IMDB 数据集

IMDB 电影评论情感数据集包含 50,000 条电影评论，分为训练集（25,000条）和测试集（25,000条），正负样本各占一半。

**数据格式**：
- 正面评论：`pos/` 文件夹下的 `.txt` 文件
- 负面评论：`neg/` 文件夹下的 `.txt` 文件

### 3.2 数据预处理流程

1. **分词（Tokenization）**：将文本拆分为单词
2. **构建词汇表（Vocabulary）**：建立单词到索引的映射
3. **文本编码**：将文本转换为索引序列
4. **序列填充（Padding）**：使所有序列长度一致

### 3.3 模型架构

输入层 → 词嵌入层 → LSTM层 → 全连接层 → 输出层

**各层作用**：
- **词嵌入层**：将单词索引转换为稠密向量
- **LSTM层**：捕捉序列中的上下文信息
- **全连接层**：将隐藏状态映射到分类空间
- **输出层**：使用 softmax 输出分类概率

---

## 四、代码实现要点

### 4.1 词汇表构建

```python
from torchtext.vocab import build_vocab_from_iterator

def build_vocab(train_iter, max_size=30000):
    vocab = build_vocab_from_iterator(
        yield_tokens(train_iter),
        specials=["<pad>", "<unk>"],
        max_tokens=max_size
    )
    vocab.set_default_index(vocab["<unk>"])
    return vocab
```

### 4.2 数据加载

```python
def collate_batch(batch, vocab):
    texts, labels = [], []
    for label, text in batch:
        texts.append(torch.tensor(text_pipeline(text, vocab)))
        labels.append(label_pipeline(label))
    
    # 对序列进行填充
    texts = torch.nn.utils.rnn.pad_sequence(
        texts,
        batch_first=True,
        padding_value=0
    )
    return texts, torch.tensor(labels)
```

### 4.3 模型定义

```python
class RNNClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x):
        embedded = self.embedding(x)  # [B, T, E]
        lstm_out, (hidden, cell) = self.lstm(embedded)
        out = self.dropout(hidden[-1])  # 取最后一个隐藏状态
        return self.fc(out)
```

---

## 五、训练与优化

### 5.1 损失函数与优化器

- **损失函数**：交叉熵损失（CrossEntropyLoss）
- **优化器**：Adam 优化器

### 5.2 训练流程

```python
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    
    for text, label in train_loader:
        text, label = text.to(device), label.to(device)
        
        optimizer.zero_grad()
        output = model(text)
        loss = criterion(output, label)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss:.4f}")
```

### 5.3 评估指标

- **准确率（Accuracy）**：正确分类的样本数占总样本数的比例
- **混淆矩阵**：用于分析分类错误的类型

---

## 六、常见问题与解决方案

### 6.1 过拟合问题

**表现**：训练集准确率高，测试集准确率低

**解决方案**：
1. 使用 Dropout 层
2. 增加训练数据
3. 正则化（L2 正则化）
4. 早停（Early Stopping）

### 6.2 梯度消失/爆炸

**表现**：训练过程中损失函数波动剧烈或停滞不前

**解决方案**：
1. 使用 LSTM/GRU 替代传统 RNN
2. 梯度裁剪（Gradient Clipping）
3. 使用合适的初始化方法

### 6.3 序列长度不一致

**解决方案**：
1. 序列填充（Padding）
2. 序列截断（Truncation）
3. 使用 PackedSequence

---

## 七、扩展阅读

### 7.1 相关模型

1. **GRU（门控循环单元）**：LSTM 的简化版本
2. **BiLSTM（双向 LSTM）**：同时考虑前向和后向上下文
3. **Transformer**：基于自注意力机制的模型

### 7.2 改进方向

1. 使用预训练词向量（如 GloVe、Word2Vec）
2. 尝试不同的网络结构（如 CNN + LSTM）
3. 超参数调优（学习率、隐藏层维度等）
4. 使用更复杂的注意力机制