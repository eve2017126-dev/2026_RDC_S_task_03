import torch
import torch.nn as nn


class RNNClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim,
        hidden_dim,
        output_dim,
        num_layers=2,
        dropout_rate=0.5,
        bidirectional=True
    ):
        super().__init__()

        # =====================
        # Embedding层（加 dropout）
        # =====================
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embedding_dropout = nn.Dropout(dropout_rate)

        # =====================
        # BiLSTM
        # =====================
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        # =====================
        # LayerNorm（稳定训练）
        # =====================
        direction_factor = 2 if bidirectional else 1
        self.norm = nn.LayerNorm(hidden_dim * direction_factor)

        # =====================
        # 分类头（增强表达）
        # =====================
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim * direction_factor, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):

        # ===== Embedding =====
        embedded = self.embedding(x)
        embedded = self.embedding_dropout(embedded)

        # ===== LSTM =====
        lstm_out, (hidden, cell) = self.lstm(embedded)

        # ===== BiLSTM hidden拼接 =====
        if self.lstm.bidirectional:
            hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            hidden = hidden[-1]

        # ===== Norm（稳定训练）=====
        hidden = self.norm(hidden)

        # ===== 分类 =====
        out = self.classifier(hidden)

        return out