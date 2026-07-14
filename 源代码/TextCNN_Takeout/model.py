"""
模型定义：TextCNN（主体）、BiLSTM、TextCNN-BiLSTM
外卖评论情感分析项目
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    """主体模型：TextCNN（多尺度卷积）"""

    def __init__(self, vocab_size, embedding_dim=128, num_classes=2,
                 num_filters=64, filter_sizes=[2, 3, 4], dropout_rate=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, num_filters, fs)
            for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(num_filters * len(filter_sizes), num_classes)

    def forward(self, x):
        # x: (batch, seq_len)
        emb = self.embedding(x).permute(0, 2, 1)  # (batch, embed, seq)
        outs = []
        for conv in self.convs:
            c = F.relu(conv(emb))                    # (batch, F, *)
            p = F.max_pool1d(c, c.size(2)).squeeze(2)
            outs.append(p)
        feat = torch.cat(outs, dim=1)
        return self.classifier(self.dropout(feat))


class BiLSTMModel(nn.Module):
    """对照模型 1：BiLSTM"""

    def __init__(self, vocab_size, embedding_dim=128, num_classes=2,
                 hidden_dim=64, dropout_rate=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True,
                            bidirectional=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        emb = self.embedding(x)
        out, _ = self.lstm(emb)
        feat = out[:, -1, :]
        return self.classifier(self.dropout(feat))


class TextCNN_BiLSTM(nn.Module):
    """对照模型 2：TextCNN-BiLSTM 融合"""

    def __init__(self, vocab_size, embedding_dim=128, num_classes=2,
                 num_filters=64, filter_sizes=[2, 3, 4],
                 lstm_hidden_dim=64, dropout_rate=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, num_filters, fs)
            for fs in filter_sizes
        ])
        self.textcnn_dropout = nn.Dropout(dropout_rate)

        self.bilstm = nn.LSTM(embedding_dim, lstm_hidden_dim,
                              batch_first=True, bidirectional=True)
        self.bilstm_dropout = nn.Dropout(dropout_rate)

        fusion_dim = num_filters * len(filter_sizes) + lstm_hidden_dim * 2
        self.fc = nn.Linear(fusion_dim, 128)
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        emb = self.embedding(x)

        # TextCNN
        cnn_in = emb.permute(0, 2, 1)
        cnn_outs = []
        for conv in self.convs:
            c = F.relu(conv(cnn_in))
            p = F.max_pool1d(c, c.size(2)).squeeze(2)
            cnn_outs.append(p)
        cnn_feat = self.textcnn_dropout(torch.cat(cnn_outs, dim=1))

        # BiLSTM
        lstm_out, _ = self.bilstm(emb)
        lstm_feat = self.bilstm_dropout(lstm_out[:, -1, :])

        # 融合
        combined = torch.cat([cnn_feat, lstm_feat], dim=1)
        out = F.relu(self.fc(combined))
        out = self.dropout(out)
        return self.classifier(out)


def build_model(model_name: str, vocab_size: int, **kwargs):
    """模型工厂"""
    models = {
        'textcnn': TextCNN,
        'bilstm': BiLSTMModel,
        'textcnn_bilstm': TextCNN_BiLSTM,
    }
    if model_name not in models:
        raise ValueError(f'未知模型: {model_name}, 可选: {list(models.keys())}')
    return models[model_name](vocab_size, **kwargs)
