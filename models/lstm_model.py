# models/lstm_model.py

import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """
    Multivariate LSTM dự đoán giá Adj Close.
    Input: (batch, seq_len, input_size)
        - input_size = số features (ví dụ: 6)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()

        lstm_dropout = dropout if num_layers > 1 else 0.0

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )

        self.fc1 = nn.Linear(hidden_size, 25)
        self.fc2 = nn.Linear(25, 1)
        self.relu = nn.ReLU()
        self.dropout_fc = nn.Dropout(0.1)

        # Khởi tạo trọng số Linear bằng Xavier
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, input_size)
        """
        out, _ = self.lstm(x)              # (batch, seq_len, hidden)
        last_out = out[:, -1, :]           # (batch, hidden)

        x = self.fc1(last_out)             # (batch, 25)
        x = self.relu(x)
        x = self.dropout_fc(x)
        x = self.fc2(x)                    # (batch, 1)

        return x
