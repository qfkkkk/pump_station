"""
双向LSTM模型
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset


class BidirectionalLSTMModel(nn.Module):
    
    """双向LSTM模型"""
    def __init__(self, input_size, hidden_size=100, num_layers=3, output_size=24, dropout=0.2):
        super(BidirectionalLSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # 双向LSTM层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
        
        # 全连接层（双向LSTM输出维度是2*hidden_size）
        self.fc1 = nn.Linear(hidden_size * 2, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        
        # 激活函数
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # 双向LSTM前向传播
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # 只取最后一个时间步的输出
        last_output = lstm_out[:, -1, :]
        
        # 全连接层
        x = self.dropout(last_output)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x