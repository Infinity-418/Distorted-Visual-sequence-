import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    """Convolution + BatchNorm + ReLU block"""
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, s, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)

class CRNN(nn.Module):
    """
    Convolutional Recurrent Neural Network (CRNN) for visual sequence recognition.
    Extracts CNN features, aggregates over height pool, processes sequence with BiLSTM,
    and maps to output class log-probabilities.
    """
    def __init__(self, num_classes, rnn_hidden=256, rnn_layers=2):
        super().__init__()
        # CNN layers for feature extraction
        self.cnn = nn.Sequential(
            ConvBlock(1,   32),  nn.MaxPool2d(2, 2),    # (H/2, W/2)
            ConvBlock(32,  64),  nn.MaxPool2d(2, 2),    # (H/4, W/4)
            ConvBlock(64,  128),
            ConvBlock(128, 128), nn.MaxPool2d((2, 1)),  # (H/8, W/4)
            ConvBlock(128, 256),
            ConvBlock(256, 256), nn.MaxPool2d((2, 1)),  # (H/16, W/4)
            ConvBlock(256, 256, k=2, s=1, p=0),         # Squeeze height to 1
        )
        
        # Adaptive pooling to ensure height is 1
        self.height_pool = nn.AdaptiveAvgPool2d((1, None))
        
        # Bidirectional Recurrent Layer
        self.rnn = nn.LSTM(
            input_size=256, 
            hidden_size=rnn_hidden, 
            num_layers=rnn_layers,
            batch_first=False, 
            bidirectional=True, 
            dropout=0.3
        )
        
        # Linear projection to class log-probabilities
        self.fc  = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x):
        # x shape: (B, C, H, W)
        f = self.cnn(x)
        f = self.height_pool(f).squeeze(2)  # shape: (B, C, W')
        f = f.permute(2, 0, 1)             # shape: (W', B, C) — Sequence step first
        out, _ = self.rnn(f)               # shape: (W', B, 2 * rnn_hidden)
        
        # Apply LogSoftmax along class dimension for CTC Loss
        return F.log_softmax(self.fc(out), dim=2)
