import torch
import torch.nn as nn


class SmallFileNet(nn.Module):          # 14,214 parameters
    def __init__(self, vocab=50, classes=14):
        super().__init__()
        self.embed = nn.Embedding(vocab, 32, padding_idx=0)
        self.convs = nn.ModuleList(
            [nn.Conv1d(32, 24, k, padding=k // 2) for k in (3, 5, 7)]
        )
        self.head = nn.Linear(72, classes)

    def forward(self, ids):             # (batch, 64)
        x = self.embed(ids).transpose(1, 2)
        x = torch.cat([conv(x).relu().amax(dim=2) for conv in self.convs], dim=1)
        return self.head(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, padding=1)
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x):
        return x + self.norm(self.conv(x)).relu()


class LargeFileNet(nn.Module):          # 1,010,702 parameters
    def __init__(self, vocab=50, classes=14):
        super().__init__()
        self.embed = nn.Embedding(vocab, 128, padding_idx=0)
        self.convs = nn.ModuleList(
            [nn.Conv1d(128, 128, k, padding=k // 2) for k in (3, 5, 7)]
        )
        self.mix = nn.Conv1d(384, 256, 1)
        self.blocks = nn.Sequential(*[ResidualBlock(256) for _ in range(3)])
        self.head = nn.Sequential(
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, classes),
        )

    def forward(self, ids):             # (batch, 64)
        mask = (ids != 0).unsqueeze(1)
        x = self.embed(ids).transpose(1, 2)
        x = torch.cat([conv(x).relu() for conv in self.convs], dim=1)
        x = self.blocks(self.mix(x).relu())
        peak = x.amax(dim=2)
        mean = (x * mask).sum(dim=2) / mask.sum(dim=2).clamp(min=1)
        return self.head(torch.cat([peak, mean], dim=1))