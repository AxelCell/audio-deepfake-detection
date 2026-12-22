"""ResNeXt-style classifier for (1, n_features, n_frames) inputs.

Follows the idea in Tahaoglu et al. (2025): residual blocks whose middle
convolution is split into `cardinality` parallel groups. Groups give the block
several independent paths for the same parameter cost, which is the ResNeXt
idea. Sized small so it trains on a laptop CPU; widths and depth come from
config.yaml, so experiment E3 (model capacity) only changes the config.

Output is two logits, index 0 = real, index 1 = fake (same as LABEL_MAP).
"""

import torch
from torch import nn


class ResNeXtBlock(nn.Module):
    """1x1 -> grouped 3x3 -> 1x1, with a shortcut. Stride 2 halves both axes."""

    def __init__(self, in_ch, out_ch, cardinality, stride=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, stride=stride, padding=1, groups=cardinality, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        # When the shape changes the shortcut needs a 1x1 conv to match it.
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.shortcut(x))


class ResNeXt(nn.Module):
    def __init__(self, stem_channels=32, stage_channels=(32, 64, 128), blocks_per_stage=(2, 2, 2),
                 cardinality=8, dropout=0.3, n_classes=2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, stem_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(stem_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        layers, in_ch = [], stem_channels
        for i, (ch, n) in enumerate(zip(stage_channels, blocks_per_stage)):
            for j in range(n):
                stride = 2 if (i > 0 and j == 0) else 1
                layers.append(ResNeXtBlock(in_ch, ch, cardinality, stride))
                in_ch = ch
        self.stages = nn.Sequential(*layers)
        # Average over the whole time-frequency map, so any clip length works.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_ch, n_classes))

    def forward(self, x):
        return self.head(self.pool(self.stages(self.stem(x))))


def build_model(config):
    m = config["model"]
    return ResNeXt(m["stem_channels"], m["stage_channels"], m["blocks_per_stage"],
                   m["cardinality"], m["dropout"])


def bonafide_score(logits):
    """Higher = more likely real, the ASVspoof convention for scores."""
    return logits[:, 0] - logits[:, 1]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
