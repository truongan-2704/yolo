"""Additional bottleneck gates for the Prism ablations."""

import math

import torch
from torch import nn


def mlp(c, reduction):
    hidden = max(c // reduction, 1)
    return nn.Sequential(
        nn.Linear(c, hidden, bias=False), nn.ReLU(), nn.Linear(hidden, c, bias=False)
    )


class SE(nn.Module):
    def __init__(self, c, reduction=16):
        super().__init__()
        self.fc = mlp(c, reduction)

    def forward(self, x):
        return x * self.fc(x.mean((2, 3))).sigmoid()[:, :, None, None]


class ECA(nn.Module):
    def __init__(self, c):
        super().__init__()
        k = int((math.log2(c) + 1) / 2) | 1
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        a = self.conv(x.mean((2, 3)).unsqueeze(1)).squeeze(1)
        return x * a.sigmoid()[:, :, None, None]


class CBAM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc = mlp(c, 16)
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        a = self.fc(x.mean((2, 3))) + self.fc(x.amax((2, 3)))
        x = x * a.sigmoid()[:, :, None, None]
        maps = torch.cat((x.mean(1, keepdim=True), x.amax(1, keepdim=True)), 1)
        return x * self.spatial(maps).sigmoid()


def stable_descriptor(x, beta):
    # Smooth both moments with the same per-pixel magnitude floor.
    z = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    power = z.square() + 1e-6
    ratio = power.mean((2, 3)).sqrt() / power.sqrt().mean((2, 3))
    return z.abs().mean((2, 3)) + beta.flatten(1).to(z.dtype) * ratio


class StableMCG(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.beta = nn.Parameter(torch.ones(1, c, 1, 1))
        self.fc_down = nn.Linear(c, max(c // 4, 4), bias=False)
        self.fc_act = nn.SiLU()
        self.fc_up = nn.Linear(max(c // 4, 4), c, bias=False)

    def forward(self, x):
        d = stable_descriptor(x, self.beta).to(self.fc_down.weight.dtype)
        a = self.fc_up(self.fc_act(self.fc_down(d))).sigmoid()
        return x * a.to(x.dtype)[:, :, None, None]


GATES = {
    "se": SE,
    "eca": ECA,
    "cbam": CBAM,
    "stable": StableMCG,
    "se4": lambda c: SE(c, 4),
}


class CenteredSpatialGate(nn.Module):
    """Residual coefficient for FASR. Total multiplier is 0.5 + sigmoid(logit)."""

    def forward(self, logits):
        return logits.sigmoid() - 0.5
