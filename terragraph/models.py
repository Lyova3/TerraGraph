"""Compact image and graph classifiers. Each returns unnormalized class scores."""
import torch
from torch import nn
from torch.nn import functional as F

GRAPH_MODELS = ("gcn", "gat", "no_edges")
MODELS = ("cnn", "vit", *GRAPH_MODELS)


class ConvNet(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        layers = []
        channels = 3
        for width, stride, kernel, pad in ((16, 4, 4, 0), (32, 2, 3, 1), (48, 2, 3, 1)):
            layers.extend([nn.Conv2d(channels, width, kernel, stride=stride, padding=pad, bias=False),
                           nn.BatchNorm2d(width), nn.GELU()])
            channels = width
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Linear(channels, n_classes)

    def forward(self, image):
        return self.head(self.encoder(image).mean(dim=(2, 3)))


class PatchTransformer(nn.Module):
    def __init__(self, n_classes=10, width=32):
        super().__init__()
        self.patch = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(3, width, 8, stride=8))
        self.position = nn.Parameter(torch.randn(1, 16, width) * .02)
        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(width, 4, dim_feedforward=2 * width, dropout=.1,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(2)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, n_classes))

    def forward(self, image):
        tokens = self.patch(image).flatten(2).transpose(1, 2) + self.position
        return self.head(self.blocks(tokens).mean(1))


def normalize(a):
    """Symmetric GCN normalization. Padded rows have degree zero and stay zero."""
    scale = a.sum(-1).float().clamp_min(1).rsqrt()
    return a.float() * scale[:, :, None] * scale[:, None, :]


class MessageBlock(nn.Module):
    def __init__(self, width, attention):
        super().__init__()
        self.project = nn.Linear(width, width, bias=False)
        self.score = nn.Linear(width, 2, bias=False) if attention else None
        self.norm = nn.LayerNorm(width)

    def forward(self, x, adjacency, mask):
        value = self.project(x)
        if self.score is not None:
            # Factor the additive GAT score into two scalar projections per region.
            left, right = self.score(value).unbind(-1)
            scores = F.leaky_relu(left[:, :, None] + right[:, None, :], .2)
            # Finite sentinel avoids softmax over all -inf in padded rows.
            weights = scores.masked_fill(~adjacency, -1e9).softmax(-1) * adjacency
        else:
            weights = adjacency
        update = self.norm(torch.bmm(weights, value))
        return (x + F.gelu(update)) * mask


class RegionNet(nn.Module):
    """no_edges uses the same weights and computation as GCN with identity adjacency."""
    def __init__(self, kind, n_classes=10, width=64):
        super().__init__()
        self.kind = kind
        self.embed = nn.Sequential(nn.Linear(9, width), nn.GELU())
        self.layers = nn.ModuleList(MessageBlock(width, kind == "gat") for _ in range(3))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, n_classes))

    def forward(self, features, a):
        valid = a.diagonal(dim1=-2, dim2=-1)
        mask = valid.unsqueeze(-1).float()
        if self.kind == "no_edges":
            a = torch.diag_embed(valid)
        adjacency = a if self.kind == "gat" else normalize(a)
        h = self.embed(features) * mask
        for layer in self.layers:
            h = layer(h, adjacency, mask)
        return self.head(h.sum(1) / mask.sum(1).clamp_min(1))


def make_model(name):
    if name == "cnn":
        return ConvNet()
    if name == "vit":
        return PatchTransformer()
    if name in GRAPH_MODELS:
        return RegionNet(name)
    raise ValueError(f"Unknown architecture: {name}")
