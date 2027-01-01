"""Batch assembly with on-device augmentation. Chest radiographs are never mirrored."""
import math

import torch
import torch.nn.functional as F

IMG = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def normalise(x):
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def make_batch(split, idx, train, chest, device):
    """Returns images in [0, 1], evidence masks and labels."""
    x = torch.from_numpy(split["X"][idx]).to(device).permute(0, 3, 1, 2).float() / 255
    e = torch.from_numpy(split["E"][idx]).to(device)[:, None].float()
    y = torch.from_numpy(split["y"][idx]).long().to(device)
    if not train:
        return (F.interpolate(x, (IMG, IMG), mode="bilinear", align_corners=False),
                F.interpolate(e, (IMG, IMG), mode="nearest"), y)
    n = len(idx)
    ang = (torch.rand(n, device=device) * 2 - 1) * math.radians(10 if chest else 30)
    sc = torch.rand(n, device=device) * 0.25 + 0.75
    fx = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    if chest:
        fx = fy = torch.ones_like(fx)
    else:
        fy = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    th = torch.zeros(n, 2, 3, device=device)
    th[:, 0, 0], th[:, 0, 1] = torch.cos(ang) * sc * fx, -torch.sin(ang) * sc * fy
    th[:, 1, 0], th[:, 1, 1] = torch.sin(ang) * sc * fx, torch.cos(ang) * sc * fy
    th[:, :, 2] = (torch.rand(n, 2, device=device) * 2 - 1) * (1 - sc)[:, None]
    grid = F.affine_grid(th, (n, 3, IMG, IMG), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    e = F.grid_sample(e, grid, mode="nearest", padding_mode="reflection", align_corners=False)
    b = 1 + (torch.rand(n, 1, 1, 1, device=device) - 0.5) * 0.2
    c = 1 + (torch.rand(n, 1, 1, 1, device=device) - 0.5) * 0.2
    mu = x.mean((2, 3), keepdim=True)
    return ((x - mu) * c + mu * b).clamp(0, 1), e, y
