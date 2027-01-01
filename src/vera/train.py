"""One training run: fine-tune, keep the best checkpoint, save validation and test logits."""
import math
import random
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from .augment import IMG, make_batch, normalise
from .method import VARIANTS, GroupDRO, RouteAdversary, class_weights, reversal_strength, route_weights
from .mixing import mix

LR, ADV_LR, WEIGHT_DECAY, CLIP_NORM = 1e-4, 1e-3, 0.05, 5.0


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _forward(model, x):
    fmap = model.forward_features(normalise(x))
    feat = model.forward_head(fmap, pre_logits=True)
    return model.get_classifier()(feat), feat, fmap


@torch.no_grad()
def _cam_evidence(model, x, y, amp):
    """Class-evidence map of the labelled class, scaled to [0, 1] (CLMix on chest radiographs)."""
    was = model.training
    model.eval()
    with torch.autocast(x.device.type, enabled=amp):
        fmap = _forward(model, x)[2]
    model.train(was)
    fmap, w = fmap.float(), model.get_classifier().weight.float()[y]
    if fmap.ndim == 3:
        fmap = fmap[:, getattr(model, "num_prefix_tokens", 1):]
        s = int(math.sqrt(fmap.shape[1]))
        fmap = fmap.transpose(1, 2).reshape(len(x), -1, s, s)
    cam = F.relu(F.interpolate(torch.einsum("bchw,bc->bhw", fmap, w)[:, None], (IMG, IMG), mode="bilinear",
                               align_corners=False))
    top = cam.amax((2, 3), keepdim=True)
    return torch.where(top > 0, cam / (top + 1e-6), torch.ones_like(cam))


@torch.no_grad()
def predict(model, split, chest, device, amp, batch_size=128):
    model.eval()
    out = []
    for i in range(0, len(split["y"]), batch_size):
        x, _, _ = make_batch(split, np.arange(i, min(i + batch_size, len(split["y"]))), False, chest, device)
        with torch.autocast(device, enabled=amp):
            out.append(_forward(model, x)[0].float().cpu())
    return torch.cat(out).numpy()


def default_schedule(data):
    """(batch size, epochs, warm-up share) used in the study."""
    n = len(data["train"]["y"])
    if not data["chest"]:
        return 64, 15, 1 / 15
    bs = 24 if n < 1000 else 64
    return bs, int(min(300, max(25, math.ceil(1000 / max(1, n // bs))))), 0.1


def train_run(data, variant, backbone, seed, out_file, device="cuda", pretrained=True, schedule=None, verbose=True):
    """Train one (variant, backbone, seed) and write logits, labels, strata and groups to ``out_file``."""
    v, chest, C = VARIANTS[variant], data["chest"], data["n_classes"]
    if chest and (v.weights or v.adversary or v.group_dro):
        raise ValueError("route-based variants are defined for HAM10000 only")
    seed_everything(seed)
    tr, va, amp = data["train"], data["val"], device == "cuda"
    R = 2 if chest else 3
    model = timm.create_model(backbone, pretrained=pretrained, num_classes=C).to(device)
    cw = torch.tensor(class_weights(tr["y"], C), dtype=torch.float32, device=device)
    rw = torch.tensor(route_weights(tr["r"], R, v.eps) if v.weights else np.ones(R), dtype=torch.float32, device=device)
    severity = torch.tensor(data["severity"], device=device)
    adv = RouteAdversary(model.num_features, C, R, v.conditional).to(device) if v.adversary else None
    dro = GroupDRO(C, R, device) if v.group_dro else None

    bs, epochs, warm = schedule or default_schedule(data)
    steps = max(1, len(tr["y"]) // bs)
    groups = [{"params": model.parameters(), "lr": LR}] + ([{"params": adv.parameters(), "lr": ADV_LR}] if adv else [])
    opt = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=epochs * steps,
                                                pct_start=warm)
    scaler = torch.amp.GradScaler(device, enabled=amp)
    # HAM10000: biopsy validation images, unless the variant selects on all; chest: all source-site images
    keep = va["r"] == 0 if (not chest and v.select_on_reference) else np.ones(len(va["y"]), bool)
    best, state, step = -1.0, None, 0
    for epoch in range(epochs):
        model.train()
        order, total = np.random.permutation(len(tr["y"])), 0.0
        for i in range(steps):
            idx = order[i * bs:(i + 1) * bs]
            x, e, y = make_batch(tr, idx, True, chest, device)
            r = torch.from_numpy(tr["r"][idx]).long().to(device)
            evidence = e
            if data["evidence"] == "cam" and epoch >= 2:
                evidence = lambda x=x, y=y: _cam_evidence(model, x, y, amp)  # noqa: E731
            x, target = mix(v.mixing, x, evidence, y, C, severity)
            with torch.autocast(device, enabled=amp):
                logits, feat, _ = _forward(model, x)
            per_image = -(target * cw * F.log_softmax(logits.float(), 1)).sum(1)
            loss = dro(per_image, y, r) if dro else (rw[r] * per_image).mean()
            if adv:
                loss = loss + adv.loss(feat.float(), y, r, reversal_strength(step / (epochs * steps)))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step, total = step + 1, total + loss.item()
        pred = predict(model, va, chest, device, amp).argmax(1)
        f1 = f1_score(va["y"][keep], pred[keep], average="macro", labels=np.unique(va["y"][keep]), zero_division=0)
        if f1 >= best:
            best, state = f1, {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        if verbose:
            print(f"  epoch {epoch + 1:3d}/{epochs}  loss {total / steps:.3f}  selection macro-F1 {f1:.3f}", flush=True)
    model.load_state_dict(state)
    te = data["test"]
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_file, val_logits=predict(model, va, chest, device, amp), val_y=va["y"], val_stratum=va["r"],
                        test_logits=predict(model, te, chest, device, amp), test_y=te["y"], test_stratum=te["r"],
                        test_group=te["g"].astype(str))
    return best
