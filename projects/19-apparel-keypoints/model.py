"""The small model: random changes to training photos, training, and finding points. See PRD.md.

Positions are in pixels from the photo's top-left corner, so the centre of the first pixel is at (0.5, 0.5).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision.transforms.functional import adjust_brightness, adjust_contrast, adjust_hue, adjust_saturation

import core

BATCH, LEARNING_RATE, WEIGHT_DECAY, SIGMA = 8, 3e-4, 1e-4, 2.0
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SIZE = np.array([core.WIDTH, core.HEIGHT], dtype=float)
DEVICE = "cuda"


# ---------------- the model ----------------
class Up(nn.Module):
    def __init__(self, deep, skip, out):
        super().__init__()
        self.mix = nn.Sequential(
            nn.Conv2d(deep + skip, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU(inplace=True),
            nn.Conv2d(out, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU(inplace=True))

    def forward(self, deep, skip):
        deep = F.interpolate(deep, scale_factor=2, mode="bilinear", align_corners=False)
        return self.mix(torch.cat([deep, skip], dim=1))


class Net(nn.Module):
    """A U-Net with a ResNet-18 encoder. Its 23 heatmaps are half the photo's width and height."""

    def __init__(self, imagenet=True):
        super().__init__()
        r = torchvision.models.resnet18()
        if imagenet:
            weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
            r.load_state_dict(weights.get_state_dict(progress=False, check_hash=True, weights_only=True))
        self.stem, self.pool = nn.Sequential(r.conv1, r.bn1, r.relu), r.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.up4, self.up3 = Up(512, 256, 256), Up(256, 128, 128)
        self.up2, self.up1 = Up(128, 64, 64), Up(64, 64, 64)
        self.head = nn.Conv2d(64, core.HEATMAPS, 1)
        nn.init.constant_(self.head.bias, -4.0)  # starts with low values, because most of each heatmap is empty

    def forward(self, x):
        half = self.stem(x)
        quarter = self.layer1(self.pool(half))
        eighth = self.layer2(quarter)
        sixteenth = self.layer3(eighth)
        x = self.up4(self.layer4(sixteenth), sixteenth)
        x = self.up3(x, eighth)
        x = self.up2(x, quarter)
        return self.head(self.up1(x, half))


# ---------------- random changes ----------------
def random_change(rng, kind, points, visible, hull, tries=10):
    """A random flip, turn, scale and shift. Each point p moves to A @ p + b, then the points are put in order."""
    centre = SIZE / 2
    for _ in range(tries):
        flip = -1.0 if rng.random() < 0.5 else 1.0
        turn, scale = math.radians(rng.uniform(-30, 30)), rng.uniform(0.8, 1.2)
        c, s = math.cos(turn), math.sin(turn)
        A = scale * np.array([[c, -s], [s, c]]) @ np.diag([flip, 1.0])
        b = centre + rng.uniform(-0.1, 0.1, 2) * SIZE - A @ centre
        moved = points @ A.T + b
        if ((moved[visible] >= 0) & (moved[visible] < SIZE)).all():
            break
    else:
        A, b = np.eye(2), np.zeros(2)
        moved = points.copy()
    edge = np.clip(hull @ A.T + b, 0, SIZE)
    box = np.concatenate([edge.min(axis=0), edge.max(axis=0) - edge.min(axis=0)])
    order = core.order_rule(kind, moved, box)
    return A, b, moved[order], visible[order]


def change_photos(x, changes):
    """Apply each (A, b) to its photo. Parts from outside the original photo are 0, the average ImageNet colour."""
    D = np.diag(2 / SIZE)
    theta = []
    for A, b in changes:
        back = np.linalg.inv(A)
        theta.append(np.column_stack([D @ back @ np.linalg.inv(D), D @ back @ (SIZE / 2 - b) - 1]))
    theta = torch.tensor(np.array(theta), dtype=torch.float32, device=x.device)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def random_colours(rng, x):
    """x holds values from 0 to 1. Each photo gets its own random change."""
    out = []
    for photo in x:
        photo = adjust_brightness(photo, rng.uniform(0.7, 1.3))
        photo = adjust_contrast(photo, rng.uniform(0.7, 1.3))
        photo = adjust_saturation(photo, rng.uniform(0.7, 1.3))
        out.append(adjust_hue(photo, rng.uniform(-0.03, 0.03)))
    return torch.stack(out)


def normalise(x):
    mean, std = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (x - mean) / std


def draw_targets(points, device):
    """A Gaussian for each point, on a heatmap half the size of the photo."""
    rows = torch.arange(core.HEIGHT // 2, device=device) + 0.5
    cols = torch.arange(core.WIDTH // 2, device=device) + 0.5
    p = torch.tensor(points / 2, dtype=torch.float32, device=device)
    dx2 = (cols[None, :] - p[:, :1]) ** 2
    dy2 = (rows[None, :] - p[:, 1:]) ** 2
    return torch.exp(-(dy2[:, :, None] + dx2[:, None, :]) / (2 * SIGMA ** 2))


# ---------------- training ----------------
def train(items, photos, epochs, check_at=(), check=None, seed=42):
    """Train on the photos (a uint8 tensor: photo, colour, row, column). Returns the model and check(model)'s
    result after each number of epochs in check_at."""
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(seed)
    net = Net().to(DEVICE)
    optimiser = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(DEVICE)
    results = {}
    for epoch in range(1, epochs + 1):
        net.train()
        order = rng.permutation(len(items))
        for start in range(0, len(order), BATCH):
            chosen = order[start:start + BATCH]
            if len(chosen) < 2:  # too few for batch normalisation
                continue
            x = random_colours(rng, photos[torch.from_numpy(chosen)].to(DEVICE).float() / 255)
            changes, used, points = [], [], []
            for row, i in enumerate(chosen):
                item = items[i]
                A, b, moved, visible = random_change(rng, item["kind"], item["points"], item["visible"], item["hull"])
                changes.append((A, b))
                first = core.START[item["kind"]]
                for n in np.flatnonzero(visible):
                    used.append((row, first + int(n)))
                    points.append(moved[n])
            if not used:
                continue
            x = change_photos(normalise(x), changes)
            rows, heatmaps = (torch.tensor(v, device=DEVICE) for v in zip(*used))
            with torch.autocast(DEVICE, dtype=torch.float16):
                out = net(x)
            loss = F.binary_cross_entropy_with_logits(out.float()[rows, heatmaps], draw_targets(np.array(points), DEVICE))
            if not torch.isfinite(loss):
                raise RuntimeError("the training loss isn't a finite number")
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
        if epoch in check_at:
            results[epoch] = check(net)
    return net, results


# ---------------- finding points ----------------
def find_point(heat):
    """The weighted average position in the 5x5 area around the highest value, in photo pixels. Also that value."""
    i, j = np.unravel_index(int(heat.argmax()), heat.shape)
    rows = np.arange(max(i - 2, 0), min(i + 3, heat.shape[0]))
    cols = np.arange(max(j - 2, 0), min(j + 3, heat.shape[1]))
    area = heat[np.ix_(rows, cols)].astype(float)
    total = area.sum()
    if total <= 0:
        return np.array([j + 0.5, i + 0.5]) * 2, float(heat[i, j])
    x = float((area.sum(axis=0) * (cols + 0.5)).sum() / total)
    y = float((area.sum(axis=1) * (rows + 0.5)).sum() / total)
    return np.array([x, y]) * 2, float(heat[i, j])


def predict(net, items, photos):
    """The predicted points for each photo, and its confidence: the lowest peak among its type's heatmaps."""
    net.eval()
    predictions, confidence = [], []
    with torch.inference_mode():
        for start in range(0, len(items), 16):
            x = normalise(photos[start:start + 16].to(DEVICE).float() / 255)
            with torch.autocast(DEVICE, dtype=torch.float16):
                out = net(x)
            heat = out.float().sigmoid().cpu().numpy()
            if not np.isfinite(heat).all():
                raise RuntimeError("a heatmap has a value that isn't a finite number")
            for item, h in zip(items[start:start + 16], heat, strict=True):
                first = core.START[item["kind"]]
                found = [find_point(h[first + n]) for n in range(len(core.NAMES[item["kind"]]))]
                predictions.append(np.array([p for p, _ in found]))
                confidence.append(min(peak for _, peak in found))
    return predictions, np.array(confidence)
