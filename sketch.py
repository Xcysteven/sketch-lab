"""Shared drawing preprocessing and the classifier."""
import random

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

SIZE = 32


def normalize(ink):
    """Input is an L image with white ink on black. Crop using visible ink only."""
    tile = Image.new("L", (SIZE, SIZE))
    box = ink.getbbox()
    if box:
        crop = ink.crop(box)
        scale = (SIZE - 4) / max(crop.size)
        w, h = [max(1, round(v * scale)) for v in crop.size]
        tile.paste(crop.resize((w, h), Image.Resampling.LANCZOS),
                   ((SIZE - w) // 2, (SIZE - h) // 2))
    return tile


def render(strokes, fraction, width=6):
    """Cut by elapsed pen time first. Even a single long stroke can be partial."""
    cutoff = fraction * strokes[-1][2][-1]
    paths = [[(x, y) for x, y, t in zip(*s) if t <= cutoff] for s in strokes]
    points = [point for path in paths for point in path]
    ink = Image.new("L", (128, 128))
    if not points:
        return ink
    xs, ys = zip(*points)
    x0, y0 = min(xs), min(ys)
    scale = 112 / max(1, max(xs) - x0, max(ys) - y0)
    brush = ImageDraw.Draw(ink)
    for path in paths:
        if not path:
            continue
        xy = [(round(8 + (x-x0)*scale), round(8 + (y-y0)*scale)) for x, y in path]
        brush.line(xy, fill=255, width=width, joint="curve")
        for x, y in (xy[0], xy[-1]):
            radius = width // 2
            brush.ellipse((x-radius, y-radius, x+radius, y+radius), fill=255)
    return ink


def erase(ink, key):
    """Pass a brush through ink, rejecting masks that empty most of the canvas."""
    rng = random.Random(str(key))
    ys, xs = np.nonzero(np.asarray(ink))
    for _ in range(12):
        if not len(xs):
            break
        i = rng.randrange(len(xs))
        x, y = int(xs[i]), int(ys[i])
        dx, dy = rng.randint(-26, 26), rng.randint(-26, 26)
        edited = ink.copy()
        brush = ImageDraw.Draw(edited)
        brush.line([(x-dx, y-dy), (x, y), (x+dx, y+dy)], fill=0,
                   width=rng.randint(10, 22))
        remaining = np.count_nonzero(np.asarray(edited))
        if 0.60 <= remaining / len(xs) <= 0.97:
            return edited
    return None


def classifier(classes):
    layers = []
    channels = 1
    for width in (16, 32, 48):
        layers.extend([nn.Conv2d(channels, width, 3, padding=1),
                       nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2)])
        channels = width
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(48 * 4 * 4, classes))


def tensor(images):
    return torch.from_numpy(np.stack([np.asarray(im) for im in images])).float().unsqueeze(1) / 255
