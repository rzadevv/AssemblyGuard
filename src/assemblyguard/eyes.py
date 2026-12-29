"""Network that reads the offset to the socket from one wrist picture."""

import time

import numpy as np
import torch
from torch import nn

from assemblyguard.wrist_view import PER_CELL

SCALE = np.array([0.005, 0.005, 0.012, 0.1], np.float32)
CENTRE = np.array([0.0, 0.0, 0.025, 0.0], np.float32)


def network():
    """Small CNN. Pixels are folded into channels first, which makes it fast enough for a CPU."""

    def conv(inside, outside, stride=1):
        return nn.Sequential(nn.Conv2d(inside, outside, 3, stride, 1, bias=False), nn.BatchNorm2d(outside), nn.ReLU())

    return nn.Sequential(
        nn.PixelUnshuffle(4),
        conv(16, 32),
        conv(32, 64, 2),
        conv(64, 64),
        conv(64, 96, 2),
        conv(96, 96),
        conv(96, 128, 2),
        conv(128, 128),
        nn.Conv2d(128, 32, 1),
        nn.Flatten(),
        nn.Linear(32 * 49, 256),
        nn.ReLU(),
        nn.Linear(256, 8),
    )


def read(model, images):
    """Offsets and their expected errors."""
    with torch.no_grad():
        out = torch.cat(
            [
                model(torch.as_tensor(part)[:, None].float() / 127.5 - 1.0)
                for part in np.array_split(images, max(len(images) // 128, 1))
            ]
        )
    return out[:, :4].numpy() * SCALE + CENTRE, np.exp(out[:, 4:].clamp(-7.0, 3.0).numpy()) * SCALE


def disturb(pixels):
    """Add uneven light and random patches to the pictures."""
    count, _, high, wide = pixels.shape
    light = torch.nn.functional.interpolate(
        torch.randn(count, 1, 4, 4) * 0.25, (high, wide), mode='bilinear', align_corners=True
    )
    pixels = ((pixels + 1.0) * (1.0 + light)).clamp(0.0, 2.0) - 1.0
    for image in pixels:
        for _ in range(torch.randint(0, 4, ()).item()):
            h, w = torch.randint(8, 64, (2,)).tolist()
            y, x = torch.randint(0, high - h, ()).item(), torch.randint(0, wide - w, ()).item()
            image[:, y : y + h, x : x + w] = 2.0 * torch.rand(()) - 1.0
    return pixels


def train(images, truth, minutes, seed, log, augment):
    """Train the network. The last 5% of the pictures are only used to correct the predicted errors."""
    kept = len(images) // (20 * PER_CELL) * PER_CELL
    assert kept, 'too few pictures'
    images, truth, last_images, last_truth = images[:-kept], truth[:-kept], images[-kept:], truth[-kept:]

    torch.manual_seed(seed)
    model, rng = network().to(memory_format=torch.channels_last), np.random.default_rng(seed)
    target = torch.as_tensor((truth - CENTRE) / SCALE)
    optimiser = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-3)
    begin, step, total = time.time(), 0, 0.0
    while (share := (time.time() - begin) / (60.0 * minutes)) < 1.0:
        for group in optimiser.param_groups:
            group['lr'] = 2e-3 * min(1.0, step / 200.0) * (0.5 + 0.5 * np.cos(np.pi * share)) + 1e-6
        pick = np.sort(rng.integers(len(images), size=128))
        pixels = torch.as_tensor(images[pick])[:, None].float() / 127.5 - 1.0
        out = model((disturb(pixels) if augment else pixels).to(memory_format=torch.channels_last))
        error, spread = out[:, :4] - target[pick], out[:, 4:].clamp(-7.0, 3.0)
        loss = (
            (error.square() * torch.exp(-2.0 * spread) / 2.0 + spread).mean() if share > 0.1 else error.square().mean()
        )
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        total, step = 0.98 * total + 0.02 * error.detach().square().mean().item(), step + 1
        if step % 500 == 0:
            log(f'step {step} share {share:.2f} error {total**0.5:.4f} epochs {step * 128 / len(images):.1f}')
    found, spread = read(model.eval(), last_images)
    ratio = np.sqrt(np.mean(((found - last_truth) / spread) ** 2, axis=0))
    log(f'errors were {ratio.round(2)} times the stated spread, corrected')
    with torch.no_grad():
        model[-1].bias[4:] += torch.as_tensor(np.log(ratio), dtype=torch.float32)
    return model
