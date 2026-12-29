"""Flow-matching policy that predicts the next targets of the tip. Needs PyTorch."""

import numpy as np
import torch
from torch import nn

HISTORY, CHUNK, REPLAN = 16, 16, 4
FLOW_STEPS = 8
ANCHOR = [0, 1, 2, 5]  # index of x, y, z and twist in the observation


def windows(observed, reference, done_tick):
    """Cut one demonstration into training samples: past observations, next targets, done.

    Targets are positions, with or without a twist.
    """
    ticks = np.arange(len(observed))
    past = np.maximum(ticks[:, None] + np.arange(1 - HISTORY, 1), 0)
    ahead = np.minimum(ticks[:, None] + np.arange(CHUNK), len(observed) - 1)
    return (
        observed[past].reshape(len(ticks), -1),
        reference[ahead] - observed[:, None, ANCHOR[: reference.shape[1]]],
        ticks[:, None] + np.arange(CHUNK) >= done_tick,
    )


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )

    def forward(self, x):
        return x + self.body(x)


class FlowPolicy(nn.Module):
    def __init__(self, observed_size, action_size=3, width=256):
        super().__init__()
        self.action_size = action_size
        for name, size in (
            ('input_mean', observed_size),
            ('input_std', observed_size),
            ('action_mean', action_size),
            ('action_std', action_size),
        ):
            self.register_buffer(name, torch.zeros(size) if name.endswith('mean') else torch.ones(size))
        self.encoder = nn.Sequential(nn.Linear(HISTORY * observed_size, width), Block(width), Block(width))
        self.done = nn.Linear(width, CHUNK)
        self.inlet = nn.Linear(width + action_size * CHUNK + 16, width)
        self.flow = nn.Sequential(
            Block(width), Block(width), Block(width), nn.LayerNorm(width), nn.Linear(width, action_size * CHUNK)
        )
        self.register_buffer('frequency', 2.0 ** torch.arange(8) * torch.pi / 2)

    def encode(self, past):
        shape = past.shape[0], HISTORY, -1
        return self.encoder(((past.reshape(shape) - self.input_mean) / self.input_std).flatten(1))

    def velocity(self, context, noisy, time):
        phase = time[:, None] * self.frequency
        return self.flow(self.inlet(torch.cat((context, noisy, phase.sin(), phase.cos()), 1)))

    def loss(self, past, action, done):
        context = self.encode(past)
        clean = ((action - self.action_mean) / self.action_std).flatten(1)
        noise, time = torch.randn_like(clean), torch.rand(len(clean))
        noisy = noise + time[:, None] * (clean - noise)
        flow = (self.velocity(context, noisy, time) - (clean - noise)).square().mean()
        return flow, nn.functional.binary_cross_entropy_with_logits(self.done(context), done)

    @torch.no_grad()
    def plan(self, past, generator):
        """Predict the next targets relative to the tip, and the done probability per tick."""
        context = self.encode(torch.as_tensor(past, dtype=torch.float32)[None])
        x = torch.randn(1, self.action_size * CHUNK, generator=generator)
        for i in range(FLOW_STEPS):
            x = x + self.velocity(context, x, torch.full((1,), i / FLOW_STEPS)) / FLOW_STEPS
        action = x.reshape(CHUNK, self.action_size) * self.action_std + self.action_mean
        return action.numpy().astype(float), self.done(context).sigmoid()[0].numpy()


class Corrector(nn.Module):
    """Small corrections on top of a fixed policy. The critic is only used in training."""

    def __init__(self, seen_size, hidden_size, action_size=4, width=256):
        super().__init__()

        def network(inputs, outputs):
            return nn.Sequential(
                nn.LayerNorm(inputs, elementwise_affine=False),
                nn.Linear(inputs, width),
                nn.Tanh(),
                nn.Linear(width, width),
                nn.Tanh(),
                nn.Linear(width, outputs),
            )

        self.actor, self.critic = network(seen_size, action_size), network(seen_size + hidden_size, 1)
        nn.init.zeros_(self.actor[-1].weight)  # start with zero correction
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((action_size,), -2.6))  # 0.07 of the limit, more breaks the policy

    def score(self, seen, action):
        """Log probability of a correction."""
        return torch.distributions.Normal(self.actor(seen), self.log_std.exp()).log_prob(action).sum(-1)


def train(observed_sets, reference_sets, done_ticks, *, steps, seed, batch=512, log=print):
    torch.manual_seed(seed)
    past, action, done = (
        torch.as_tensor(np.concatenate(x), dtype=torch.float32)
        for x in zip(
            *(windows(o, r, k) for o, r, k in zip(observed_sets, reference_sets, done_ticks, strict=True)), strict=True
        )
    )
    policy = FlowPolicy(observed_sets[0].shape[1], reference_sets[0].shape[1])
    every = torch.as_tensor(np.concatenate(observed_sets), dtype=torch.float32)
    policy.input_mean[:], policy.input_std[:] = every.mean(0), every.std(0).clamp_min(1e-6)
    policy.action_mean[:], policy.action_std[:] = action.mean((0, 1)), action.std((0, 1)).clamp_min(1e-6)
    # moving average of the weights, with a warm-up
    average = torch.optim.swa_utils.AveragedModel(
        policy, avg_fn=lambda kept, new, n: kept + (new - kept) * max(0.001, 9.0 / (n + 10.0))
    )
    optimiser = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 1e-3, total_steps=steps, pct_start=0.05)
    for step in range(steps):
        pick = torch.randint(len(past), (batch,))
        flow, stop = policy.loss(past[pick], action[pick], done[pick])
        optimiser.zero_grad()
        (flow + 0.1 * stop).backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        average.update_parameters(policy)
        if step % 1000 == 0 or step == steps - 1:
            log(f'step {step} flow {flow.item():.4f} done {stop.item():.4f} samples {len(past)}')
    return average.module.eval()
