"""Trained policies with the same interface as the script. Needs PyTorch."""

import numpy as np
import torch

from assemblyguard.attempts import MAX_TICKS
from assemblyguard.flow_policy import ANCHOR, HISTORY, REPLAN, Corrector, FlowPolicy

CORRECT_EVERY = 2  # ticks
CORRECTION = np.array([0.0015, 0.0015, 0.0015, np.deg2rad(2.0)])  # maximum correction in x, y, z and twist


class Learned:
    """Trained policy that can be used like the script."""

    def __init__(self, weights, seed):
        torch.set_num_threads(1)
        state = torch.load(weights, weights_only=True)
        self.policy = FlowPolicy(len(state['input_mean']), len(state['action_mean']))
        self.policy.load_state_dict(state)
        self.policy.eval()
        self.generator = torch.Generator().manual_seed(seed)
        self.past = []

    def recent(self):
        recent = self.past[-HISTORY:]
        return np.concatenate([self.past[0]] * (HISTORY - len(recent)) + recent)

    def features(self, observed, target, correction, elapsed):
        """Input of the correction network: encoded history, current signals, plan and time."""
        policy = self.policy
        now = torch.as_tensor(observed[: len(policy.input_mean)], dtype=torch.float32)
        plan = (target - observed[[0, 1, 2, 5]]) / CORRECTION
        context = policy.encode(torch.as_tensor(self.recent(), dtype=torch.float32)[None])[0]
        return torch.cat(
            (
                context,
                (now - policy.input_mean) / policy.input_std,
                torch.as_tensor([*plan, *correction, elapsed], dtype=torch.float32),
            )
        )

    def act(self, observed, _reference):
        tick = len(self.past)
        self.past.append(observed[: len(self.policy.input_mean)])
        if tick % REPLAN == 0:
            self.chunk, self.stop = self.policy.plan(self.recent(), self.generator)
            self.anchor = observed[ANCHOR[: self.policy.action_size]]
        target = np.zeros(4)  # some policies have no twist output
        target[: self.policy.action_size] = self.anchor + self.chunk[tick % REPLAN]
        return target, self.stop[tick % REPLAN] > 0.5


class Corrected:
    """Trained policy plus the learned corrections."""

    def __init__(self, weights, correction, seed, explore=False):
        self.policy = Learned(weights, seed)
        state = torch.load(correction, weights_only=True)
        sizes = [state[f'{part}.1.weight'].shape[1] for part in ('actor', 'critic')]
        self.corrector = Corrector(sizes[0], sizes[1] - sizes[0])
        self.corrector.load_state_dict(state)
        self.noise = np.random.default_rng([seed, 5]) if explore else None
        self.correction = np.zeros(4)
        self.seen, self.taken = [], []

    def act(self, observed, reference):
        target, done = self.policy.act(observed, reference)
        tick = len(self.policy.past) - 1
        if tick % CORRECT_EVERY == 0:
            with torch.no_grad():
                seen = self.policy.features(observed, target, self.correction, tick / MAX_TICKS)
                self.correction = self.corrector.actor(seen).numpy().astype(float)
                if self.noise is not None:
                    self.correction += self.noise.normal(size=4) * self.corrector.log_std.exp().numpy()
            self.seen.append(seen.numpy())
            self.taken.append(self.correction.copy())
        return target + np.clip(self.correction, -1.0, 1.0) * CORRECTION, done
