"""Improve a trained policy with PPO. It learns small corrections, the policy itself stays fixed.

The critic also sees the hidden errors, but only in training.
An attempt is a success if the plug holds in the pull test.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from assemblyguard.attempts import MAX_TICKS, attempt, run
from assemblyguard.flow_policy import Corrector
from assemblyguard.learned import CORRECT_EVERY, CORRECTION, Corrected, Learned
from assemblyguard.plug_cell import DEPTH, draw

PRACTICE, DEVELOPMENT = 60_000_000, 70_000_000  # first seeds, not used in demonstrations or tests
HARDNESS = 1.5, 3.0  # range of the error scale
TRACE = 0.95
TIME_COST = 0.2  # cost of using the full 15 s (a success gives 1)
HINT = 0.1  # small reward for lining up, per 1.5 mm or 2 degrees
TRACED = 10  # trace samples per tick
WARM_UP = 5  # iterations where only the critic learns


def hidden(seed, scale):
    """Hidden values for the critic, scaled to about 1."""
    part, setup = draw(np.random.default_rng([seed, 0]))
    error = scale * np.asarray(setup.estimate_error) / (0.0016, 0.0016, 0.0008, 0.0175, 0.0175, 0.0244)
    grasp = np.asarray(setup.grasp_error) / (0.0004, 0.0004, 0.014)
    middle, half = np.array(
        [[0.000225, 0.25, 2600.0, 0.0022, 0.00065, 0.052, 700.0], [0.000075, 0.1, 500.0, 0.0002, 0.00025, 0.052, 150.0]]
    )
    return np.r_[error, grasp, (np.array(list(vars(part).values())) - middle) / half]


def hardness(seed):
    return float(np.random.default_rng([seed, 6]).uniform(*HARDNESS))


def practise(seed, weights, correction, push_limit=None):
    """Run one attempt and save the data for PPO. Returns None if the simulation failed."""
    scale = hardness(seed)
    controller = Corrected(weights, correction, seed, explore=True)
    row, trace = run(controller, seed, [scale], 'none', push_limit=push_limit)
    if row['report'] == 'error':
        return None
    seen, taken = np.array(controller.seen, np.float32), np.array(controller.taken, np.float32)
    count = len(seen)
    before = trace[np.maximum(np.arange(count) * CORRECT_EVERY * TRACED - 1, 0)]  # state before each correction
    depth = before[:, -1] / DEPTH
    known = np.c_[np.tile(hidden(seed, scale), (count, 1)), depth].astype(np.float32)
    reward = np.full(count, -TIME_COST * CORRECT_EVERY / MAX_TICKS, np.float32)
    success = row['report'] == 'done' and row['holds']
    reward[-1] += success
    # reward for getting closer; the sum is always the same, so it cannot be exploited
    error = scale * np.asarray(draw(np.random.default_rng([seed, 0]))[1].estimate_error)
    miss = before[:, [1, 2, 6]] + error[[0, 1, 5]]
    potential = -HINT * (np.hypot(miss[:, 0], miss[:, 1]) / CORRECTION[0] + abs(miss[:, 2]) / CORRECTION[3])
    reward += np.diff(np.append(potential, 0.0)).astype(np.float32)
    return dict(seen=seen, known=known, taken=taken, reward=reward, success=success, report=row['report'], scale=scale)


def advantages(reward, value):
    """Generalised advantage estimation (GAE) for one attempt."""
    after = np.append(value[1:], 0.0)
    surprise = reward + after - value
    out, carried = np.empty_like(surprise), 0.0
    for i in reversed(range(len(surprise))):
        out[i] = carried = surprise[i] + TRACE * carried
    return out


def learn(net, optimiser, attempts, only_critic, epochs=8, batch=2048):
    seen, known, taken = (torch.as_tensor(np.concatenate([a[k] for a in attempts])) for k in ('seen', 'known', 'taken'))
    with torch.no_grad():
        value = net.critic(torch.cat((seen, known), 1))[:, 0].numpy()
        old = net.score(seen, taken)
    ends = np.cumsum([len(a['reward']) for a in attempts])
    gain = np.concatenate(
        [advantages(a['reward'], value[e - len(a['reward']) : e]) for a, e in zip(attempts, ends, strict=True)]
    )
    goal = torch.as_tensor(value + gain, dtype=torch.float32)
    gain = torch.as_tensor((gain - gain.mean()) / (gain.std() + 1e-8), dtype=torch.float32)
    explained = 1.0 - float((goal - torch.as_tensor(value)).var() / goal.var())
    moved = 0.0
    for _ in range(epochs):
        for pick in torch.randperm(len(seen)).split(batch):
            loss = (net.critic(torch.cat((seen[pick], known[pick]), 1))[:, 0] - goal[pick]).square().mean()
            if not only_critic and moved < 0.03:
                change = net.score(seen[pick], taken[pick]) - old[pick]
                ratio = change.exp()
                moved = float((ratio - 1.0 - change).detach().mean())
                loss = loss - torch.minimum(ratio * gain[pick], ratio.clamp(0.8, 1.2) * gain[pick]).mean()
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
    return dict(moved=moved, explained=explained, std=net.log_std.exp().tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--iterations', type=int, default=200)
    parser.add_argument('--attempts', type=int, default=256, help='practice attempts per iteration')
    parser.add_argument('--check-every', type=int, default=20)
    parser.add_argument('--checks', type=int, default=500, help='development attempts per check, at doubled error')
    parser.add_argument(
        '--push-limit', type=float, help='newtons the policy may push beyond the resistance once inside'
    )
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    torch.manual_seed(args.seed)
    start = PRACTICE + args.seed * 1_000_000
    latest = args.output / 'latest.pt'
    policy = Learned(args.weights, 0).policy
    net = Corrector(policy.encoder[0].out_features + len(policy.input_mean) + 9, len(hidden(0, 1.0)) + 1)
    optimiser = torch.optim.Adam(net.parameters(), lr=3e-4)
    robot = dict(weights=args.weights, correction=latest, push_limit=args.push_limit)
    with ProcessPoolExecutor(args.workers) as pool, (args.output / 'log.jsonl').open('w') as log:
        for i in range(args.iterations + 1):
            torch.save(net.state_dict(), latest)
            entry = dict(iteration=i, attempts=i * args.attempts)
            if i % args.check_every == 0 or i == args.iterations:
                torch.save(net.state_dict(), args.output / f'step-{i:04d}.pt')
                job = partial(attempt, error_scale=[2.0], fix='none', **robot)
                rows = [r for r, _ in pool.map(job, range(DEVELOPMENT, DEVELOPMENT + args.checks), chunksize=2)]
                entry['development'] = 100 * float(np.mean([r['report'] == 'done' and r['holds'] for r in rows]))
            if i < args.iterations:
                began = time.time()
                seeds = range(start + i * args.attempts, start + (i + 1) * args.attempts)
                attempts = [a for a in pool.map(partial(practise, **robot), seeds, chunksize=2) if a]
                entry.update(
                    practice=100 * sum(a['success'] for a in attempts) / args.attempts,
                    guard=100 * sum(a['report'] == 'guard' for a in attempts) / args.attempts,
                    errors=args.attempts - len(attempts),
                    length=float(np.mean([len(a['reward']) for a in attempts])),
                    collect_s=time.time() - began,
                )
                began = time.time()
                entry.update(learn(net, optimiser, attempts, only_critic=i < WARM_UP), learn_s=time.time() - began)
            log.write(json.dumps(entry) + '\n')
            log.flush()


if __name__ == '__main__':
    main()
