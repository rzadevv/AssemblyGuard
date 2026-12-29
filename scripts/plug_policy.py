"""Record demonstrations, train the policy or test it on many parts."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from assemblyguard.attempts import FIXES, MAX_TICKS, SHIFTS, attempt, make_cell
from assemblyguard.plug_cell import SimulationError
from assemblyguard.teacher import Motion, Teacher


def demonstrate(seed, error_scale, fix, motion=None):
    """One attempt of the script. Returns None if it failed."""
    try:
        return teach(make_cell(seed, error_scale, fix), Teacher(seed, **FIXES[fix], motion=motion), seed)
    except SimulationError:
        return None


def teach(cell, teacher, seed):
    rng = np.random.default_rng([seed, 3])
    scale = 0.0002 * (seed % 2)
    noise, observed, reference = np.zeros(3), [], []
    done_tick = None
    for tick in range(MAX_TICKS):
        seen = cell.observe()
        target, done = teacher.act(seen, cell.reference)
        observed.append(seen)
        reference.append(target)
        if done and done_tick is None:
            done_tick = tick
        if done_tick is not None and tick >= done_tick + 4:
            break
        noise = 0.8 * noise + 0.6 * rng.normal(0.0, scale, 3)
        if not cell.advance(target + [*noise, 0.0]):
            return None
    if done_tick is None or not cell.release_and_prove()['holds']:
        return None
    return seed, np.array(observed, np.float32), np.array(reference, np.float32), done_tick


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('demos', 'train', 'rollout'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--start', type=int, default=10_000_000)
    parser.add_argument('--count', type=int, default=1500)
    parser.add_argument('--demos', type=Path)
    parser.add_argument('--weights', type=Path, help='policy to roll out, or the teacher if omitted')
    parser.add_argument('--correction', type=Path, help='learned corrections to add to the policy')
    parser.add_argument('--motion', type=Path, help='tuned numbers for the teacher, as JSON')
    parser.add_argument('--push-limit', type=float, help='newtons a policy may push beyond the resistance once inside')
    parser.add_argument('--steps', type=int, default=10_000)
    parser.add_argument(
        '--error-scale', type=float, nargs='+', default=[1.0], help='one factor, or six: x y z rx ry rz'
    )
    parser.add_argument('--fix', choices=FIXES, default='none')
    parser.add_argument('--shift', choices=SHIFTS, help='physics that no policy was trained on')
    parser.add_argument('--workers', type=int, default=15)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'{args.output} already exists')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    seeds = range(args.start, args.start + args.count)
    motion = Motion(**json.loads(args.motion.read_text())) if args.motion else None
    if args.command == 'train':
        import torch

        from assemblyguard.flow_policy import train

        demos = dict(np.load(args.demos))  # load everything once, reading from the npz each time is slow
        ends = np.cumsum(demos['length'])[: args.count]
        parts = [slice(b - n, b) for b, n in zip(ends, demos['length'], strict=False)]
        assert len(parts) == args.count
        if demos['reference'].shape[1] == 4 and not demos['reference'][:, 3].any():
            demos['reference'] = demos['reference'][:, :3]  # the script never turned, so leave out the twist
        policy = train(
            [demos['observed'][p] for p in parts],
            [demos['reference'][p] for p in parts],
            demos['done_tick'][: args.count],
            steps=args.steps,
            seed=args.start,
        )
        torch.save(policy.state_dict(), args.output)
        return
    with ProcessPoolExecutor(args.workers) as pool:
        if args.command == 'demos':
            job = partial(demonstrate, error_scale=args.error_scale, fix=args.fix, motion=motion)
            kept = [r for r in pool.map(job, seeds, chunksize=4) if r]
            seed, observed, reference, done_tick = zip(*kept, strict=True)
            np.savez_compressed(
                args.output,
                seed=seed,
                length=[len(o) for o in observed],
                done_tick=done_tick,
                observed=np.concatenate(observed),
                reference=np.concatenate(reference),
            )
            print(f'kept {len(kept)} of {args.count}')
            return
        job = partial(
            attempt,
            weights=args.weights,
            error_scale=args.error_scale,
            fix=args.fix,
            correction=args.correction,
            motion=motion,
            shift=args.shift,
            push_limit=args.push_limit,
        )
        results = list(pool.map(job, seeds, chunksize=2))
    rows, traces = zip(*results, strict=True)
    args.output.mkdir(parents=True)
    (args.output / 'outcomes.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    np.savez_compressed(args.output / 'traces.npz', length=[len(t) for t in traces], samples=np.concatenate(traces))
    done = [r for r in rows if r['report'] == 'done']
    print(
        json.dumps(
            dict(
                attempts=len(rows),
                completed=sum(r['holds'] for r in done),
                silent=sum(not r['holds'] for r in done),
                timeout=sum(r['report'] == 'timeout' for r in rows),
                guard=sum(r['report'] == 'guard' for r in rows),
                error=sum(r['report'] == 'error' for r in rows),
                reported_failure_but_holds=sum(r['holds'] for r in rows if r['report'] != 'done'),
            )
        )
    )


if __name__ == '__main__':
    main()
