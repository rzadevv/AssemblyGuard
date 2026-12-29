"""Check if the learned corrections really help, or if any small motion would do.

`wiggle` uses random corrections. `borrowed` uses corrections from another part.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from assemblyguard.attempts import SHIFTS, run
from assemblyguard.learned import CORRECT_EVERY, CORRECTION, Corrected, Learned


class Wiggle:
    def __init__(self, weights, seed, size):
        self.policy, self.rng, self.size = Learned(weights, seed), np.random.default_rng([seed, 5]), size

    def act(self, observed, reference):
        target, done = self.policy.act(observed, reference)
        if (len(self.policy.past) - 1) % CORRECT_EVERY == 0:
            self.correction = np.clip(self.size * self.rng.normal(size=4), -1.0, 1.0)
        return target + self.correction * CORRECTION, done


class Borrowed:
    def __init__(self, weights, seed, other, correction, error_scale, shift, push_limit):
        lender = Corrected(weights, correction, other)
        run(lender, other, error_scale, 'none', shift, push_limit)
        self.policy, self.tape = Learned(weights, seed), np.clip(lender.taken or [np.zeros(4)], -1.0, 1.0)

    def act(self, observed, reference):
        target, done = self.policy.act(observed, reference)
        step = (len(self.policy.past) - 1) // CORRECT_EVERY
        return target + self.tape[step % len(self.tape)] * CORRECTION, done


def attempt(seed, args):
    if args.kind == 'wiggle':
        controller = Wiggle(args.weights, seed, args.size)
    else:
        other = args.start + (seed - args.start + args.count // 2 - 3) % args.count
        controller = Borrowed(args.weights, seed, other, args.correction, args.error_scale, args.shift, args.push_limit)
    row, _ = run(controller, seed, args.error_scale, 'none', args.shift, args.push_limit)
    return dict(
        row, control=args.kind, size=args.size, weights=str(args.weights), shift=args.shift, push_limit=args.push_limit
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('wiggle', 'borrowed'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--size', type=float, help='of the wiggle, as a share of the largest correction')
    parser.add_argument('--correction', type=Path, help='learned corrections to borrow')
    parser.add_argument('--error-scale', type=float, nargs='+', default=[2.0])
    parser.add_argument('--shift', choices=SHIFTS)
    parser.add_argument('--push-limit', type=float, help='as in plug_policy.py')
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--workers', type=int, default=15)
    args = parser.parse_args()
    if (args.kind == 'wiggle') != (args.size is not None) or (args.kind == 'borrowed') != (args.correction is not None):
        parser.error('a wiggle needs --size and borrowed corrections need --correction')
    if args.kind == 'borrowed' and (args.count // 2 - 3) % args.count == 0:
        parser.error('with this --count every part would borrow its own corrections')
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(partial(attempt, args=args), range(args.start, args.start + args.count), chunksize=4))
    args.output.mkdir(parents=True)
    (args.output / 'outcomes.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    print(json.dumps(dict(attempts=len(rows), completed=sum(r['report'] == 'done' and r['holds'] for r in rows))))


if __name__ == '__main__':
    main()
