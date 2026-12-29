"""Run attempts with the wrist camera for different kinds of sight and touch."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

from assemblyguard.see import VIEWS, attempt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--sight', nargs='+', choices=('none', 'hand', 'edges', 'pair', 'perfect'), default=['pair'])
    parser.add_argument('--touch', nargs='+', choices=('straight', 'script', 'policy'), default=['policy'])
    parser.add_argument('--look', choices=('plain', 'strange'), default='plain')
    parser.add_argument('--looks', type=int, default=len(VIEWS))
    parser.add_argument('--start', type=int, default=112_000_000)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--eyes-pair', type=Path, default='models/connector/eyes.pt')
    parser.add_argument('--eyes-hand', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'{args.output} already exists')
    if 'hand' in args.sight and not args.eyes_hand:
        parser.error('hand needs --eyes-hand')
    models = dict(
        pair=args.eyes_pair,
        hand=args.eyes_hand,
        base='models/connector/base.pt',
        practice='models/connector/practice.pt',
        script='models/connector/script.json',
    )
    args.output.mkdir(parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for sight, touch in product(args.sight, args.touch):
            job = partial(attempt, sight=sight, touch=touch, models=models, look=args.look, looks=args.looks)
            rows = list(pool.map(job, range(args.start, args.start + args.count), chunksize=2))
            (args.output / f'{sight}-{touch}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            done = [r['report'] == 'done' for r in rows]
            print(
                sight,
                touch,
                json.dumps(
                    dict(
                        completed=sum(d and r['holds'] for d, r in zip(done, rows, strict=True)),
                        false_done=sum(d and not r['holds'] for d, r in zip(done, rows, strict=True)),
                        guard=sum(r['report'] == 'guard' for r in rows),
                        error=sum(r['report'] == 'error' for r in rows),
                        attempts=len(rows),
                    )
                ),
                flush=True,
            )


if __name__ == '__main__':
    main()
