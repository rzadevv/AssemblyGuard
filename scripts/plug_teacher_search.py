"""Tune the script with the cross-entropy method."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
from plug_practice import PRACTICE, TIME_COST, hardness

from assemblyguard.attempts import MAX_TICKS, attempt
from assemblyguard.teacher import WIDE, Motion

FIRST = PRACTICE + 9_000_000  # not used by any practice run
CENTRE = np.log(list(asdict(WIDE).values()))


def motion(logs):
    """Convert the search values to script parameters (log scale keeps them positive)."""
    values = dict(zip(asdict(WIDE), np.exp(logs).tolist(), strict=True))
    return Motion(**{**values, 'patience': round(values['patience'])})


def score(job):
    logs, seed = job
    row, _ = attempt(seed, None, [hardness(seed)], 'both', motion=motion(logs))
    return (row['report'] == 'done' and row['holds']) - TIME_COST * row['ticks'] / MAX_TICKS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--rounds', type=int, default=10)
    parser.add_argument('--candidates', type=int, default=20)
    parser.add_argument('--parts', type=int, default=128, help='shared by every candidate of a round')
    parser.add_argument('--start', type=Path, help='tuned numbers to go on from, as JSON')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    rng = np.random.default_rng(args.seed)
    first = FIRST + args.seed * 10_000
    mean = np.log(list(asdict(Motion(**json.loads(args.start.read_text()))).values())) if args.start else CENTRE.copy()
    spread = np.full(len(CENTRE), 0.25)
    with ProcessPoolExecutor(args.workers) as pool, (args.output / 'log.jsonl').open('w') as log:
        for i in range(args.rounds):
            tried = np.vstack([mean, mean + spread * rng.normal(size=(args.candidates - 1, len(mean)))])
            seeds = range(first + i * args.parts, first + (i + 1) * args.parts)
            scores = np.reshape(
                list(pool.map(score, product(tried, seeds), chunksize=4)), (args.candidates, args.parts)
            ).mean(1)
            best = tried[np.argsort(-scores)[: args.candidates // 4]]
            log.write(
                json.dumps(
                    dict(round=i, centre=scores[0], best=scores.max(), all=scores.mean(), motion=asdict(motion(mean)))
                )
                + '\n'
            )
            log.flush()
            mean, spread = 0.3 * mean + 0.7 * best.mean(0), 0.3 * spread + 0.7 * best.std(0)
    (args.output / 'motion.json').write_text(json.dumps(asdict(motion(mean)), indent=1))


if __name__ == '__main__':
    main()
