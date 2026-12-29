"""Compare rollouts on the same parts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

TICK_S = 0.05


def outcomes(folder):
    rows = sorted(map(json.loads, (folder / 'outcomes.jsonl').open()), key=lambda r: r['seed'])
    assert len({r['seed'] for r in rows}) == len(rows), f'{folder} repeats a part'
    return rows


def ending(row):
    """How the attempt ended."""
    if row['report'] == 'done':
        return 'completed' if row['holds'] else 'false done'
    return f'{row["report"]}, but in' if row['holds'] else row['report']


def interval(gain, resamples=10_000):
    """95% bootstrap interval of the mean gain, in points."""
    rng = np.random.default_rng(0)
    means = [100 * gain[rng.integers(len(gain), size=len(gain))].mean() for _ in range(resamples)]
    return np.percentile(means, (2.5, 97.5))


def compare(reference, others):
    def conditions(rows):
        return [(r['seed'], r['error_scale'], r.get('shift')) for r in rows]

    assert all(conditions(rows) == conditions(reference) for rows in others), 'different parts or physics'
    before = np.array([ending(r) == 'completed' for r in reference], float)
    after = np.array([[ending(r) == 'completed' for r in rows] for rows in others], float)
    moved = Counter()
    for rows in others:
        for old, new in zip(map(ending, reference), map(ending, rows), strict=True):
            if (old == 'completed') != (new == 'completed'):
                moved[f'{old} -> {new}'] += 100 / len(reference) / len(others)
    return dict(
        gain=100 * float((after.mean(0) - before).mean()),
        interval=interval(after.mean(0) - before).tolist(),
        gain_per_run=(100 * (after.mean(1) - before.mean())).tolist(),
        moved=dict(moved.most_common()),
    )


def describe(rows):
    done = [r for r in rows if ending(r) == 'completed']
    return dict(
        attempts=len(rows),
        **{k: 100 * n / len(rows) for k, n in Counter(map(ending, rows)).most_common()},
        median_seconds=float(np.median([r['ticks'] for r in done])) * TICK_S,
        median_peak_n=float(np.median([r['peak_wrist_n'] for r in rows if 'peak_wrist_n' in r])),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('others', type=Path, nargs='+')
    args = parser.parse_args()
    reference, others = outcomes(args.reference), [outcomes(p) for p in args.others]
    print(
        json.dumps(
            {
                **{
                    str(p): describe(rows)
                    for p, rows in zip([args.reference, *args.others], [reference, *others], strict=True)
                },
                'comparison': compare(reference, others),
            },
            indent=1,
        )
    )


if __name__ == '__main__':
    main()
