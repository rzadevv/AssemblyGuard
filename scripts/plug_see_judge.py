"""Check the claims of the camera test with the results of `plug_see.py`."""

import argparse
import json
from pathlib import Path

import numpy as np

CLAIMS = {
    'seeing the plug helps': ('pair-straight', 'hand-straight'),
    'learning to see helps': ('pair-straight', 'edges-straight'),
    'touch is needed': ('pair-policy', 'pair-straight'),
}


def outcomes(folders, name):
    """Completed parts and false "done" reports, one row per network."""
    files = [path for folder in folders if (path := folder / f'{name}.jsonl').exists()]
    runs = [[json.loads(line) for line in path.read_text().splitlines()] for path in files]
    seeds = [[row['seed'] for row in run] for run in runs]
    assert runs and all(s == seeds[0] for s in seeds), f'{name}: missing or different parts'
    done, holds = (
        np.array([[test(row) for row in run] for run in runs])
        for test in (lambda r: r['report'] == 'done', lambda r: r['holds'])
    )
    return seeds[0], done & holds, done & ~holds


def compare(first, second, draws=10_000):
    """Difference in points on the same parts, 97.5% interval, and if the claim holds."""
    (seeds, good, false), (others, rival, rival_false) = first, second
    assert seeds == others, 'the two did not get the same parts'
    gap = good.mean(0) - rival.mean(0)
    rng = np.random.default_rng(0)
    means = np.array([gap[rng.integers(len(gap), size=len(gap))].mean() for _ in range(draws)])
    low, high = 100.0 * np.quantile(means, [0.0125, 0.9875])
    each = 100.0 * (good.mean(1) - rival.mean(1) if len(good) == len(rival) else good.mean(1) - rival.mean())
    more_false = 100.0 * (false.mean() - rival_false.mean())
    return dict(
        points=100.0 * gap.mean(),
        low=low,
        high=high,
        each=each.tolist(),
        more_false=more_false,
        stands=bool(low > 0.0 and (each > 0.0).all() and more_false <= 0.5),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    folders = parser.parse_args().folders
    for name in sorted({path.stem for folder in folders for path in folder.glob('*.jsonl')}):
        seeds, good, false = outcomes(folders, name)
        print(
            f'{name:16s} {100.0 * good.mean():6.2f}%  each {(100.0 * good.mean(1)).round(2).tolist()}  '
            f'false done {100.0 * false.mean():.2f}%  parts {len(seeds)}'
        )
    for name in {name for pair in CLAIMS.values() for name in pair if not name.startswith('edges')}:
        assert len(outcomes(folders, name)[1]) == 3, f'{name}: the rules need three networks'
    for claim, (first, second) in CLAIMS.items():
        print(claim, json.dumps(compare(outcomes(folders, first), outcomes(folders, second))))


if __name__ == '__main__':
    main()
