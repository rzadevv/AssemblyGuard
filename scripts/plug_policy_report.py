"""Count false "done" reports and check how many a simple rule would find."""

import argparse
import json
from math import sqrt
from pathlib import Path

import numpy as np

from assemblyguard.plug_cell import OBSERVED


def interval(hits, total, z=1.96):
    """95% Wilson interval in percent."""
    if not total:
        return [0.0, 100.0]
    p, d = hits / total, 1 + z * z / total
    centre, half = (p + z * z / (2 * total)) / d, z * sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    return [round(100 * (centre - half), 1), round(100 * (centre + half), 1)]


def load(directory):
    rows = [json.loads(line) for line in (directory / 'outcomes.jsonl').open()]
    done = [r for r in rows if r['report'] == 'done']
    z, fz = OBSERVED.index('z'), OBSERVED.index('fz')
    signals = np.array([(r['final'][z], -r['final'][fz]) for r in done]).reshape(-1, 2)
    return rows, done, signals, np.array([r['holds'] for r in done], bool)


def report(directory, cut):
    rows, done, signals, holds = load(directory)
    silent = int((~holds).sum())
    depth = 1e3 * np.array([r['depth_at_done_m'] for r in done])[~holds]
    passes = (signals >= cut).all(1)
    share = {
        'done and holds': int(holds.sum()),
        'silent failure': silent,
        'timeout': sum(r['report'] == 'timeout' for r in rows),
        'wrist guard': sum(r['report'] == 'guard' for r in rows),
        'simulator error': sum(r['report'] == 'error' for r in rows),
    }
    return dict(
        attempts=len(rows),
        outcomes={k: [n, round(100 * n / len(rows), 1), interval(n, len(rows))] for k, n in share.items()},
        wrong_among_done=[round(100 * silent / max(len(done), 1), 1), interval(silent, len(done))],
        silent_by_true_depth_mm={
            name: int(((depth >= lo) & (depth < hi)).sum())
            for name, lo, hi in (('above 1', -99, 1), ('1 to 9', 1, 9), ('9 to 11', 9, 11), ('over 11', 11, 99))
        },
        simple_rule=dict(
            silent_still_accepted=int((passes & ~holds).sum()), good_rejected=int((~passes & holds).sum())
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('development', type=Path, help='rollout that sets the simple rule')
    parser.add_argument('rollouts', type=Path, nargs='+')
    args = parser.parse_args()
    _, _, signals, holds = load(args.development)
    cut = np.quantile(signals[holds], 0.01, axis=0)  # 1% per signal keeps about 98% of the good parts
    print(
        json.dumps(
            dict(rule_depth_m=cut[0], rule_push_n=cut[1], **{str(d): report(d, cut) for d in args.rollouts}), indent=1
        )
    )


if __name__ == '__main__':
    main()
