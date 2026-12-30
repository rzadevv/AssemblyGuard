"""Recompute the result tables from docs/data. Needs only NumPy."""

import csv
import gzip
from pathlib import Path
from statistics import NormalDist

import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'docs' / 'data'


def load(name, keys):
    """Load the results of each group, sorted by part."""
    groups = {}
    with gzip.open(DATA / name, 'rt') as lines:
        for row in csv.DictReader(lines):
            groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    out = {}
    for key, rows in groups.items():
        rows.sort(key=lambda row: int(row['part']))
        done, holds, guard, timeout = (
            np.array([row[k] == v for row in rows])
            for k, v in (('report', 'done'), ('holds', '1'), ('report', 'guard'), ('report', 'timeout'))
        )
        out[key] = dict(
            part=[row['part'] for row in rows],
            completed=done & holds,
            false=done & ~holds,
            guard=guard,
            timeout=timeout,
            inside=guard & holds,
            rows=rows,
        )
    return out


def mean(runs, what='completed'):
    assert all(run['part'] == runs[0]['part'] for run in runs), 'runs cover different parts'
    return 100.0 * np.mean([run[what] for run in runs], 0)


def gap(a, b, level):
    """Mean difference on the same parts, with its interval, in points."""
    difference = mean(a) - mean(b)
    half = NormalDist().inv_cdf(0.5 + level / 2.0) * difference.std(ddof=1) / len(difference) ** 0.5
    return f'{difference.mean():+6.2f} ({difference.mean() - half:.2f} to {difference.mean() + half:.2f})'


def shares(runs):
    return '  '.join(f'{k} {mean(runs, k).mean():6.2f}' for k in ('completed', 'false', 'timeout', 'guard', 'inside'))


def practice(name, level, groups):
    print(f'\n{name}, intervals {100 * level:g}%')
    data = load(name, ('condition', 'contestant'))
    for condition in sorted({key[0] for key in data}):
        runs = {}
        for (where, who), run in data.items():
            if where == condition:
                runs.setdefault(who.rsplit('-', 1)[0] if who[-1].isdigit() else who, []).append(run)
        print(condition, len(runs[groups[0]][0]['part']), 'parts')
        for who, group in runs.items():
            print(f'  {who:14s}{shares(group)}  each {[round(float(mean([r]).mean()), 2) for r in group]}')
        for one in groups:
            for other in runs:
                if one in runs and other != one:
                    print(f'  {one} - {other:14s}{gap(runs[one], runs[other], level)}')


def see():
    print('\nsee-final.csv.gz, intervals 97.5%')
    runs = {}
    for (name, sight, touch), run in load('see-final.csv.gz', ('run', 'sight', 'touch')).items():
        looks = ('plain', 'strange') if name == 'blind' else (name.split('-')[0],)  # without camera there are no looks
        for look in looks:
            runs.setdefault((look, sight, touch), []).append(run)
    for key, group in sorted(runs.items()):
        print(f'  {" ".join(key):26s}{shares(group)}  each {[round(float(mean([r]).mean()), 2) for r in group]}')
    for look in ('plain', 'strange'):
        for a, b in (
            (('pair', 'straight'), ('edges', 'straight')),
            (('pair', 'straight'), ('hand', 'straight')),
            (('pair', 'policy'), ('pair', 'straight')),
            (('pair', 'script'), ('pair', 'straight')),
            (('pair', 'policy'), ('edges', 'policy')),
            (('pair', 'policy'), ('hand', 'policy')),
        ):
            print(f'  {look}: {" ".join(a)} - {" ".join(b)}: {gap(runs[look, *a], runs[look, *b], 0.975)}')

    print('  completed by sideways error left after looking, mm: parts, policy, script, straight')
    with gzip.open(DATA / 'see-final.csv.gz', 'rt') as lines:
        rows = [row for row in csv.DictReader(lines) if row['sight'] in ('hand', 'pair', 'edges')]
    touch = np.array([row['touch'] for row in rows])
    left = np.hypot(*np.array([[float(row['left_x_mm']), float(row['left_y_mm'])] for row in rows]).T)
    good = np.array([row['report'] == 'done' and row['holds'] == '1' for row in rows])
    for low, high in zip((0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 6), (0.5, 1, 1.5, 2, 2.5, 3, 4, 6, np.inf), strict=True):
        inside = (left >= low) & (left < high)
        parts = [good[inside & (touch == kind)] for kind in ('policy', 'script', 'straight')]
        print(f'  {low:4g} to {high:4g}', [len(p) for p in parts], [round(float(100.0 * p.mean()), 2) for p in parts])


def development():
    print('\ndevelopment.csv.gz')
    for (run,), outcome in load('development.csv.gz', ('run',)).items():
        print(f'  {run:48s}{len(outcome["part"]):6d}  {shares([outcome])}')


if __name__ == '__main__':
    see()
    practice('practice-round-two.csv.gz', 0.975, ('practised',))
    practice('better-script.csv.gz', 0.975, ('new', 'patient'))
    practice('practice-round-one.csv.gz', 0.95, ('practised',))
    development()
