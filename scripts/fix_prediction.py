"""Predict how much each fix would help, then compare with the trained policies.

Gains are in percentage points of completed parts.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from assemblyguard.plug_cell import draw

# for each fix: name of the replay and the errors (x y z rx ry rz) it sets to zero
FIXES = {
    'more-data': ('teacher', ()),
    'targeted-data': ('teacher', ()),
    'soft': ('no-tilt', (3, 4)),
    'twist': ('no-twist', (5,)),
    'reach': ('no-sideways', (0, 1)),
    'both': ('no-sideways-twist', (0, 1, 5)),
}
CAUSES = [f for f, (_, axes) in FIXES.items() if axes]
SCALE = 2.0


def completed(folder):
    rows = [json.loads(line) for line in (folder / 'outcomes.jsonl').open()]
    return np.array([r['seed'] for r in rows]), np.array([r['report'] == 'done' and r['holds'] for r in rows])


def hidden(seeds):
    """Hidden values of one attempt, in millimetres and degrees."""
    errors, rest = [], []
    for seed in seeds:
        part, setup = draw(np.random.default_rng([seed, 0]))
        errors.append(SCALE * np.array(setup.estimate_error) * ([1e3] * 3 + [np.degrees(1.0)] * 3))
        rest.append([*vars(part).values(), *setup.grasp_error, *setup.start])
    return np.array(errors), np.array(rest)


def features(errors, rest):
    sideways, twist = np.hypot(errors[:, 0], errors[:, 1]), np.abs(errors[:, 5])
    return np.c_[errors, sideways, twist, np.hypot(errors[:, 3], errors[:, 4]), sideways * twist, errors**2, rest]


def from_logs(folder, rng):
    """Predict the gain from 2,000 normal attempts. Uses the better of two models."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    seeds, ok = completed(folder)
    errors, rest = hidden(seeds)
    models = {
        'logistic': make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
        'trees': HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, max_leaf_nodes=8, random_state=0),
    }
    loss = {
        n: -cross_val_score(m, features(errors, rest), ok, cv=5, scoring='neg_log_loss').mean()
        for n, m in models.items()
    }
    model = models[min(loss, key=loss.get)]

    def gains(rows):
        model.fit(features(errors[rows], rest[rows]), ok[rows])
        base = model.predict_proba(features(errors, rest))[:, 1].mean()
        out = {}
        for fix, (_, axes) in FIXES.items():
            changed = errors.copy()
            changed[:, axes] = 0.0
            out[fix] = 100 * (model.predict_proba(features(changed, rest))[:, 1].mean() - base)
        return out

    point = gains(np.arange(len(ok)))
    draws = [gains(rng.integers(0, len(ok), len(ok))) for _ in range(40)]
    return loss, {f: (point[f], *np.quantile([d[f] for d in draws], (0.025, 0.975))) for f in FIXES}


def predict(root):
    rng = np.random.default_rng(0)
    base_seeds, base = completed(root / 'replay/base')
    out = {'base_completion': 100 * base.mean(), 'fixes': {f: {} for f in FIXES}}
    out['log_model_loss'], logs = from_logs(root / 'replay/logs', rng)
    pick = rng.integers(0, len(base), (4000, len(base)))
    for fix, (replay, axes) in FIXES.items():
        seeds, ok = completed(root / 'replay' / replay)
        assert (seeds == base_seeds).all()
        gain, spread = 100 * (ok.mean() - base.mean()), 100 * (ok[pick].mean(1) - base[pick].mean(1))
        gain = (gain, *np.quantile(spread, (0.025, 0.975)))
        if not axes:  # more data removes no error, so only the better teacher counts
            gain = logs[fix] = (max(gain[0], 0.0),)
        out['fixes'][fix] = {'replay': gain, 'logs': logs[fix], 'no change': (0.0,)}
    out['mean_gap_replay_to_logs'] = float(np.mean([abs(out['fixes'][f]['replay'][0] - logs[f][0]) for f in CAUSES]))
    return out


def judge(root):
    """Compare the predictions with the trained policies."""
    predictions = json.loads((root / 'predictions.json').read_text())['fixes']
    base_seeds, ok = completed(root / 'measure/base')
    base, runs = 100 * ok.mean(), {}
    for fix in FIXES:
        pair = [completed(root / f'measure/{fix}-{s}') for s in (1, 2)]
        if not all(np.array_equal(seeds, base_seeds) for seeds, _ in pair):
            raise ValueError(f'{fix} was not measured on the same parts as the base policy')
        runs[fix] = [100 * held.mean() - base for _, held in pair]
    gain = {f: float(np.mean(v)) for f, v in runs.items()}

    def error(method, fixes):
        return float(np.mean([abs(predictions[f][method][0] - gain[f]) for f in fixes]))

    every = {m: error(m, FIXES) for m in ('replay', 'logs', 'no change')}
    causes = {m: error(m, CAUSES) for m in every}
    expected = max(FIXES, key=lambda f: predictions[f]['replay'][0])
    best = max(gain, key=gain.get)
    return dict(
        base_completion=base,
        gain_by_training_seed=runs,
        gain=gain,
        gain_over_targeted_data={f: gain[f] - gain['targeted-data'] for f in CAUSES},
        mean_absolute_error=every,
        mean_absolute_error_causes=causes,
        predicted_best=expected,
        measured_best=best,
        passed=max(every['replay'], causes['replay']) <= 8.0 and expected == best,
        logs_as_accurate=causes['logs'] <= causes['replay'] + 2.0,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('predict', 'judge'))
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    result = {'predict': predict, 'judge': judge}[args.command](args.root)
    name = {'predict': 'predictions', 'judge': 'result'}[args.command]
    with (args.root / f'{name}.json').open('x') as f:  # do not overwrite old results
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))
