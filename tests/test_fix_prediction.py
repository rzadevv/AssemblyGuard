import json

import fix_prediction
import pytest

MEASURED = {'more-data': 50, 'targeted-data': 54, 'soft': 50, 'twist': 70, 'reach': 60, 'both': 90}


def save(folder, completed, first=0):
    folder.mkdir(parents=True)
    rows = [dict(seed=first + i, report='done', holds=i < completed) for i in range(100)]
    (folder / 'outcomes.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))


def scored(root, predicted):
    gains = {f: {m: [v] for m, v in (('replay', p), ('logs', p - 10), ('no change', 0))} for f, p in predicted.items()}
    (root / 'predictions.json').write_text(json.dumps({'fixes': gains}))
    save(root / 'measure/base', 50)
    for fix, completed in MEASURED.items():
        for seed in (1, 2):
            save(root / f'measure/{fix}-{seed}', completed + (1 if seed == 1 else -1))
    return fix_prediction.judge(root)


def test_judge_scores_gains_and_requires_the_right_winner(tmp_path):
    exact = {f: v - 50 for f, v in MEASURED.items()}
    (tmp_path / 'good').mkdir()
    good = scored(tmp_path / 'good', exact)
    assert good['passed'] and good['mean_absolute_error']['replay'] == pytest.approx(0.0)
    assert good['gain_over_targeted_data']['twist'] == pytest.approx(16.0) and not good['logs_as_accurate']

    (tmp_path / 'wrong').mkdir()
    assert not scored(tmp_path / 'wrong', exact | {'twist': 45})['passed']


def test_easy_data_fixes_cannot_hide_errors_on_the_causes(tmp_path):
    exact = {f: v - 50 for f, v in MEASURED.items()}
    off = {f: v + (0 if f in ('more-data', 'targeted-data') else 10) for f, v in exact.items()}
    result = scored(tmp_path, off)
    assert result['mean_absolute_error']['replay'] < 8.0 < result['mean_absolute_error_causes']['replay']
    assert not result['passed']


def test_judge_rejects_runs_on_other_parts(tmp_path):
    scored(tmp_path, dict.fromkeys(MEASURED, 0))
    (tmp_path / 'measure/twist-2/outcomes.jsonl').unlink()
    (tmp_path / 'measure/twist-2').rmdir()
    save(tmp_path / 'measure/twist-2', 70, first=1000)
    with pytest.raises(ValueError, match='twist'):
        fix_prediction.judge(tmp_path)
