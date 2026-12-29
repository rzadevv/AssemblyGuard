"""A failed simulation counts as not completed and the other parts continue."""

import json

import pytest
from plug_compare import describe
from plug_policy import demonstrate
from plug_see_chart import shares

from assemblyguard import attempts, plug_cell, see
from assemblyguard.attempts import MAX_TICKS
from assemblyguard.plug_cell import SimulationError


@pytest.fixture
def broken(monkeypatch):
    def fail(*_):
        raise SimulationError

    monkeypatch.setattr(plug_cell.Cell, 'release_and_prove', fail)


def test_attempts_without_a_camera(broken):
    row, trace = attempts.attempt(5, None, [1.0], 'none')
    assert (row['report'], row['holds'], row['ticks']) == ('error', False, MAX_TICKS) and trace.shape == (0, 22)
    assert demonstrate(5, [1.0], 'none') is None


def test_attempts_with_a_camera(broken):
    row = see.attempt(5, 'none', 'straight', {})
    assert (row['report'], row['holds']) == ('error', False) and len(row['error_left']) == 4


def test_an_unreachable_start(monkeypatch):
    monkeypatch.setattr(plug_cell, 'solve_pose', lambda *_: None)
    assert attempts.attempt(5, None, [1.0], 'none')[0]['report'] == 'error'
    assert see.attempt(5, 'none', 'straight', {})['report'] == 'error'


def test_reports_read_rows_with_an_error(tmp_path):
    good = dict(report='done', holds=True, ticks=100, peak_wrist_n=30.0)
    assert describe([good, dict(report='error', holds=False, ticks=MAX_TICKS)])['error'] == 50.0
    rows = [
        dict(good, sight='pair', error_left=[0.0001, 0.0, 0.0, 0.0]),
        dict(good, sight='perfect', error_left=[0.0001, 0.0, 0.0, 0.0]),
        dict(good, sight='none', error_left=[0.0001, 0.0, 0.0, 0.0]),
        dict(sight='pair', report='error', holds=False),
    ]
    (tmp_path / 'all-policy.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    assert shares([tmp_path])['policy'][0].sum() == 1
