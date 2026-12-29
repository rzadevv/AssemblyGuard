import json
from argparse import Namespace
from dataclasses import asdict

import mujoco
import numpy as np
import plug_see_demo
import pytest
from plug_demo import Stage, policy

from assemblyguard.attempts import make_cell
from assemblyguard.teacher import Motion


def test_policy_options_match_what_an_attempt_expects(tmp_path):
    numbers = tmp_path / 'script.json'
    numbers.write_text(json.dumps(asdict(Motion(reach=0.007))))
    assert policy(['before']) == ('before', dict(weights=None, fix='none'))
    assert policy(['script', 'fix=both', f'motion={numbers}'])[1] == dict(
        weights=None, fix='both', motion=Motion(reach=0.007)
    )
    assert policy(['after', 'weights=a.pt', 'correction=b.pt', 'push_limit=8'])[1] == dict(
        weights='a.pt', fix='none', correction='b.pt', push_limit=8.0
    )


def test_a_film_shows_the_recorded_error_and_physics(monkeypatch):
    monkeypatch.setattr(mujoco, 'Renderer', lambda *_: None)
    row = dict(name='after', seed=3, report='done', holds=True, error_scale=[3.0], shift='tight')
    archive = {'after-3-frames': np.zeros((1, 1)), 'after-3-trace': np.zeros((1, 22)), 'rows': json.dumps([row])}
    stage, cell = Stage(archive, 'after', 3, 10, 10), make_cell(3, [3.0], 'none', 'tight')
    assert stage.origin == pytest.approx(cell.origin) and stage.model.geom_pos == pytest.approx(cell.model.geom_pos)


def test_a_camera_attempt_can_be_recorded_and_filmed(monkeypatch, tmp_path):
    row, kept = plug_see_demo.watch(5, 'none', 'straight', {}, 'plain')
    arrays = {f'straight-5-{key}': value for key, value in kept.items()}
    np.savez(tmp_path / 'a.npz', rows=json.dumps([dict(name='straight', **row)]), **arrays)
    films = []
    monkeypatch.setattr(mujoco, 'Renderer', lambda *_: None)
    monkeypatch.setattr(plug_see_demo, 'encode', lambda path, frames, filters: films.append(path))
    plug_see_demo.film(Namespace(recording=tmp_path / 'a.npz', output='film'))
    assert films == ['film']


def test_a_failed_simulation_cannot_be_filmed():
    row = dict(name='after', seed=3, report='error', holds=False)
    with pytest.raises(SystemExit, match='nothing to film'):
        Stage({'rows': json.dumps([row])}, 'after', 3, 10, 10)
