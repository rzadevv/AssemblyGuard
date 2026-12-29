from dataclasses import replace

import mujoco
import numpy as np
import pytest

from assemblyguard.plug_cell import DEPTH, OBSERVED, Cell, Part, Setup, SimulationError, draw
from assemblyguard.teacher import Teacher

PART = Part(0.0002, 0.25, 2600.0, 0.0022, 0.00065, 0.05, 700.0)
SETUP = Setup((0.0, 0.0), 0.0, (0.0,) * 6, (0.0, 0.0, 0.0), (0.0, 0.0, -0.03))


def insert(part, setup=SETUP, *, stop_depth=None):
    cell, teacher = Cell(part, setup, 0), Teacher(0)
    for _ in range(300):
        target, done = teacher.act(cell.observe(), cell.reference)
        if done or stop_depth is not None and cell.true_depth() > stop_depth:
            return cell, done
        assert cell.advance(target)
    pytest.fail('teacher timed out')


def test_healthy_part_latches_and_survives_the_pull():
    cell, done = insert(PART)
    outcome = cell.release_and_prove()
    assert done and outcome['holds'] and outcome['clear']
    assert abs(outcome['pin_travel_m']) < 2e-4
    assert cell.peak_wrist_n < 35.0


def test_part_released_before_the_click_does_not_hold():
    cell, done = insert(PART, stop_depth=0.0095)
    outcome = cell.release_and_prove()
    assert not done and outcome['clear'] and not outcome['holds']


def test_worn_rear_face_reaches_full_depth_but_fails_the_pull():
    cell, done = insert(replace(PART, rear_slope_rad=np.deg2rad(65.0), terminal_npm=300.0))
    outcome = cell.release_and_prove()
    assert done and outcome['depth_at_done_m'] > DEPTH - 0.0005 and not outcome['holds']


def test_wrist_reads_an_external_push_and_errors_stay_hidden():
    cell = Cell(PART, SETUP, 0)
    plug = cell.model.body('plug').id
    cell.data.xfrc_applied[plug, 2] = 5.0  # push up, against the insertion
    cell.advance(cell.reference, 0.3)
    seen = dict(zip(OBSERVED, cell.observe(), strict=True))
    assert seen['fz'] == pytest.approx(-5.0, abs=0.5)
    assert abs(seen['fx']) < 0.6 and abs(seen['fy']) < 0.6

    shifted = Cell(PART, replace(SETUP, estimate_error=(0.001, 0.0, 0.0, 0.0, 0.0, 0.0)), 0)
    np.testing.assert_allclose(shifted.observe()[:3], Cell(PART, SETUP, 0).observe()[:3], atol=6e-4)
    assert shifted.true_depth() == pytest.approx(-0.03, abs=1e-3)


def test_twist_command_turns_the_plug_and_softer_tilt_gives_way():
    cell = Cell(PART, SETUP, 0)
    cell.advance(cell.reference + [0.0, 0.0, 0.0, 0.05], 0.5)
    cell.advance(cell.reference, 1.0)
    np.testing.assert_allclose(cell.observe()[3:6], [0.0, 0.0, 0.05], atol=0.003)  # joint friction leaves a small error

    tilts = []
    for stiffness in (40.0, 12.0):
        cell = Cell(PART, SETUP, 0, tilt_stiffness=stiffness)
        cell.data.xfrc_applied[cell.hand, 3] = 3.0  # joint friction hides loads below about 2 Nm
        cell.advance(cell.reference, 0.5)
        tilts.append(abs(cell.observe()[3]))
    assert tilts[1] > 1.5 * tilts[0]


def test_only_a_teacher_that_turns_inserts_a_part_twisted_by_two_degrees():
    part, setup = draw(np.random.default_rng([3, 0]))
    setup = replace(setup, estimate_error=(*setup.estimate_error[:5], np.deg2rad(2.0)))
    finished = []
    for twist in (False, True):
        cell, teacher = Cell(part, setup, 3), Teacher(3, twist=twist)
        for _ in range(300):
            target, done = teacher.act(cell.observe(), cell.reference)
            if done or not cell.advance(target):
                break
        finished.append(done and cell.release_and_prove()['holds'])
    assert finished == [False, True]


def test_drawn_parts_start_free_and_repeat_exactly():
    traces = []
    for _ in range(2):
        cell = Cell(*draw(np.random.default_rng([7, 0])), 7)
        names = {cell.model.geom(g).name for c in cell.data.contact for g in (c.geom1, c.geom2)}
        assert names <= {'pad_left', 'pad_right', 'shell'}
        assert np.linalg.norm(cell.observe()[9:12]) < 1.0
        cell.advance(cell.reference + [0.0, 0.0, 0.002, 0.0])
        traces.append(np.array(cell.trace))
    np.testing.assert_array_equal(*traces)
    assert mujoco.__version__ == '4.1.0'


def test_a_simulation_that_breaks_during_the_pull_is_not_a_plug_that_holds(monkeypatch):
    step = mujoco.mj_step

    def broken(model, data):
        data.qvel[0] = np.nan
        step(model, data)

    monkeypatch.setattr(mujoco, 'mj_step', broken)
    with pytest.raises(SimulationError):
        Cell(PART, SETUP, 0).release_and_prove()


def test_a_plug_stuck_below_the_socket_does_not_hold(monkeypatch):
    cell = Cell(PART, SETUP, 0)
    monkeypatch.setattr(cell, 'true_depth', lambda: 0.048)
    outcome = cell.release_and_prove()
    assert outcome['clear'] and not outcome['holds']
