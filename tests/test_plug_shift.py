import numpy as np
import pytest
from plug_policy import demonstrate

from assemblyguard import attempts
from assemblyguard.teacher import Motion


def geometry(shift):
    model = attempts.make_cell(3, [1.0], 'none', shift).model
    return model.geom('shell').friction[0], model.opt.timestep, model


def test_each_shift_changes_only_its_own_quantity():
    plain, tight = attempts.make_cell(3, [1.0], 'none'), attempts.make_cell(3, [1.0], 'none', 'tight')
    assert geometry('friction')[0] == pytest.approx(1.5 * geometry(None)[0]) and geometry('friction')[1] == 0.001
    assert geometry('half-step')[1] == 0.0005 and geometry('half-step')[0] == geometry(None)[0]
    moved = np.abs(tight.model.geom_pos - plain.model.geom_pos).max(1) + np.abs(
        tight.model.geom_size - plain.model.geom_size
    ).max(1)
    walls = {tight.model.geom(i).name for i in np.flatnonzero(moved > 1e-9)}
    assert walls and not walls & {'shell', 'cam', 'pin'} and geometry('tight')[0] == geometry(None)[0]


def test_drift_is_a_constant_offset_in_the_force_signal():
    plain, drifted = attempts.make_cell(3, [1.0], 'none'), attempts.make_cell(3, [1.0], 'none', 'drift')
    offset = plain.tare - drifted.tare
    for cell in (plain, drifted):
        cell.advance(cell.reference, 0.2)
    assert np.linalg.norm(offset[:3]) > 0.1
    assert drifted.observe()[9:15] - plain.observe()[9:15] == pytest.approx(offset, abs=1e-6)


def test_delay_shows_the_controller_the_previous_signals():
    class Watcher:
        def __init__(self):
            self.seen = []

        def act(self, observed, reference):
            self.seen.append(observed)
            return reference + [0.0, 0.0, 0.001, 0.0], len(self.seen) == 6

    plain, late = Watcher(), Watcher()
    attempts.run(plain, 3, [1.0], 'none')
    attempts.run(late, 3, [1.0], 'none', 'delay')
    assert np.array_equal(late.seen[0], plain.seen[0]) and np.array_equal(late.seen[1:], plain.seen[:-1])


def test_push_limit_follows_the_resistance_and_only_acts_inside():
    seen, target = np.zeros(20), np.array([0.001, 0.002, 0.030, 0.05])
    seen[2] = 0.002
    assert np.array_equal(attempts.gentle(target, seen, 8.0), target)
    seen[2], seen[11] = 0.008, -10.0  # resistance of 10 N
    assert attempts.gentle(target, seen, 8.0) == pytest.approx([0.001, 0.002, 0.008 + 18.0 / 1500.0, 0.05])
    seen[11] = -40.0
    assert attempts.gentle(target, seen, 8.0)[2] == pytest.approx(0.008 + 30.0 / 1500.0)
    assert np.array_equal(attempts.gentle(target - [0.0, 0.0, 0.025, 0.0], seen, 8.0), target - [0.0, 0.0, 0.025, 0.0])


def test_push_limit_reaches_the_rollout():
    soft, hard = (attempts.attempt(3, None, [1.0], 'none', push_limit=n)[0] for n in (0.0, None))
    assert soft['report'] == 'timeout' and hard['report'] == 'done'


def test_demos_use_the_given_motion():
    assert demonstrate(3, [1.0], 'none')
    assert not demonstrate(3, [1.0], 'none', Motion(press_n=4.0))
