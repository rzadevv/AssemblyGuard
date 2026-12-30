import numpy as np
import pytest

from assemblyguard.plug_cell import OBSERVED
from assemblyguard.teacher import Teacher


def press(patient, depth_m, surface_m, moment_nm=0.0, ticks=15):
    """Phase of the script after pressing with 30 N on a plug that does not move."""
    teacher = Teacher(0, wide=True, twist=True, patient=patient)
    teacher.phase = 'press'
    if patient:
        teacher.surface = surface_m
    observed = np.zeros(len(OBSERVED))
    observed[[OBSERVED.index(k) for k in ('z', 'fz', 'mz')]] = depth_m, -30.0, moment_nm
    reference = np.array([0.0, 0.0, depth_m, 0.0])
    for _ in range(ticks):
        reference, done = teacher.act(observed, reference)
        if done or teacher.phase != 'press':
            break
    return 'done' if done else teacher.phase


def test_the_patient_script_waits_only_while_the_plug_turns():
    turning = dict(depth_m=0.0014, surface_m=0.0, moment_nm=0.12)
    assert press(False, **turning) == 'lift'
    assert press(True, **turning) == 'press'
    assert press(True, **turning, ticks=300) == 'lift'  # but not forever
    assert press(True, **(turning | dict(moment_nm=0.0))) == 'lift'


@pytest.mark.parametrize(
    ('depth_m', 'surface_m', 'plain', 'patient'),
    [
        (0.0088, -0.0022, 'lift', 'done'),  # socket higher than expected, plug is in
        (0.0100, 0.0020, 'done', 'lift'),  # socket lower than expected, 4 mm missing
    ],
)
def test_the_patient_script_measures_depth_from_the_first_contact(depth_m, surface_m, plain, patient):
    assert press(False, depth_m, surface_m) == plain
    assert press(True, depth_m, surface_m) == patient


def test_the_first_contact_is_the_highest_one_felt():
    teacher = Teacher(0, wide=True, twist=True, patient=True)
    teacher.phase = 'descend'
    observed = np.zeros(len(OBSERVED))
    for height, force in ((-0.003, 0.0), (0.0012, -8.0), (0.0004, -8.0), (0.0010, -8.0)):
        observed[2], observed[11] = height, force
        teacher.act(observed, np.zeros(4))
    assert teacher.surface == pytest.approx(0.0004)
