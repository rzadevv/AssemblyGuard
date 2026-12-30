"""Runs one insertion attempt with the script or with a policy."""

from dataclasses import asdict, replace

import numpy as np

from assemblyguard.plug_cell import OBSERVED, STIFFNESS, TURN_STIFFNESS, Cell, SimulationError, draw
from assemblyguard.teacher import Motion, Teacher

MAX_TICKS = 300
INSIDE_M = 0.003  # below this depth the script starts to press
# options of the script for each fix ("soft" changes the controller instead)
FIXES = {
    'none': {},
    'twist': dict(twist=True),
    'reach': dict(wide=True),
    'both': dict(twist=True, wide=True),
    'patient': dict(twist=True, wide=True, patient=True),
    'soft': {},
}
# conditions that were never used in training:
# 1.5x friction, 0.6x clearance, signals 50 ms late, force sensor with an offset, half the time step
SHIFTS = ('friction', 'tight', 'delay', 'drift', 'half-step')


def make_cell(seed, error_scale, fix, shift=None):
    """Build the cell. `error_scale` is one number, or one per axis (x y z rx ry rz)."""
    part, setup = draw(np.random.default_rng([seed, 0]))
    error = tuple(np.asarray(error_scale) * setup.estimate_error)
    if shift == 'friction':
        part = replace(part, friction=1.5 * part.friction)
    if shift == 'tight':
        part = replace(part, clearance_m=0.6 * part.clearance_m)
    cell = Cell(
        part,
        replace(setup, estimate_error=error),
        seed,
        dt=0.0005 if shift == 'half-step' else 0.001,
        tilt_stiffness=12.0 if fix == 'soft' else TURN_STIFFNESS,
    )
    if shift == 'drift':
        cell.tare += np.random.default_rng([seed, 7]).normal(0.0, (0.5,) * 3 + (0.02,) * 3)
    return cell


def gentle(target, seen, extra_n):
    """Limit the push to `extra_n` above the measured force once the tip is inside.

    The policy plans 0.2 s ahead, so without this limit it hits the bottom too hard when the latch snaps.
    """
    if seen[2] <= INSIDE_M:
        return target
    push = min(max(-seen[11], 0.0) + extra_n, Motion.press_limit_n)
    return np.r_[target[:2], min(target[2], seen[2] + push / STIFFNESS[2]), target[3]]


def insert(cell, controller, push_limit=None, delay=False):
    """Run the controller until it says done, the force is too high or the time is over."""
    report, now = 'timeout', cell.observe()
    for tick in range(MAX_TICKS):
        before, now = now, cell.observe()
        seen = before if delay else now
        target, done = controller.act(seen, cell.reference)
        if done:
            report = 'done'
            break
        if push_limit is not None:
            target = gentle(target, seen, push_limit)
        if not cell.advance(target):
            report = 'guard'
            break
    return report, tick, seen


def run(controller, seed, error_scale, fix, shift=None, push_limit=None):
    row = dict(seed=seed, error_scale=error_scale, fix=fix, report='error', ticks=MAX_TICKS, holds=False)
    try:
        cell = make_cell(seed, error_scale, fix, shift)
        report, tick, seen = insert(cell, controller, push_limit, shift == 'delay')
        trace, peak = np.array(cell.trace, np.float32), cell.peak_wrist_n
        verdict = cell.release_and_prove()
    except SimulationError:
        return row, np.empty((0, len(OBSERVED) + 2), np.float32)
    return dict(row, report=report, ticks=tick, peak_wrist_n=peak, final=seen.tolist(), **verdict), trace


def attempt(seed, weights, error_scale, fix, correction=None, motion=None, shift=None, push_limit=None):
    """Run one attempt and return the result. Without weights the script is used."""
    if weights or correction:
        from assemblyguard.learned import Corrected, Learned  # imported here because the script does not need PyTorch

        controller = Corrected(weights, correction, seed) if correction else Learned(weights, seed)
    else:
        controller = Teacher(seed, **FIXES[fix], motion=motion)
    row, trace = run(controller, seed, error_scale, fix, shift, push_limit)
    return dict(
        row,
        weights=str(weights),
        correction=str(correction),
        shift=shift,
        push_limit=push_limit,
        motion=asdict(motion) if motion else None,
    ), trace
