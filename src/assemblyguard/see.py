"""Full attempt: find the socket with the camera, then plug in."""

import json
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np

from assemblyguard.arm import turned
from assemblyguard.attempts import FIXES, MAX_TICKS, insert
from assemblyguard.edge_fit import read_offset
from assemblyguard.plug_cell import DEPTH, STIFFNESS, Cell, SimulationError, draw
from assemblyguard.teacher import Motion, Teacher
from assemblyguard.wrist_view import WristCamera, offsets

# maximum error of the rough location: x y z twist
ROUGH = np.array([0.006, 0.006, 0.003, np.deg2rad(6.0)])
HOVER = -0.028  # tip height above the socket after looking
# camera positions: x y z twist
VIEWS = np.array([[0.0, 0.0, HOVER, 0.0], [0.005, -0.004, -0.036, 0.08], [-0.005, 0.004, -0.020, -0.08]])
SLIP = np.array([0.0015, 0.0015, 0.0015, 0.0])  # maximum shift of the plug in the fingers
EDGE_SPREAD = np.array([0.0004, 0.0016, 0.0015, 0.015])  # rms errors of the edge fit, measured on 240 pictures


class Straight:
    """Go straight down and press, without searching."""

    def __init__(self):
        self.seated = 0

    def act(self, observed, reference):
        push = -observed[11]
        self.seated = (
            self.seated + 1 if push > 22.0 and abs(observed[8]) < 0.002 and observed[2] > DEPTH - 0.0025 else 0
        )
        down = min(reference[2] + 0.0025, observed[2] + min(max(push, 0.0) + 8.0, 30.0) / STIFFNESS[2])
        return np.array([0.0, 0.0, down, 0.0]), self.seated >= 4


@cache
def eyes(path):
    """Load a network and return a function that reads a picture."""
    import torch

    from assemblyguard.eyes import network, read

    torch.set_num_threads(1)
    model = network()
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    return lambda picture: [np.asarray(part[0], float) for part in read(model, picture[None])]


class Belief:
    """Estimated socket position from all pictures. More certain pictures count more."""

    def __init__(self, cell):
        self.cell, self.origin, self.rotation = cell, cell.origin.copy(), cell.rotation.copy()
        self.found, self.weight, self.twist = [], [], 0.0

    def add(self, offset, spread):
        """Add one reading. `offset` is measured from the tip, `spread` is its expected error."""
        cell = self.cell
        tip, hand = cell.tip()
        place = np.r_[
            self.rotation.T @ (tip + hand @ offset[:3] - self.origin), self.twist + cell.observe()[5] + offset[3]
        ]
        self.found.append(np.clip(place, -ROUGH - SLIP, ROUGH + SLIP))
        self.weight.append(1.0 / np.square(spread))
        weight = np.mean(self.weight, 0)  # use the mean, because the pictures share the same camera error
        looks = np.average(self.found, axis=0, weights=self.weight)
        best = weight * looks / (weight + 3.0 / ROUGH**2)  # include the rough location with its error
        self.twist = best[3]
        cell.origin = self.origin + self.rotation @ best[:3]
        cell.rotation = turned(self.rotation, [0.0, 0.0, best[3]])
        now = cell.observe()
        cell.reference = np.r_[now[:3], now[5]]


def travel(cell, goal):
    for share in (0.5, 1.0):
        cell.advance(cell.reference + share * (goal - cell.reference), 0.4)
    cell.advance(goal, 0.2)


def believed(cell):
    """Estimated offset from the plug tip to the socket."""
    tip, hand = cell.tip()
    return np.r_[hand.T @ (cell.origin - tip), -cell.observe()[5]]


def make(seed):
    """Build the cell with a rough socket location."""
    part, setup = draw(np.random.default_rng([seed, 0]))
    x, y, z, twist = np.random.default_rng([seed, 13]).uniform(-1.0, 1.0, 4) * ROUGH
    tilt = setup.estimate_error[3:5]  # the camera does not measure tilt, so this error stays
    return Cell(part, replace(setup, estimate_error=(x, y, z, *tilt, twist), start=(0.0, 0.0, HOVER)), seed)


def find_socket(cell, seed, sight, models, look, looks):
    """Take pictures from several positions and move over the socket. Returns the errors."""
    belief, errors = Belief(cell), []
    if sight == 'perfect':
        travel(cell, VIEWS[0])
        belief.add(offsets(cell)[0], np.full(4, 1e-9))
        errors.append([0.0] * 4)
    elif sight != 'none':
        camera = WristCamera(cell.model, np.random.default_rng([seed, 17]), look, arm=True, bare=sight == 'hand')
        for view in VIEWS[:looks]:
            travel(cell, view)
            picture = camera.shoot(cell.data)
            if sight == 'edges':
                found, spread = read_offset(picture, believed(cell), seed), EDGE_SPREAD
            else:
                found, spread = eyes(models[sight])(picture)
            errors.append((found - offsets(cell)[int(sight == 'hand')]).tolist())
            belief.add(found, spread)
        camera.close()
    travel(cell, VIEWS[0])
    return errors


def controller_for(touch, seed, models):
    if touch == 'straight':
        return Straight()
    if touch == 'script':
        return Teacher(seed, **FIXES['both'], motion=Motion(**json.loads(Path(models['script']).read_text())))
    from assemblyguard.learned import Corrected

    return Corrected(models['base'], models['practice'], seed)


def attempt(seed, sight, touch, models, look='plain', looks=3):
    """Run one part from the rough location to the pull test.

    `sight` is none, hand, pair, edges or perfect.
    `touch` is straight, script or policy.
    """
    row = dict(seed=seed, sight=sight, touch=touch, look=look, report='error', ticks=MAX_TICKS, holds=False)
    try:
        cell = make(seed)
        errors = find_socket(cell, seed, sight, models, look, looks)
        left = believed(cell) - offsets(cell)[0]
        row.update(vision_error=errors, error_left=left.tolist())
        controller = controller_for(touch, seed, models)
        report, tick, _ = insert(cell, controller, 8.0 if touch == 'policy' else None)
        return dict(row, report=report, ticks=tick, **cell.release_and_prove())
    except SimulationError:
        return row
