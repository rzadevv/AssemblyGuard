from dataclasses import replace

import mujoco
import numpy as np
import pytest

from assemblyguard.edge_fit import SOCKET, project, read_offset, relative_offset
from assemblyguard.plug_cell import Cell, draw
from assemblyguard.see import HOVER, ROUGH, SLIP, VIEWS, Belief, believed, travel
from assemblyguard.wrist_view import SIZE, WristCamera, offsets


def hovering(seed, wrong=(0.004, -0.005, 0.002, 0.08)):
    """Cell above the socket, with a wrong socket estimate."""
    part, setup = draw(np.random.default_rng([seed, 0]))
    x, y, z, twist = wrong
    return Cell(
        part, replace(setup, estimate_error=(x, y, z, *setup.estimate_error[3:5], twist), start=(0.0, 0.0, HOVER)), seed
    )


def rotation_vector(matrix):
    turn = np.empty(3)
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, matrix.ravel())
    mujoco.mju_quat2Vel(turn, quaternion, 1.0)
    return turn


def left(cell):
    """Distance between the estimated and the real socket."""
    return believed(cell) - offsets(cell)[0]


@pytest.fixture
def camera():
    made = []

    def make(cell, **options):
        try:
            made.append(WristCamera(cell.model, np.random.default_rng(3), **options))
        except (RuntimeError, AttributeError, ImportError, mujoco.FatalError) as error:
            pytest.skip(f'no renderer: {error}')
        return made[-1]

    yield make
    for one in made:
        one.close()


def test_true_offsets_bring_the_belief_onto_the_socket():
    cell = hovering(5)
    belief = Belief(cell)
    assert np.linalg.norm(left(cell)[:3]) > 0.004
    for view in VIEWS:
        travel(cell, view)
        belief.add(offsets(cell)[0], np.full(4, 1e-9))
        assert np.all(abs(left(cell)) < [1e-4, 1e-4, 1e-4, 1e-3])


def test_a_look_that_is_unsure_or_impossible_cannot_carry_the_belief_away():
    cell = hovering(5)
    before = cell.origin.copy()
    Belief(cell).add(np.array([0.05, 0.05, 0.05, 1.0]), np.full(4, 1e3))
    assert np.allclose(cell.origin, before, atol=1e-6)
    Belief(cell).add(np.array([0.05, 0.05, 0.5, 1.0]), np.full(4, 1e-9))
    assert np.all(abs(cell.origin - before) <= np.linalg.norm((ROUGH + SLIP)[:3]) + 1e-9)


def test_projected_socket_edges_lie_on_edges_of_the_picture(camera):
    """The camera model of the edge fit must match the renderer."""
    cell = hovering(5, (0.0, 0.0, 0.0, 0.0))
    eye = camera(cell, mount=0.0, bare=True)
    image = eye.shoot(cell.data).astype(float)
    tip, hand = cell.tip()
    turn = hand.T @ cell.true_rotation
    down, right = np.gradient(image)
    strength = np.hypot(down, right)

    def on_edges(shift):
        at = project(SOCKET[0] @ turn.T + hand.T @ (cell.true_origin - tip) + shift).round().astype(int)
        at = at[np.all((at > 0) & (at < SIZE), 1)]
        return strength[at[:, 1], at[:, 0]].mean()

    here = on_edges(np.zeros(3))
    assert all(
        here > 1.3 * on_edges(np.array(shift))
        for shift in ([0.002, 0.0, 0.0], [-0.002, 0.0, 0.0], [0.0, 0.002, 0.0], [0.0, -0.002, 0.0])
    )


def test_pictures_without_the_plug_do_not_betray_where_it_sits(camera):
    cell = hovering(5)
    eye, shots = camera(cell, bare=True, arm=True), []
    for shift in (0.0, 0.001):
        cell.data.qpos[cell.model.joint('plug').qposadr[0]] += shift
        mujoco.mj_forward(cell.model, cell.data)
        eye.rng = np.random.default_rng(9)
        shots.append(eye.shoot(cell.data))
    assert np.array_equal(*shots)


def test_edge_fit_measures_along_the_hand_when_the_plug_is_tilted():
    """With perfect poses the result must be equal to `offsets`."""
    cell = hovering(5)
    tip, hand = cell.tip()
    plug, turn = cell.data.site_xpos[cell.plug_site], cell.data.site_xmat[cell.plug_site].reshape(3, 3)
    slip = np.r_[hand.T @ (plug - tip), rotation_vector(hand.T @ turn)]
    socket = np.r_[hand.T @ (cell.true_origin - tip), rotation_vector(hand.T @ cell.true_rotation)]
    found = relative_offset(np.zeros(6), slip, socket)
    assert np.allclose(found, offsets(cell)[0], atol=1e-6)


def test_edge_fit_reads_a_clean_picture(camera):
    cell = hovering(5)
    rough = believed(cell)
    found = read_offset(camera(cell, mount=0.0).shoot(cell.data), rough, 0)
    assert np.all(abs(found - offsets(cell)[0]) < [0.0008, 0.003, 0.003, 0.03])


def test_training_states_honest_spreads_and_patches_keep_the_shape():
    torch = pytest.importorskip('torch')
    from assemblyguard.eyes import disturb, network, read, train

    pixels = torch.zeros(3, 1, SIZE, SIZE)
    changed = disturb(pixels.clone())
    assert (
        changed.shape == pixels.shape
        and changed.min() >= -1.0
        and changed.max() <= 1.0
        and not torch.equal(changed, pixels)
    )
    rng = np.random.default_rng(0)
    images, truth = (
        rng.integers(0, 256, (240, SIZE, SIZE), np.uint8),
        rng.normal(0.0, 0.003, (240, 4)).astype(np.float32),
    )
    model = train(images, truth, 0.05, 0, lambda line: None, False)
    found, spread = read(model, images[-12:])
    assert np.allclose(np.sqrt(np.mean(((found - truth[-12:]) / spread) ** 2, 0)), 1.0, atol=0.02)
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in network().parameters())


def test_film_marks_the_opening_where_it_was_read():
    from plug_see_demo import PICTURE, PINK, marked

    image = marked(np.full((SIZE, SIZE), 90, np.uint8), np.array([0.0, 0.0, 0.028, 0.0]))
    y, x = np.nonzero(np.all(image == PINK, -1))
    middle = project(np.array([[0.0, 0.0, 0.028]]))[0] * PICTURE / SIZE
    assert image.shape == (PICTURE, PICTURE, 3) and np.allclose(
        [(x.min() + x.max()) / 2, (y.min() + y.max()) / 2], middle, atol=4
    )
