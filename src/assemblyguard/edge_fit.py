"""Find the socket in the picture without learning, by fitting the known edges of both parts.

The edges are projected into the picture and the score is how well they lie on real edges.
The best pose is searched with the cross-entropy method. Units are metres and radians.
"""

import numpy as np

from assemblyguard.plug_cell import CHAMFER, DEPTH, HALF_X, HALF_Y, TIP
from assemblyguard.wrist_view import AIM, CAMERA, FOVY, SIZE, looking

GAP = 0.000225  # middle of the clearance range
WALL = 0.008
STARTS = 4  # number of searches, the best one is used
PRIOR = 0.002


def rectangle(x, y, z):
    corners = np.array([[-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z]])
    return list(zip(corners, np.roll(corners, -1, 0), strict=True))


def sampled(lines, spacing=0.0007):
    """Points along the edges, each with a second point that gives the direction."""
    points, along = [], []
    for a, b in lines:
        share = np.linspace(0.04, 0.96, max(int(np.linalg.norm(b - a) / spacing), 4))[:, None]
        points.append(a + share * (b - a))
        along.append(np.repeat((b - a)[None] / np.linalg.norm(b - a) * 3e-4, len(share), 0))
    return np.concatenate(points), np.concatenate(along)


INNER = HALF_X + GAP, HALF_Y + GAP
SOCKET = sampled(
    rectangle(INNER[0] + CHAMFER, INNER[1] + CHAMFER, 0.0)
    + rectangle(*INNER, CHAMFER)[:1]
    + rectangle(*INNER, CHAMFER)[2:3]
    + rectangle(INNER[0] + WALL, INNER[1] + WALL, 0.0)
    + [
        (
            np.array([s * (INNER[0] + WALL), -INNER[1] - WALL, 0.0]),
            np.array([s * (INNER[0] + WALL), -INNER[1] - WALL, DEPTH]),
        )
        for s in (-1.0, 1.0)
    ]
    + rectangle(INNER[0] + WALL, INNER[1] + WALL, DEPTH)[:1]
)
PLUG = sampled(
    [(np.array([-HALF_X, -HALF_Y, 0.0]), np.array([HALF_X, -HALF_Y, 0.0]))]
    + [(np.array([s * HALF_X, -HALF_Y, 0.0]), np.array([s * HALF_X, -HALF_Y, -0.017])) for s in (-1.0, 1.0)]
)
FINGERS = sampled(
    [
        edge
        for s in (-1.0, 1.0)
        for edge in (
            (np.array([s * HALF_X, -0.008, 0.008 - TIP]), np.array([s * (HALF_X + 0.008), -0.008, 0.008 - TIP])),
            (
                np.array([s * (HALF_X + 0.008), -0.008, -0.008 - TIP]),
                np.array([s * (HALF_X + 0.008), -0.008, 0.008 - TIP]),
            ),
            (np.array([s * HALF_X, -0.008, -0.008 - TIP]), np.array([s * HALF_X, -0.008, 0.008 - TIP])),
        )
    ]
)
AXES = looking(CAMERA, AIM)
FOCAL = SIZE / 2.0 / np.tan(np.deg2rad(FOVY) / 2.0)


def rotations(vectors):
    """Rotation matrices for many small rotation vectors."""
    angle = np.linalg.norm(vectors, axis=1)[:, None, None] + 1e-12
    x, y, z = (vectors / angle[:, 0]).T
    zero = np.zeros_like(x)
    cross = np.array([[zero, -z, y], [z, zero, -x], [-y, x, zero]]).transpose(2, 0, 1)
    return np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * cross @ cross


def project(points):
    seen = (points - CAMERA) @ AXES
    return SIZE / 2.0 - 0.5 + FOCAL * np.stack((seen[..., 0], -seen[..., 1]), -1) / -seen[..., 2:]


def edges(image, blur):
    """Smoothed gradient of the picture, scaled so weak edges also count."""
    grey = image.astype(float) / 255.0
    reach = int(3 * blur) + 1
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / blur) ** 2)
    kernel /= kernel.sum()
    for axis in (0, 1):
        grey = np.apply_along_axis(lambda line: np.convolve(np.pad(line, reach, 'edge'), kernel, 'valid'), axis, grey)
    down, right = np.gradient(grey)
    size = np.hypot(down, right)
    return np.stack((right, down), -1) / (size + 1.5 * np.median(size) + 0.002)[..., None]


def score(field, shape, poses, hidden=None):
    """Average edge strength along the projected edges, for each pose."""
    points, along = shape
    turn = rotations(poses[:, 3:]).transpose(0, 2, 1)
    at = project(points @ turn + poses[:, None, :3])
    direction = project((points + along) @ turn + poses[:, None, :3]) - at
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True) + 1e-9
    inside = np.all((at > 1.0) & (at < SIZE - 3.0), -1)
    corner = np.where(inside[..., None], at, 1.0).astype(int)
    part = np.where(inside[..., None], at, 1.0) - corner
    x, y = corner[..., 0], corner[..., 1]
    u, v = part[..., :1], part[..., 1:]
    found = (
        (1 - u) * (1 - v) * field[y, x]
        + u * (1 - v) * field[y, x + 1]
        + (1 - u) * v * field[y + 1, x]
        + u * v * field[y + 1, x + 1]
    )
    strength = abs(found[..., 0] * direction[..., 1] - found[..., 1] * direction[..., 0])
    if hidden is not None:  # ignore points hidden behind the plug
        left, right, bottom = hidden
        inside &= ~((at[..., 0] > left) & (at[..., 0] < right) & (at[..., 1] < bottom))
    return (strength * inside).sum(1) / np.maximum(inside.sum(1), len(points) // 3)


def compose(first, then):
    """Combine poses (x, y, z, rotation vector). Works for small angles."""
    turn = rotations(first[:, 3:])
    return np.concatenate((first[:, :3] + (turn @ then[:, :3, None])[..., 0], first[:, 3:] + then[:, 3:]), 1)


def search(objective, fields, middle, spread, rng):
    """Search the best values around `middle`, first on blurred edges, then on sharp ones."""
    mean, width = middle.copy(), spread.copy()
    for k, field in enumerate(fields):
        count = 800 if k == 0 else 300
        for _ in range(6):
            tries = np.clip(
                mean + width * rng.normal(size=(count, len(mean))), middle - 2.5 * spread, middle + 2.5 * spread
            )
            tries[0] = mean
            value = objective(field, tries) - PRIOR * (((tries - middle) / spread) ** 2).sum(1)
            best = tries[np.argsort(-value)[: count // 15]]
            mean, width = best.mean(0), best.std(0) + 1e-5
        width = np.maximum(width, spread * [0.15, 0.06, 0.02][k])
    return mean


def relative_offset(mount, plug, socket):
    """Offset and twist from the plug tip to the socket, in the hand frame."""
    relative = rotations(plug[None, 3:])[0].T @ rotations(socket[None, 3:])[0]
    way = rotations(mount[None, 3:])[0].T @ (socket[:3] - plug[:3])  # hand axes, not the axes of the tilted plug
    return np.array([*way, np.arctan2(relative[1, 0], relative[0, 0])])


def read_offset(image, rough, seed=0):
    """Measure x, y, z and twist from the plug tip to the socket, starting from a rough guess."""
    rng = np.random.default_rng(seed)
    fields = [edges(image, blur) for blur in (3.0, 1.5, 0.8)]

    def grasped(tries):
        slip = np.zeros((len(tries), 6))
        slip[:, 1:4] = tries[:, 6:]
        return compose(tries[:, :6], slip)

    # the finger positions are known, so they show the camera error
    half = np.deg2rad(0.5)
    held = search(
        lambda field, tries: score(field, FINGERS, tries[:, :6]) + score(field, PLUG, grasped(tries)),
        fields,
        np.zeros(9),
        np.array([0.0014, 0.0014, 0.0014, half, half, half, 0.0006, 0.0006, np.deg2rad(1.2)]),
        rng,
    )
    mount, plug = held[:6], grasped(held[None])[0]
    outline = project(PLUG[0] @ rotations(plug[None, 3:])[0].T + plug[:3])
    hidden = outline[:, 0].min() - 1.0, outline[:, 0].max() + 1.0, outline[:, 1].max() + 1.0
    middle, small = np.array([*rough[:3] + mount[:3], *mount[3:5], rough[3] + mount[5]]), np.deg2rad(1.0)
    tries = np.array(
        [
            search(
                lambda field, tries: score(field, SOCKET, tries, hidden),
                fields,
                middle,
                np.array([0.0040, 0.0040, 0.0020, small, small, np.deg2rad(4.0)]),
                rng,
            )
            for _ in range(STARTS)
        ]
    )
    socket = tries[np.argmax(score(fields[1], SOCKET, tries, hidden) + score(fields[2], SOCKET, tries, hidden))]
    return relative_offset(mount, plug, socket)


assert TIP > 0.017  # the plug edges used here are below the fingers
