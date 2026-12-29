"""Make training pictures, train the camera network and test it."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import mujoco
import numpy as np

from assemblyguard.arm import solve_pose, turned
from assemblyguard.attempts import make_cell
from assemblyguard.plug_cell import TIP
from assemblyguard.wrist_view import PER_CELL, WristCamera, offsets

AXES = ('x', 'y', 'z', 'twist')


def pictures(seed, look, arm, bare):
    """Pictures of one cell from random positions."""
    cell, rng = make_cell(seed, 0.0, 'none'), np.random.default_rng([seed, 11])
    camera = WristCamera(cell.model, rng, look, arm, bare)
    model, data = cell.model, cell.data
    q, address, images, truth = data.qpos[:7].copy(), model.joint('plug').qposadr[0], [], []
    while len(images) < PER_CELL:
        start = np.array([*rng.uniform(-0.009, 0.009, 2), rng.uniform(-0.045, -0.006)])
        frame = turned(cell.true_rotation, [*rng.normal(0.0, np.deg2rad(0.7), 2), rng.uniform(-0.2, 0.2)])
        solved = solve_pose(model, data, cell.true_origin + cell.true_rotation @ start - TIP * frame[:, 2], frame, q)
        if solved is None:
            continue
        hand = data.site_xmat[cell.site].reshape(3, 3).copy()
        y, z, angle = np.clip(rng.normal(size=3), -2.5, 2.5) * [0.0006, 0.0006, np.deg2rad(1.2)]
        data.qpos[address : address + 3] = data.site_xpos[cell.site] + hand @ [0.0, y, z]
        mujoco.mju_mat2Quat(data.qpos[address + 3 : address + 7], turned(hand, [angle, 0.0, 0.0]).ravel())
        mujoco.mj_forward(model, data)
        images.append(camera.shoot(data))
        truth.append(offsets(cell))
    camera.close()
    return np.array(images), np.array(truth, np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('pictures', 'train', 'test'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--start', type=int, default=110_000_000)
    parser.add_argument('--cells', type=int, default=1000)
    parser.add_argument('--look', choices=('plain', 'strange'), default='plain')
    parser.add_argument('--arm', action='store_true', help='draw the arm and its shadow as well')
    parser.add_argument('--pictures', type=Path, nargs='+')
    parser.add_argument('--augment', action='store_true', help='uneven light and patches while training')
    parser.add_argument('--weights', type=Path)
    parser.add_argument(
        '--from-hand',
        action='store_true',
        help='leave the plug out of the picture and read the socket from the kinematic tip',
    )
    parser.add_argument('--minutes', type=float, default=30.0)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'{args.output} already exists')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == 'pictures':
        with ProcessPoolExecutor(args.workers) as pool:
            sets = list(
                pool.map(
                    partial(pictures, look=args.look, arm=args.arm, bare=args.from_hand),
                    range(args.start, args.start + args.cells),
                    chunksize=4,
                )
            )
        np.savez(args.output, images=np.concatenate([s[0] for s in sets]), truth=np.concatenate([s[1] for s in sets]))
        return
    import torch

    from assemblyguard.eyes import network, read, train

    images = np.concatenate([np.load(path)['images'] for path in args.pictures])
    truth = np.concatenate([np.load(path)['truth'][:, int(args.from_hand)] for path in args.pictures])
    if args.command == 'train':
        torch.save(
            train(images, truth, args.minutes, args.seed, partial(print, flush=True), args.augment).state_dict(),
            args.output,
        )
        return
    model = network()
    model.load_state_dict(torch.load(args.weights, weights_only=True))
    found, spread = read(model.eval(), images)
    error = (found - truth) * [1e3, 1e3, 1e3, np.rad2deg(1.0)]
    result = {
        axis: dict(
            rms=float(np.sqrt(np.mean(e**2))),
            median=float(np.median(abs(e))),
            worst_1pc=float(np.quantile(abs(e), 0.99)),
            times_stated=float(np.sqrt(np.mean(r**2))),
        )
        for axis, e, r in zip(AXES, error.T, ((found - truth) / spread).T, strict=True)
    }
    args.output.write_text(json.dumps(dict(pictures=len(images), **result), indent=1) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
