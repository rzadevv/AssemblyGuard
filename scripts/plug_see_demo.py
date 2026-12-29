"""Make a video of one attempt with the wrist camera picture."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
from plug_demo import BAD, FPS, GOOD, PAPER, H, Stage, W, close_up, encode, text

from assemblyguard import see
from assemblyguard.edge_fit import project, rotations
from assemblyguard.plug_cell import CHAMFER, HALF_X, HALF_Y
from assemblyguard.wrist_view import SIZE

TOP, VIEW, PICTURE, HALF = 150, 560, 300, W // 2
PINK = 255, 60, 170


def watch(seed, sight, touch, models, look):
    """Run one attempt and save positions, pictures and readings."""
    frames, pictures, reads, cells = [], [], [], []
    make, shoot, add = see.make, see.WristCamera.shoot, see.Belief.add

    def keep(step):
        def stepped(model, data):
            step(model, data)
            if cells and (not frames or data.time >= frames[-1][0] + 1.0 / FPS):  # skip while the cell is built
                frames.append(np.r_[data.time, data.qpos, cells[0].origin, cells[0].rotation.ravel()])

        return stepped

    def made(seed):
        cells.append(make(seed))
        return cells[0]

    def shot(camera, data):
        pictures.append((data.time, shoot(camera, data)))
        return pictures[-1][1]

    def added(belief, offset, spread):
        reads.append(offset)
        add(belief, offset, spread)

    with (
        patch.object(mujoco, 'mj_step', keep(mujoco.mj_step)),
        patch.object(mujoco, 'mj_step2', keep(mujoco.mj_step2)),
        patch.object(see, 'make', made),
        patch.object(see.WristCamera, 'shoot', shot),
        patch.object(see.Belief, 'add', added),
    ):
        row = see.attempt(seed, sight, touch, models, look)
    return row, dict(
        frames=np.array(frames),
        trace=np.array(cells[0].trace),
        taken=np.array([t for t, _ in pictures]),
        pictures=np.array([p for _, p in pictures]),
        reads=np.array(reads),
    )


def record(args):
    models = dict(
        pair=args.eyes,
        base='models/connector/base.pt',
        practice='models/connector/practice.pt',
        script='models/connector/script.json',
    )
    arrays, rows = {}, []
    for touch in args.touch:
        row, kept = watch(args.seed, 'pair', touch, models, args.look)
        rows.append(dict(name=touch, **row))
        arrays |= {f'{touch}-{args.seed}-{key}': value for key, value in kept.items()}
        print(touch, row['report'], 'holds' if row['holds'] else 'does not hold')
    np.savez_compressed(args.output, rows=json.dumps(rows), **arrays)


def marked(picture, read):
    """Draw the predicted socket into the picture.

    It can be a few pixels off, because the real camera and grasp errors are not known.
    """
    picture = np.clip(picture * (235.0 / max(np.percentile(picture, 99.5), 1.0)), 0.0, 255.0).astype(np.uint8)
    at = (np.arange(PICTURE) * SIZE / PICTURE).astype(int)
    image = np.repeat(picture[at][:, at][..., None], 3, -1)
    x, y = HALF_X + CHAMFER, HALF_Y + CHAMFER
    corners = np.array([[-x, -y, 0.0], [x, -y, 0.0], [x, y, 0.0], [-x, y, 0.0], [-x, -y, 0.0]])
    corners = project(corners @ rotations(np.array([[0.0, 0.0, read[3]]]))[0].T + read[:3]) * PICTURE / SIZE
    for a, b in zip(corners[:-1], corners[1:], strict=True):
        for u, v in (a + np.linspace(0.0, 1.0, 200)[:, None] * (b - a)).round().astype(int):
            if 1 <= u < PICTURE - 1 and 1 <= v < PICTURE - 1:
                image[v - 1 : v + 1, u - 1 : u + 1] = PINK
    return image


def film(args):
    archive = dict(np.load(args.recording))
    rows = json.loads(str(archive['rows']))
    seed, look, names = rows[0]['seed'], rows[0]['look'], [r['name'] for r in rows]
    titles = dict(
        straight='Camera, then push straight',
        script='Camera, then the tuned script',
        policy='Camera, then the learned touch policy',
    )
    stages, sights = [], []
    for name in names:
        kept = {key: archive[f'{name}-{seed}-{key}'] for key in ('frames', 'taken', 'pictures', 'reads')}
        stage = Stage(archive, name, seed, VIEW, HALF, see.make(seed))
        size = 1 + stage.model.nq
        stages.append((stage, stage.frames[:, size : size + 3], stage.frames[:, size + 3 :].reshape(-1, 3, 3)))
        stage.frames = stage.frames[:, :size]
        sights.append((kept['taken'], [marked(p, r) for p, r in zip(kept['pictures'], kept['reads'], strict=True)]))
    begin = stages[0][0].frames[0, 0]
    length = max(s.frames[-1, 0] for s, _, _ in stages) - begin + 1.5
    gap = (HALF - 3 * PICTURE) // 4

    def frames():
        for i in range(round(length * FPS)):
            image, now = np.full((H, W, 3), PAPER, np.uint8), begin + i / FPS
            for k, ((stage, origins, rotations_), (taken, pictures)) in enumerate(zip(stages, sights, strict=True)):
                n = min(np.searchsorted(stage.frames[:, 0], now), len(origins) - 1)
                stage.origin, stage.rotation = origins[n], rotations_[n]
                left = k * HALF
                image[TOP : TOP + VIEW, left : left + HALF] = stage.draw(now, close_up(stage.socket))
                for j, (when, picture) in enumerate(zip(taken, pictures, strict=True)):
                    if now >= when:
                        x = left + gap + j * (PICTURE + gap)
                        image[H - PICTURE - 12 : H - 12, x : x + PICTURE] = picture
                if now > stage.frames[-1, 0]:
                    image[TOP - 8 : TOP, left : left + HALF] = GOOD if stage.ok else BAD
            image[TOP : TOP + VIEW, HALF - 2 : HALF + 2] = PAPER
            yield image

    wrong = see.make(seed)
    away = np.linalg.norm((wrong.rotation.T @ (wrong.origin - wrong.true_origin))[:2]) * 1e3
    unseen = ', and light and patterns like these were never trained on' if look == 'strange' else ''
    filters = [text(f'Same part. The first guess is {away:.1f} mm off{unseen}', 40, 22, 38, bold=True)]
    for k, (stage, _, _) in enumerate(stages):
        x, over = k * HALF + 40, stage.frames[-1, 0] - begin
        last = (
            'Plugged in, holds under 10 N'
            if stage.ok
            else 'Reports done, but it is not plugged in'
            if stage.row['report'] == 'done'
            else 'Not plugged in'
        )
        filters += [
            text(titles[names[k]], x, 88, 34),
            text(
                'Three looks, brightened. Pink: the reading, drawn without camera and grasp errors',
                x,
                TOP + VIEW + 16,
                22,
            ),
            text(last, x, TOP + 18, 36, '0x%02x%02x%02x' % (GOOD if stage.ok else BAD), f'gt(t,{over})', True)
            + ':box=1:boxcolor=0xeef0f2:boxborderw=10',
        ]
    encode(args.output, frames(), filters)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    r = commands.add_parser('record')
    r.add_argument('output', type=Path)
    r.add_argument('--seed', type=int, required=True)
    r.add_argument('--touch', nargs=2, choices=('straight', 'script', 'policy'), default=['straight', 'policy'])
    r.add_argument('--look', choices=('plain', 'strange'), default='strange')
    r.add_argument('--eyes', type=Path, default='models/connector/eyes.pt')
    f = commands.add_parser('film')
    f.add_argument('output', type=Path)
    f.add_argument('--recording', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    (record if args.command == 'record' else film)(args)


if __name__ == '__main__':
    main()
