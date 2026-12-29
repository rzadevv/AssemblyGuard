"""Record attempts and make the demo videos."""

import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from assemblyguard.attempts import attempt, make_cell
from assemblyguard.plug_cell import CHAMFER, HALF_X, HALF_Y
from assemblyguard.teacher import Motion

FPS = 30
W, H = 1920, 1080
INK, PAPER = '0x20262d', (238, 240, 242)
GOOD, BAD = (46, 139, 87), (200, 60, 50)
COLOURS = dict(
    wall=(0.35, 0.55, 0.75, 0.28),
    rim=(0.35, 0.55, 0.75, 0.28),
    lead=(0.35, 0.55, 0.75, 0.28),
    stop=(0.25, 0.29, 0.34, 1.0),
    pedestal=(0.25, 0.29, 0.34, 1.0),
    terminal=(0.95, 0.75, 0.25, 1.0),
    pin=(0.15, 0.65, 0.40, 1.0),
    shell=(0.93, 0.50, 0.16, 1.0),
    cam=(0.70, 0.10, 0.14, 1.0),
    pad=(0.16, 0.17, 0.20, 1.0),
    jaw=(0.80, 0.81, 0.83, 1.0),
    table=(0.66, 0.68, 0.70, 1.0),
)


def watch(job):
    """Run one attempt and save all joint positions."""
    (name, options), seed, error_scale = job
    frames = []

    def keep(step):
        def stepped(model, data):
            step(model, data)
            if data.time * FPS >= len(frames):
                frames.append(np.r_[data.time, data.qpos])

        return stepped

    with patch.object(mujoco, 'mj_step', keep(mujoco.mj_step)), patch.object(mujoco, 'mj_step2', keep(mujoco.mj_step2)):
        row, trace = attempt(seed, error_scale=error_scale, **options)
    return name, row, np.array(frames, np.float32), trace


def policy(words):
    """Name and options of a policy. Without weights it is the script."""
    name, *pairs = words
    options = dict(weights=None, fix='none') | dict(pair.split('=', 1) for pair in pairs)
    if 'motion' in options:
        options['motion'] = Motion(**json.loads(Path(options['motion']).read_text()))
    if 'push_limit' in options:
        options['push_limit'] = float(options['push_limit'])
    return name, options


def record(args):
    policies = [policy(words) for words in args.policy]
    jobs = list(product(policies, range(args.start, args.start + args.count), [args.error_scale]))
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(watch, jobs))
    arrays, rows = {}, []
    for name, row, frames, trace in results:
        arrays[f'{name}-{row["seed"]}-frames'], arrays[f'{name}-{row["seed"]}-trace'] = frames, trace
        rows.append(dict(name=name, **row))
    np.savez_compressed(args.output, rows=json.dumps(rows), **arrays)
    for name, _ in policies:
        print(name, ''.join('.' if r['report'] == 'done' and r['holds'] else 'X' for r in rows if r['name'] == name))


class Stage:
    """Draw one recorded attempt. The colours have no effect on the physics."""

    def __init__(self, archive, name, seed, height, width, cell=None):
        self.row = next(r for r in json.loads(str(archive['rows'])) if (r['name'], r['seed']) == (name, seed))
        if self.row['report'] == 'error':
            raise SystemExit(f'The simulator failed on part {seed} ({name}), so there is nothing to film')
        self.frames = archive[f'{name}-{seed}-frames']
        self.trace = archive[f'{name}-{seed}-trace']
        self.ok = self.row['report'] == 'done' and self.row['holds']
        self.end = float(self.trace[-1, 0])  # the controller stops here, then the plug is released and pulled
        cell = cell or make_cell(seed, self.row['error_scale'], 'none', self.row.get('shift'))
        self.model, self.data = cell.model, mujoco.MjData(cell.model)
        self.origin, self.rotation, self.socket = cell.origin, cell.rotation, cell.true_origin
        model = self.model
        for i in range(model.ngeom):
            name = model.geom(i).name.split('_')[0]
            if name in COLOURS:
                model.geom_rgba[i] = COLOURS[name]
                model.geom_group[i] = 2
        for i in range(model.ntex):
            sky = model.tex_type[i] == mujoco.mjtTexture.mjTEXTURE_SKYBOX
            first, size = model.tex_adr[i], model.tex_width[i] * model.tex_height[i] * model.tex_nchannel[i]
            model.tex_data[first : first + size] = np.resize(PAPER if sky else (203, 207, 212), size)
        model.mat_reflectance[:] = 0.0
        model.vis.rgba.haze[:] = [*(np.array(PAPER) / 255.0), 1.0]
        model.vis.global_.offwidth, model.vis.global_.offheight = W, H
        model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = 0.55, 0.30
        model.light_diffuse[:] *= 0.45  # softer shadows
        model.vis.quality.shadowsize, model.vis.quality.offsamples = 4096, 4
        self.renderer = mujoco.Renderer(model, height, width)

    def add(self, kind, size, position, rotation, rgba):
        scene = self.renderer.scene
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            kind,
            np.asarray(size, float),
            position,
            rotation.ravel(),
            np.asarray(rgba, np.float32),
        )
        scene.ngeom += 1

    def draw(self, seconds, camera):
        """Draw the attempt at time `seconds`."""
        frame = self.frames[min(np.searchsorted(self.frames[:, 0], seconds), len(self.frames) - 1)]
        self.data.qpos[:] = frame[1:]
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera)
        for side in ('left', 'right'):
            pad = self.data.geom(f'pad_{side}')
            rotation = pad.xmat.reshape(3, 3)
            self.add(
                mujoco.mjtGeom.mjGEOM_BOX,
                (0.0045, 0.009, 0.0195),
                pad.xpos + rotation @ [0.0, 0.0, -0.0275],
                rotation,
                COLOURS['jaw'],
            )
        # where the robot expects the socket
        for axis, sign in product((0, 1), (-1.0, 1.0)):
            offset, half = np.zeros(3), np.full(3, 0.00022)
            offset[axis] = sign * ((HALF_X, HALF_Y)[axis] + CHAMFER)
            half[1 - axis] = (HALF_X, HALF_Y)[1 - axis] + CHAMFER
            self.add(
                mujoco.mjtGeom.mjGEOM_BOX,
                half,
                self.origin + self.rotation @ offset,
                self.rotation,
                (0.85, 0.1, 0.55, 1.0),
            )
        return self.renderer.render()


def close_up(socket):
    camera = mujoco.MjvCamera()
    camera.lookat[:] = socket + [0.0, 0.0, 0.012]
    camera.distance, camera.azimuth, camera.elevation = 0.112, 152.0, -20.0
    return camera


def force_strip(trace, seconds, height, width, span=15.0):
    """Plot of the wrist force. The top is the 45 N limit."""
    image = np.full((height, width, 3), 250, np.uint8)
    past = trace[trace[:, 0] <= seconds]
    if len(past) > 1:
        at = np.linspace(0.0, span, width)
        force = np.interp(at, past[:, 0] - trace[0, 0], np.linalg.norm(past[:, 10:13], axis=1), right=np.nan)
        row = (height - 1) * (1.0 - np.clip(force / 45.0, 0.0, 1.0))
        for x in np.flatnonzero(np.isfinite(row)):
            image[int(row[x]) :, x] = 178, 200, 222
            image[max(int(row[x]) - 2, 0) : int(row[x]) + 2, x] = 44, 95, 145
    return image


@cache
def font(style):
    return subprocess.run(
        ['fc-match', '-f', '%{file}', f'Noto Sans:{style}'], capture_output=True, text=True, check=True
    ).stdout


def text(message, x, y, size, colour=INK, enable='1', bold=False):
    message = message.replace(':', r'\:')
    return (
        f"drawtext=fontfile='{font('bold' if bold else 'regular')}':text='{message}':expansion=none:fontcolor={colour}:"
        f"fontsize={size}:x={x}:y={y}:enable='{enable}'"
    )


def encode(path, frames, filters):
    command = [
        'ffmpeg',
        '-v',
        'error',
        '-y',
        '-f',
        'rawvideo',
        '-pix_fmt',
        'rgb24',
        '-video_size',
        f'{W}x{H}',
        '-framerate',
        str(FPS),
        '-i',
        '-',
        '-vf',
        ','.join(filters),
        '-c:v',
        'libx264',
        '-crf',
        '18',
        '-pix_fmt',
        'yuv420p',
        '-movflags',
        '+faststart',
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as video:
        for frame in frames:
            video.stdin.write(frame.tobytes())
        video.stdin.close()
        if video.wait():
            raise RuntimeError('FFmpeg could not encode the video')


def duel(archive, seed, titles, path):
    """Both policies on the same part, in real time."""
    top, strip = 150, 130
    panel, half = H - top - strip - 60, W // 2
    stages = [Stage(archive, name, seed, panel, half) for name in titles]
    begin = min(s.trace[0, 0] for s in stages)
    length = max(s.frames[-1, 0] for s in stages) - begin + 1.5
    cameras = [close_up(s.socket) for s in stages]

    def frames():
        for i in range(round(length * FPS)):
            image = np.full((H, W, 3), PAPER, np.uint8)
            for k, stage in enumerate(stages):
                now = begin + i / FPS
                image[top : top + panel, k * half : (k + 1) * half] = stage.draw(now, cameras[k])
                image[H - strip :, k * half : (k + 1) * half] = force_strip(stage.trace, now, strip, half)
                if now > stage.frames[-1, 0]:
                    image[top - 8 : top, k * half : (k + 1) * half] = GOOD if stage.ok else BAD
            image[top:, half - 2 : half + 2] = PAPER
            yield image

    error = 1e3 * stages[0].rotation.T @ (stages[0].origin - stages[0].socket)
    filters = [
        text(
            f'Same part. The socket is {np.hypot(*error[:2]):.1f} mm from where the robot thinks it is (pink outline)',
            40,
            22,
            40,
            bold=True,
        )
    ]
    for k, (stage, title) in enumerate(zip(stages, titles.values(), strict=True)):
        x, end, over = k * half + 40, stage.end - begin, stage.frames[-1, 0] - begin
        seated = stage.row['report'] == 'done'
        colour = '0x%02x%02x%02x' % (GOOD if stage.ok else BAD)
        stop = {
            'done': f'Done at {end:.1f} s. Now a 10 N pull',
            'timeout': 'Out of time after 15 s',
            'guard': 'Stopped by the force limit',
        }[stage.row['report']]
        last = 'Plugged in, holds under 10 N' if stage.ok else 'Came loose' if seated else 'Not plugged in'
        filters += [
            text(title, x, 86, 36),
            text('Wrist force over 15 s. Top edge: 45 N safety limit', x, H - strip - 48, 28),
            text(stop, x + 380, 88, 32, enable=f'between(t,{end},{over})'),
            text(last, x + 380, 86, 36, colour, f'gt(t,{over})', True),
        ]
    encode(path, frames(), filters)


def crowd(archive, seeds, titles, path, speed=2.0):
    """Many parts at once, both policies side by side."""
    side = int(np.ceil(np.sqrt(len(seeds))))
    top, gap = 150, 6
    height, width = (H - top) // side - gap, (W // 2 - 30) // side - gap
    count = round((19.0 / speed + 1.5) * FPS)
    with tempfile.NamedTemporaryFile(dir=path.parent) as store:  # about 2 GB, too large for /tmp in memory
        shape = count, H, W, 3
        film = np.memmap(store, np.uint8, 'w+', shape=shape)
        film[:] = PAPER
        filters, solved = [], []
        for k, (name, title) in enumerate(titles.items()):
            solved.append(0)
            for n, seed in enumerate(seeds):
                stage = Stage(archive, name, seed, height, width)
                camera, begin = close_up(stage.socket), stage.trace[0, 0]
                y, x = top + (n // side) * (height + gap), k * (W // 2 + 10) + 10 + (n % side) * (width + gap)
                still = None
                for i in range(count):
                    now = begin + i / FPS * speed
                    over = now > stage.frames[-1, 0]
                    still = stage.draw(now, camera) if still is None or not over else still
                    film[i, y : y + height, x : x + width] = still
                    if over:
                        film[i, y + height - 14 : y + height, x : x + width] = GOOD if stage.ok else BAD
                solved[k] += stage.ok
                stage.renderer.close()
            filters.append(text(f'{title}: {solved[k]} of {len(seeds)}', k * (W // 2 + 10) + 20, 86, 36))
        filters += [
            text(f'The first {len(seeds)} test parts, not selected ({speed:g}x speed)', 20, 22, 40, bold=True),
            text('Red: not plugged in, or stopped by the 45 N force limit', W // 2 + 30, 32, 30),
        ]
        encode(path, film, filters)


def film(args):
    archive = dict(np.load(args.recording))
    titles = dict(before=args.before, after=args.after)
    seeds = sorted({r['seed'] for r in json.loads(str(archive['rows']))})
    if args.scene == 'duel':
        duel(archive, args.seed or seeds[0], titles, args.output)
    else:
        crowd(archive, seeds, titles, args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    r = commands.add_parser('record')
    r.add_argument('output', type=Path)
    r.add_argument(
        '--policy',
        nargs='+',
        action='append',
        required=True,
        metavar=('NAME', 'OPTION=VALUE'),
        help='options: weights, correction, push_limit, fix, motion',
    )
    r.add_argument('--start', type=int, default=50_000_000)
    r.add_argument('--count', type=int, default=16)
    r.add_argument('--error-scale', type=float, nargs='+', default=[2.0])
    r.add_argument('--workers', type=int, default=4)
    f = commands.add_parser('film')
    f.add_argument('output', type=Path)
    f.add_argument('--recording', type=Path, required=True)
    f.add_argument('--scene', choices=('duel', 'crowd'), required=True)
    f.add_argument('--seed', type=int)
    f.add_argument('--before', default='Before')
    f.add_argument('--after', default='After')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    (record if args.command == 'record' else film)(args)


if __name__ == '__main__':
    main()
