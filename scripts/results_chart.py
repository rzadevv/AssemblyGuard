"""Make the results figure of the README from docs/data."""

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'docs' / 'data'
W, H, TOP, BOTTOM, WIDE = 1200, 500, 122, 412, 372
BACK, INK, SOFT, GRID = '#0f1319', '#f2f4f7', '#9aa4b2', '#262d38'
BLUE, GREEN, ORANGE = '#3987e5', '#199e70', '#d95926'
EDGES = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0)  # mm
SCALES = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)  # times the normal position error


def rows(name):
    with gzip.open(DATA / name, 'rt') as lines:
        yield from csv.DictReader(lines)


def completed(row):
    return float(row['report'] == 'done' and row['holds'] == '1')


def after_looking():
    """Completed parts (%) for each range of the error left after looking."""
    left, good = {}, {}
    for row in rows('see-final.csv.gz'):
        if row['sight'] in ('hand', 'pair', 'edges'):
            left.setdefault(row['touch'], []).append(np.hypot(float(row['left_x_mm']), float(row['left_y_mm'])))
            good.setdefault(row['touch'], []).append(completed(row))
    return {k: 100.0 * np.histogram(left[k], EDGES, weights=good[k])[0] / np.histogram(left[k], EDGES)[0] for k in left}


def without_camera():
    """Completed parts (%) for each error size, without camera."""
    good = {}
    for row in rows('development.csv.gz'):
        folder, _, run = row['run'].rpartition('/')
        if folder == 'practice/round2/after/sweep':
            name, _, scale = run.rpartition('-')
            good.setdefault((name, float(scale)), []).append(completed(row))
    return {k: [100.0 * np.mean(good[k, s]) for s in SCALES] for k in ('practised', 'script', 'original')}


def text(x, y, words, size=16, fill=SOFT, anchor='start', weight=400):
    style = f'font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}"'
    return f'<text x="{x:.1f}" y="{y:.1f}" {style}>{words}</text>'


def panel(left, title, note, axis, ticks, at, lines):
    """Draw one chart. `ticks` are (position, text), `lines` are (label, colour, width, values, label shift)."""

    def height(percent):
        return BOTTOM - percent / 100.0 * (BOTTOM - TOP)

    out = [text(left, 50, title, 22, INK, weight=600), text(left, 78, note)]
    for percent in (0, 25, 50, 75, 100):
        out.append(f'<path d="M{left + 44} {height(percent):.1f}h{WIDE}" stroke="{GRID}"/>')
        out.append(text(left + 34, height(percent) + 5, f'{percent}%', 15, anchor='end'))
    out += [text(left + 44 + where * WIDE, BOTTOM + 28, words, 15, anchor='middle') for where, words in ticks]
    out.append(text(left + 44 + WIDE / 2, BOTTOM + 60, axis, 15, anchor='middle'))
    for label, colour, width, percents, shift in lines:
        points = [(left + 44 + where * WIDE, height(p)) for where, p in zip(at, percents, strict=True)]
        path = ' '.join(f'{x:.1f},{y:.1f}' for x, y in points)
        out.append(
            f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linejoin="round"/>'
        )
        dot = f'r="{max(width / 2.0 + 1.0, 5.0):g}" fill="{colour}" stroke="{BACK}" stroke-width="2"'
        out += [f'<circle cx="{x:.1f}" cy="{y:.1f}" {dot}/>' for x, y in points]
        x, y = points[-1][0] + 14, points[-1][1] + shift
        out.append(f'<path d="M{x:.1f} {y:.1f}h12" stroke="{colour}" stroke-width="5" stroke-linecap="round"/>')
        out.append(text(x + 22, y + 5, label, 16, INK, weight=600))
    return out


def chart():
    touch, blind = after_looking(), without_camera()
    middles = np.add(EDGES[:-1], EDGES[1:]) / 2.0 / EDGES[-1]
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" '
        'font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
        '<title>Parts completed against the position error, with and without the camera</title>',
        f'<rect width="{W}" height="{H}" rx="14" fill="{BACK}"/>',
        *panel(
            32,
            'With the camera',
            'Parts completed, by the error left after looking',
            'Sideways error left, mm',
            [(mm / 6.0, f'{mm}') for mm in range(7)],
            middles,
            [
                ('Learned touch', BLUE, 8, touch['policy'], -10),
                ('Tuned script', GREEN, 3, touch['script'], 14),
                ('Push straight', ORANGE, 3, touch['straight'], -12),
            ],
        ),
        *panel(
            606,
            'By touch alone',
            'Parts completed, by the size of the position error',
            'Error per direction (std. dev.), mm',
            [((s - 0.5) / 2.5, f'{0.8 * s:.1f}') for s in SCALES],
            [(s - 0.5) / 2.5 for s in SCALES],
            [
                ('Learned touch', BLUE, 8, blind['practised'], -10),
                ('Tuned script', GREEN, 3, blind['script'], 14),
                ('First policy', ORANGE, 3, blind['original'], 0),
            ],
        ),
        '</svg>',
    ]
    return '\n'.join(out) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(chart())


if __name__ == '__main__':
    main()
