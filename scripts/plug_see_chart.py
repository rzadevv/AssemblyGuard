"""Plot completed parts against the error left by the camera (SVG)."""

import argparse
import json
from pathlib import Path

import numpy as np

W, H, LEFT, RIGHT, TOP, BOTTOM = 880, 460, 64, 190, 84, 76
EDGES = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0)  # mm
LINES = [
    ('policy', 'Learned touch', '#257de0'),
    ('script', 'Tuned script', '#00b894'),
    ('straight', 'Push straight', '#f47230'),
]


def shares(folders):
    """Number of attempts and completed parts per error range."""
    counts = {}
    for touch, _, _ in LINES:
        rows = [
            json.loads(line)
            for folder in folders
            for path in sorted(folder.glob(f'*-{touch}.jsonl'))
            for line in path.open()
        ]
        rows = [r for r in rows if r['sight'] in ('hand', 'pair', 'edges') and 'error_left' in r]
        side = [1e3 * np.hypot(*r['error_left'][:2]) for r in rows]
        good = [float(r['report'] == 'done' and r['holds']) for r in rows]
        counts[touch] = np.histogram(side, EDGES)[0], np.histogram(side, EDGES, weights=good)[0]
    return counts


def chart(counts):
    def x(mm):
        return LEFT + mm / EDGES[-1] * (W - LEFT - RIGHT)

    def y(percent):
        return H - BOTTOM - percent / 100 * (H - TOP - BOTTOM)

    def text(at_x, at_y, words, size=13, fill='#666666', anchor='start', weight=400):
        return f'<text x="{at_x:.1f}" y="{at_y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{words}</text>'

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="system-ui, Segoe UI, Helvetica, Arial, sans-serif" role="img">',
        '<title>Parts completed against the sideways error left after looking</title>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        text(LEFT, 30, 'Touch covers for the camera when it is more than 1.5 mm wrong', 18, '#191919', weight=600),
        text(
            LEFT,
            52,
            f'{counts["policy"][0].sum():,} attempts per line: learned cameras and edge fit, both kinds of pictures, errors up to 6 mm',
        ),
    ]
    for percent in range(0, 101, 25):
        out += [
            f'<path d="M{LEFT} {y(percent):.1f}H{W - RIGHT}" stroke="{"#c2c2c2" if percent == 0 else "#e6e6e6"}"/>',
            text(LEFT - 10, y(percent) + 4, f'{percent}%', anchor='end'),
        ]
    out += [text(x(mm), H - BOTTOM + 22, f'{mm:g}', anchor='middle', fill='#191919') for mm in range(7)]
    out.append(text((LEFT + W - RIGHT) / 2, H - 20, 'Sideways error left after looking, in mm', 12, anchor='middle'))
    middles = np.add(EDGES[:-1], EDGES[1:]) / 2
    for (name, label, colour), shift in zip(LINES, (-14, 22, 0), strict=True):
        percent = 100.0 * counts[name][1] / counts[name][0]
        points = [(x(a), y(b)) for a, b in zip(middles, percent, strict=True)]
        out.append(
            f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in points)}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        )
        out += [
            f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4.5" fill="{colour}" stroke="#ffffff" stroke-width="2"/>'
            for a, b in points
        ]
        at = points[-1][1] + shift
        out += [
            f'<path d="M{W - RIGHT + 6} {at - 5:.1f}h14" stroke="{colour}" stroke-width="4" stroke-linecap="round"/>',
            text(W - RIGHT + 28, at, label, 14, '#191919', weight=600),
        ]
    return '\n'.join([*out, '</svg>', ''])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('folders', type=Path, nargs='+')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = shares(args.folders)
    args.output.write_text(chart(counts))
    print(
        '| Sideways error left | Attempts | '
        + ' | '.join(label for _, label, _ in LINES)
        + ' |\n|---|---:|'
        + '---:|' * len(LINES)
    )
    for i, (low, high) in enumerate(zip(EDGES[:-1], EDGES[1:], strict=True)):
        print(
            f'| {low:g} to {high:g} mm | {counts["policy"][0][i]:,} | '
            + ' | '.join(f'{100.0 * counts[t][1][i] / counts[t][0][i]:.1f}%' for t, _, _ in LINES)
            + ' |'
        )


if __name__ == '__main__':
    main()
