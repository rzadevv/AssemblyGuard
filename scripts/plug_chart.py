"""Plot completed parts against the size of the position error (SVG)."""

import argparse
import json
from pathlib import Path

W, H, LEFT, RIGHT, TOP, BOTTOM = 880, 460, 64, 200, 84, 80
LINES = [
    ('practised', 'After practice', '#257de0'),
    ('script', 'Tuned script', '#00b894'),
    ('original', 'Original policy', '#f47230'),
]


def completed(folder):
    """Completed parts in percent, with the 95% Wilson interval."""
    rows = [json.loads(line) for line in (folder / 'outcomes.jsonl').open()]
    n, share, z = len(rows), sum(r['report'] == 'done' and r['holds'] for r in rows) / len(rows), 1.96
    middle, half = share + z * z / (2 * n), z * (share * (1 - share) / n + z * z / (4 * n * n)) ** 0.5
    return tuple(100 * v / (1 + z * z / n) for v in (share * (1 + z * z / n), middle - half, middle + half))


def spread(wanted, gap=36):
    """Move labels apart so they do not overlap."""
    placed = []
    for y in wanted:
        placed.append(max(y, placed[-1] + gap) if placed else y)
    return placed


def chart(values, scales):
    def x(scale):
        return LEFT + (scale - scales[0]) / (scales[-1] - scales[0]) * (W - LEFT - RIGHT)

    def y(percent):
        return H - BOTTOM - percent / 100 * (H - TOP - BOTTOM)

    def text(at_x, at_y, words, size=13, fill='#666666', anchor='start', weight=400):
        return f'<text x="{at_x:.1f}" y="{at_y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{words}</text>'

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="system-ui, Segoe UI, Helvetica, Arial, sans-serif" role="img">',
        '<title>Parts completed against the size of the position error</title>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        text(LEFT, 30, 'Parts completed as the position error grows', 18, '#191919', weight=600),
        text(LEFT, 52, 'Same 1,000 unseen parts at every point. Shaded: 95% interval.'),
    ]
    for percent in range(0, 101, 25):
        out += [
            f'<path d="M{LEFT} {y(percent):.1f}H{W - RIGHT}" stroke="{"#c2c2c2" if percent == 0 else "#e6e6e6"}"/>',
            text(LEFT - 10, y(percent) + 4, f'{percent}%', anchor='end'),
        ]
    for scale in scales:
        out += [
            text(x(scale), H - BOTTOM + 22, f'{scale:g}x', anchor='middle', fill='#191919'),
            text(x(scale), H - BOTTOM + 39, f'{0.8 * scale:.2g} mm, {0.7 * scale:.2g}°', 11, anchor='middle'),
        ]
    out.append(
        text(
            (LEFT + W - RIGHT) / 2,
            H - 14,
            'Position error relative to normal, with its standard deviation sideways and in twist',
            12,
            anchor='middle',
        )
    )
    for name, _, colour in LINES:
        upper = ' '.join(f'{x(s):.1f},{y(values[name, s][2]):.1f}' for s in scales)
        lower = ' '.join(f'{x(s):.1f},{y(values[name, s][1]):.1f}' for s in reversed(scales))
        out.append(f'<polygon points="{upper} {lower}" fill="{colour}" opacity=".12"/>')
    for name, _, colour in LINES:
        width = 6 if name == LINES[0][0] else 2  # thicker, so it stays visible behind the others
        points = [(x(s), y(values[name, s][0])) for s in scales]
        out.append(
            f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in points)}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>'
        )
        out += [
            f'<circle cx="{a:.1f}" cy="{b:.1f}" r="{4 + width / 2:g}" fill="{colour}" stroke="#ffffff" stroke-width="2"/>'
            for a, b in points
        ]
    ends = sorted(LINES, key=lambda line: -values[line[0], scales[-1]][0])
    wanted = [y(values[name, scales[-1]][0]) for name, _, _ in ends]
    for (name, label, colour), end, at in zip(ends, wanted, spread(wanted), strict=True):
        if at - end > 2:
            out.append(f'<path d="M{W - RIGHT + 7} {end:.1f}L{W - RIGHT + 18} {at:.1f}" stroke="#c2c2c2" fill="none"/>')
        out += [
            f'<path d="M{W - RIGHT + 22} {at - 6:.1f}h14" stroke="{colour}" stroke-width="4" stroke-linecap="round"/>',
            text(W - RIGHT + 44, at - 1, label, 14, '#191919', weight=600),
            text(W - RIGHT + 44, at + 15, f'{values[name, scales[-1]][0]:.0f}% at {scales[-1]:g}x'),
        ]
    return '\n'.join([*out, '</svg>', ''])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sweep', type=Path, help='folder with rollouts named LINE-SCALE')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scales = sorted({float(p.name.rsplit('-', 1)[1]) for p in args.sweep.iterdir() if p.is_dir()})
    values = {(name, s): completed(args.sweep / f'{name}-{s:g}') for name, _, _ in LINES for s in scales}
    args.output.write_text(chart(values, scales))
    print('| Error | ' + ' | '.join(label for _, label, _ in LINES) + ' |\n|---|' + '---:|' * len(LINES))
    for s in scales:
        print(
            f'| {s:g}x | '
            + ' | '.join('{:.1f}% ({:.1f}-{:.1f})'.format(*values[name, s]) for name, _, _ in LINES)
            + ' |'
        )


if __name__ == '__main__':
    main()
