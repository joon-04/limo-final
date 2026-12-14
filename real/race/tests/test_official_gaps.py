#!/usr/bin/env python3
"""Provided maps whose thin inner wall shows up in pieces (12-13, LIMO1 p1g map:
PATH BUILD REFUSED ... single inner boundary).  Gaps up to INNER_GAP_MAX_M are
joined before the midline is traced; a wider opening is still refused."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import official_map as om
import racelib as rl

RES = 0.025
FAILS = []


def check(name, ok, detail=''):
    print('%-64s %s %s' % (name, 'ok' if ok else 'FAIL', detail))
    if not ok:
        FAILS.append(name)


def room(gaps, box=None, noise=0):
    """4.2 x 3.6 m walled room, 2.4 m x 0.08 m inner divider with (fraction, width) gaps."""
    nx, ny = int(4.2 / RES) + 20, int(3.6 / RES) + 20
    free = np.zeros((ny, nx), bool)
    occ = np.zeros((ny, nx), bool)
    x0, y0, x1, y1 = 10, 10, nx - 10, ny - 10
    free[y0 + 2:y1 - 2, x0 + 2:x1 - 2] = True
    occ[y0:y1, x0:x0 + 2] = occ[y0:y1, x1 - 2:x1] = True
    occ[y0:y0 + 2, x0:x1] = occ[y1 - 2:y1, x0:x1] = True
    cy, cx = ny // 2, nx // 2
    length = int(2.4 / RES)
    keep = np.ones(length, bool)
    for frac, width in gaps:
        c, w = int(frac * length), int(round(width / RES))
        keep[max(0, c - w // 2):c - w // 2 + w] = False
    cols = np.arange(cx - length // 2, cx - length // 2 + length)[keep]
    for t in range(3):
        occ[cy - 1 + t, cols] = True
    if box is not None:
        bc, br, h = cx + int(box[0] / RES), cy - int(box[1] / RES), int(box[2] / RES / 2)
        occ[br - h:br + h, bc - h:bc + h] = True
    rng = np.random.default_rng(0)
    for _ in range(noise):
        occ[rng.integers(y0 + 5, y1 - 5), rng.integers(x0 + 5, x1 - 5)] = True
    free &= ~occ
    origin = (-(nx * RES) / 2, -(ny * RES) / 2)
    field = rl.WallField(free, RES, origin, max_dist=4.0)
    sx, sy = rl.pixel_to_world(cx, (cy + y1 - 2) / 2, ny, RES, origin)
    return field, occ, np.array([sx, sy, 0.0])


def build(*args, **kw):
    field, occ, start = room(*args, **kw)
    try:
        loop, inside, turns = om.center_loop(field, occ, start)
    except ValueError as exc:
        return None, str(exc), field
    return loop, '', field


def through_gap(loop, field):
    """True if the loop ever crosses the divider line (y ~ 0) between its ends."""
    y = loop[:, 1]
    cross = np.nonzero(np.sign(y) != np.sign(np.roll(y, -1)))[0]
    return any(abs(loop[i, 0]) < 1.2 for i in cross)


def main():
    loop, why, field = build([])
    check('an intact divider still passes', loop is not None, why)
    for name, gaps in (('one 0.15 m gap', [(0.5, 0.15)]),
                       ('two gaps 0.10 / 0.30 m', [(0.3, 0.10), (0.7, 0.30)]),
                       ('three 0.2 m gaps and noise', [(0.25, 0.2), (0.5, 0.2), (0.75, 0.2)]),
                       ('one 0.35 m gap', [(0.5, 0.35)])):
        loop, why, field = build(gaps, noise=30 if 'noise' in name else 0)
        check('a divider with %s passes' % name, loop is not None, why[:60])
        if loop is not None:
            check('  and the route goes round it, not through a gap',
                  not through_gap(loop, field))
            if 'noise' in name:
                continue  # noise dots are islands the midline ignores by design
            clear = field.clearance_pts(loop)
            check('  and the route keeps 0.3 m from every wall', float(clear.min()) >= 0.3,
                  '(%.3f m)' % float(clear.min()))
    for width in (0.6, 1.2):
        loop, why, _ = build([(0.5, width)])
        check('a %.1f m opening (drivable) is refused, not bridged' % width, loop is None)
    check('  and the refusal names the pieces and the limit', 'pieces' in why and '0.40' in why,
          why[:90])
    loop, why, _ = build([], box=(0.3, 0.9, 0.3))
    check('an intact divider with a 0.3 m box in the corridor passes', loop is not None, why)
    loop, why, _ = build([(0.5, 0.3)], box=(0.3, 0.9, 0.3))
    check('a broken divider with a 0.3 m box in the corridor passes', loop is not None, why)
    print('')
    if FAILS:
        print('%d FAILURES: %s' % (len(FAILS), ', '.join(FAILS)))
        return 1
    print('all checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
