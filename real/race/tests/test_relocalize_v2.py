#!/usr/bin/env python3
"""Start-pose search v2 (2026-12-13): accepts more placements than the legacy
search on a field-of-view-limited, cluttered scan, and accepts nothing wrong.

Scene: the chicane fixture, PRO lidar profile (+-110 deg, 249 beams, sigma 0.03 m,
14 % dropped beams), car placed up to 0.3 m off the path and 0.25 rad off its
heading, half the runs with an opponent car alongside and two boxes ahead."""
import math
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
RACE = os.path.dirname(HERE)
REAL = os.path.dirname(RACE)
sys.path.insert(0, RACE)
import racelib as rl
import relocalize as rz

FIXTURE = os.path.join(HERE, 'fixtures', 'chicane_seed010.npz')
LIDAR = (0.124, 0.0, 0.0)
FAILS = []


def check(name, ok, detail=''):
    print('%-70s %s %s' % (name, 'ok' if ok else 'FAIL', detail))
    if not ok:
        FAILS.append(name)


def world():
    with np.load(FIXTURE, allow_pickle=False) as s:
        field = rl.WallField(s['field_free'], float(s['resolution']), tuple(s['origin']),
                             max_dist=4.0)
        return field, s['path_xy'].copy(), s['path_heading'].copy()


def at(pxy, phd, i, lat, dyaw):
    h = float(phd[i])
    return (float(pxy[i, 0]) - math.sin(h) * lat, float(pxy[i, 1]) + math.cos(h) * lat,
            rl.wrap(h + dyaw))


def ray_box(o, d, box):
    cx, cy, hx, hy, yaw = box
    c, s = math.cos(-yaw), math.sin(-yaw)
    ox, oy = o[0] - cx, o[1] - cy
    ox, oy = c * ox - s * oy, s * ox + c * oy
    dx, dy = c * d[0] - s * d[1], s * d[0] + c * d[1]
    tmin, tmax = -1e9, 1e9
    for p, q, h in ((ox, dx, hx), (oy, dy, hy)):
        if abs(q) < 1e-12:
            if abs(p) > h:
                return float('inf')
            continue
        t1, t2 = (-h - p) / q, (h - p) / q
        tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
    if tmax < max(tmin, 0.0) or tmin <= 0.0:
        return float('inf')
    return tmin


def scan(field, pose, boxes, rng):
    ang = np.linspace(-math.radians(110), math.radians(110), 249)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    o = (pose[0] + c * LIDAR[0], pose[1] + s * LIDAR[0])
    r = np.empty(len(ang))
    for k, a in enumerate(ang):
        d = (math.cos(pose[2] + a), math.sin(pose[2] + a))
        v = rl.ray_clearance(field.free, field.resolution, field.origin, o, d, 8.0)
        v = float('inf') if v <= 0 else v
        for b in boxes:
            v = min(v, ray_box(o, d, b))
        r[k] = v
    r = r + rng.normal(0.0, 0.03, len(r))
    r[rng.random(len(r)) < 0.14] = float('inf')
    return r, ang


def trials(pxy, phd, n, seed, clutter):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = int(rng.integers(len(pxy)))
        lat = float(rng.uniform(-0.3, 0.3))
        p = at(pxy, phd, i, lat, float(rng.uniform(-0.25, 0.25)))
        boxes = []
        if clutter:
            q = at(pxy, phd, (i + int(rng.integers(-8, 9))) % len(pxy),
                   -math.copysign(0.32, lat if lat else 1.0), 0.0)
            boxes.append((q[0], q[1], 0.185, 0.155, q[2]))
            for _k in range(2):
                q = at(pxy, phd, (i + int(rng.integers(20, 60))) % len(pxy),
                       float(rng.uniform(-0.25, 0.25)), 0.0)
                boxes.append((q[0], q[1], 0.12, 0.12, float(rng.uniform(0, 3.14))))
        out.append((p, boxes))
    return out


def score(field, pxy, phd, cfg, inside, cases, seed):
    rng = np.random.default_rng(seed)
    good = wrong = 0
    for p, boxes in cases:
        r, a = scan(field, p, boxes, rng)
        o = rz.search(field, pxy, phd, r, a, LIDAR, cfg, inside)
        if not o['ok']:
            continue
        e = math.hypot(o['pose'][0] - p[0], o['pose'][1] - p[1])
        if e > 0.3 or abs(rl.wrap(o['pose'][2] - p[2])) > 0.15:
            wrong += 1
        else:
            good += 1
    return good, wrong


def main():
    with open(os.path.join(REAL, 'config', 'robot.yaml')) as fh:
        shipped = yaml.safe_load(fh)['race']['localization']['search']
    check('robot.yaml selects the v2 search', shipped.get('mode') == 'v2')
    with open(os.path.join(REAL, 'config', 'default_LIMO1.yaml')) as fh:
        limo1 = yaml.safe_load(fh)['race']['localization']['search']
    check('default_LIMO1.yaml selects the v2 search', limo1.get('mode') == 'v2')
    field, pxy, phd = world()
    v2 = rz.config(shipped)
    legacy = dict(v2)
    legacy['mode'] = 'legacy'
    inside = rz.inside_field(field, v2['cap_m'])
    cases = trials(pxy, phd, 20, 301, False) + trials(pxy, phd, 20, 302, True)
    lg, lw = score(field, pxy, phd, legacy, inside, cases, 7)
    vg, vw = score(field, pxy, phd, v2, inside, cases, 7)
    print('   legacy: %d right, %d wrong of %d    v2: %d right, %d wrong'
          % (lg, lw, len(cases), vg, vw))
    check('v2 accepts no wrong pose', vw == 0, '(%d wrong)' % vw)
    check('v2 accepts clearly more placements than legacy', vg >= lg + 5,
          '(%d vs %d)' % (vg, lg))
    r = np.full(249, float('inf'))
    a = np.linspace(-1.9, 1.9, 249)
    o = rz.search(field, pxy, phd, r, a, LIDAR, v2, inside)
    check('an empty scan is still refused', (not o['ok']) and o['pose'] is None)
    print('')
    if FAILS:
        print('%d FAILURES: %s' % (len(FAILS), ', '.join(FAILS)))
        return 1
    print('all checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
