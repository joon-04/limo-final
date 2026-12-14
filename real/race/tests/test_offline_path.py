#!/usr/bin/env python3
"""Exam path computed in advance (2026-12-14): reinstalling the same map keeps it,
a different map retires it, and the automatic start faces the requested way."""
import math
import os
import shutil
import sys
import tempfile

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
RACE = os.path.dirname(HERE)
sys.path.insert(0, RACE)
sys.path.insert(0, os.path.join(RACE, 'tools'))
import exam_map
import offline_path
import racelib as rl

FAILS = []


def check(name, ok, detail=''):
    print('%-64s %s %s' % (name, 'ok' if ok else 'FAIL', detail))
    if not ok:
        FAILS.append(name)


def write_map(folder, name, gap=False):
    res, w, h = 0.025, 180, 150
    img = np.full((h, w), 205, np.uint8)
    img[12:h - 12, 12:w - 12] = 254
    img[10:12, 10:w - 10] = img[h - 12:h - 10, 10:w - 10] = 0
    img[10:h - 10, 10:12] = img[10:h - 10, w - 12:w - 10] = 0
    img[h // 2 - 1:h // 2 + 2, 50:w - 50] = 0
    if gap:
        img[h // 2 - 1:h // 2 + 2, 88:96] = 254
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, name + '.pgm'), 'wb') as fh:
        fh.write(b'P5\n%d %d\n255\n' % (w, h) + img.tobytes())
    with open(os.path.join(folder, name + '.yaml'), 'w') as fh:
        yaml.safe_dump({'image': name + '.pgm', 'resolution': res, 'origin': [-2.25, -1.875, 0.0],
                        'negate': 0, 'occupied_thresh': 0.65, 'free_thresh': 0.196}, fh)


def main():
    tmp = tempfile.mkdtemp()
    try:
        src, dest = os.path.join(tmp, 'src'), os.path.join(tmp, 'exam')
        write_map(src, 'p1g')
        exam_map.copy_map(src, dest)
        for name in exam_map.STALE:
            with open(os.path.join(dest, name), 'w') as fh:
                fh.write('precomputed')
        before = open(os.path.join(dest, 'map.yaml')).read()
        real_ready = exam_map.path_ready
        exam_map.path_ready = lambda d: True          # a valid PASS for this map
        done = exam_map.copy_map(src, dest)
        exam_map.path_ready = real_ready
        check('the same map again is reported unchanged', done.get('unchanged') is True)
        check('  and a PASS path for it stays', all(
            os.path.exists(os.path.join(dest, n)) for n in exam_map.STALE))
        check('  and map.yaml keeps its bytes', open(os.path.join(dest, 'map.yaml')).read() == before)
        check('path_ready reports a file that is not a PASS', isinstance(exam_map.path_ready(dest), str))
        done = exam_map.copy_map(src, dest)
        check('the same map with a path that is NOT a PASS retires it (review 12-14)',
              bool(done.get('stale')) and not os.path.exists(os.path.join(dest, 'global_path.npz')))
        check('path_ready is None when there is no path', exam_map.path_ready(dest) is None)
        for name in exam_map.STALE:
            with open(os.path.join(dest, name), 'w') as fh:
                fh.write('precomputed')
        src2 = os.path.join(tmp, 'src2')
        write_map(src2, 'p1g', gap=True)
        done = exam_map.copy_map(src2, dest)
        check('a different map retires the old path', bool(done.get('stale'))
              and not os.path.exists(os.path.join(dest, 'global_path.npz')))

        old = offline_path.MAP_DIR
        offline_path.MAP_DIR = os.path.join(tmp, 'auto')
        exam_map.copy_map(src, offline_path.MAP_DIR)
        for d in ('ccw', 'cw'):
            x, y, yaw = offline_path.auto_start(d)
            free, _, res, origin, _ = rl.load_map(os.path.join(offline_path.MAP_DIR, 'map.yaml'))
            field = rl.WallField(free, res, origin, max_dist=4.0)
            cross = x * math.sin(yaw) - y * math.cos(yaw)   # r x heading, centre ~ (0, 0)
            want = cross > 0 if d == 'ccw' else cross < 0   # +: counter-clockwise
            check('auto start is on the track and faces %s' % d, field.is_free(x, y) and want,
                  '(%.2f, %.2f, %.2f)' % (x, y, yaw))
        offline_path.MAP_DIR = old
        th = np.linspace(0, 2 * math.pi, 50, endpoint=False)
        ring = np.stack([np.cos(th), np.sin(th)], 1)
        check('loop_direction: counter-clockwise ring', offline_path.loop_direction(ring) == 'ccw')
        check('loop_direction: clockwise ring', offline_path.loop_direction(ring[::-1]) == 'cw')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('')
    if FAILS:
        print('%d FAILURES: %s' % (len(FAILS), ', '.join(FAILS)))
        return 1
    print('all checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
