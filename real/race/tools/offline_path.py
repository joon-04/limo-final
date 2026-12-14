#!/usr/bin/env python3
"""Build the exam path on a laptop, before exam day (2026-12-14).

    python3 real/race/tools/offline_path.py <맵폴더|맵.yaml> --dir ccw [--model PRO]
                                             [--start X Y YAW] [--fast]

1. installs the map as real/race/maps/exam (same as `mc`),
2. picks a start on the track if --start is not given: the corridor point farthest
   from every wall, facing counter-clockwise (--dir ccw) or clockwise (--dir cw)
   around the inner wall,
3. runs precompute_real.py --official-start on it (no ROS, no RViz needed),
4. writes real/race/maps/exam/offline_preview.png.

Carry the whole real/race/maps/exam folder to the robot (USB, or git add -f) and do
not install a different map there: `rr` then finds global_path.npz, skips the RViz
step and drives with it.  Installing the same map again (sp/mc) keeps it.

The start only orients the loop and seeds AMCL if the laser search fails; the car
may start anywhere on the track on exam day (place it, then rv/pose as usual).
Direction matters: --dir must match the direction the race is driven."""
import argparse
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RACE = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(RACE))
sys.path.insert(0, RACE)
sys.path.insert(0, HERE)
import exam_map
import official_map as om
import racelib as rl

MAP_DIR = os.path.join(RACE, 'maps', 'exam')


def auto_start(direction, body_area=0.322 * 0.220):
    free, occ, res, origin, _ = rl.load_map(os.path.join(MAP_DIR, 'map.yaml'))
    field = rl.WallField(free, res, origin, max_dist=4.0)
    cfree, inner, _ = om._centre_topology(field, occ, body_area)
    clear = rl.WallField(cfree, res, origin, max_dist=4.0).clear.copy()
    clear[~cfree] = -1.0
    row, col = np.unravel_index(int(np.argmax(clear)), clear.shape)
    x, y = rl.pixel_to_world(col, row, free.shape[0], res, origin)
    rows, cols = np.nonzero(inner)
    cx, cy = rl.pixel_to_world(cols.mean(), rows.mean(), free.shape[0], res, origin)
    radial = math.atan2(y - cy, x - cx)
    yaw = radial + (math.pi / 2 if direction == 'ccw' else -math.pi / 2)
    return float(x), float(y), float(math.atan2(math.sin(yaw), math.cos(yaw)))


def preview(path_png):
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print('(Pillow 가 없어 미리보기 PNG 는 건너뛴다)')
        return
    free, occ, res, origin, _ = rl.load_map(os.path.join(MAP_DIR, 'map.yaml'))
    img = np.full(free.shape + (3,), 180, np.uint8)
    img[free] = 250
    img[occ] = 30
    k = 3
    im = Image.fromarray(img).resize((free.shape[1] * k, free.shape[0] * k), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    p = np.load(os.path.join(MAP_DIR, 'global_path.npz'))['path_xy']
    c, r = rl.world_to_pixel(p[:, 0], p[:, 1], free.shape[0], res, origin)
    pts = list(zip(c * k, r * k))
    dr.line(pts + [pts[0]], fill=(220, 30, 30), width=3)
    x0, y0 = pts[0]
    x1, y1 = pts[min(8, len(pts) - 1)]
    dr.ellipse([x0 - 8, y0 - 8, x0 + 8, y0 + 8], outline=(30, 120, 220), width=3)
    dr.line([x0, y0, x0 + 4 * (x1 - x0), y0 + 4 * (y1 - y0)], fill=(30, 120, 220), width=4)
    im.save(path_png)
    print('미리보기: %s (빨간 선 = 경로, 파란 원과 선 = 출발점과 진행 방향)' % path_png)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('src', help='맵 폴더 또는 맵 YAML (PGM 이 같은 폴더에 있어야 한다)')
    ap.add_argument('--dir', choices=['ccw', 'cw'], required=True,
                    help='주행 방향: ccw = 반시계, cw = 시계 (맵 그림 기준, 위가 +y)')
    ap.add_argument('--model', default='PRO', choices=['PRO', 'LIMO1'])
    ap.add_argument('--start', nargs=3, type=float, metavar=('X', 'Y', 'YAW'))
    ap.add_argument('--fast', action='store_true')
    args = ap.parse_args(argv)

    done = exam_map.copy_map(args.src, MAP_DIR)
    print('맵 설치: %s -> %s' % (done['yaml_in'], done['yaml_out']))
    if done.get('stale'):
        print('이전 경로 파일 -> %s' % done['stale'])
    if args.start:
        start = tuple(args.start)
    else:
        try:
            start = auto_start(args.dir)
        except ValueError as exc:
            print('PATH BUILD REFUSED: %s' % exc)
            return 1
    print('출발점 x=%.3f y=%.3f yaw=%.3f rad (%s)' % (start + (args.dir,)))
    cmd = [sys.executable, os.path.join(RACE, 'precompute_real.py'), '--model', args.model,
           '--map-name', 'exam', '--official-start', '%.4f' % start[0], '%.4f' % start[1],
           '%.4f' % start[2]] + (['--fast'] if args.fast else [])
    rc = subprocess.call(cmd, cwd=REPO)
    if rc != 0 or not os.path.isfile(os.path.join(MAP_DIR, 'global_path.npz')):
        print('경로 계산 실패 (rc=%d) — 위 PATH BUILD 줄을 본다' % rc)
        return rc or 1
    preview(os.path.join(MAP_DIR, 'offline_preview.png'))
    print('완료. 로봇으로 real/race/maps/exam 폴더 전체를 옮긴다 (map.yaml, map.pgm, '
          'start_pose.yaml, .path_session.json, global_path.npz)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
