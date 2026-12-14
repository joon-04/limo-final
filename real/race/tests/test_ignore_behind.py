#!/usr/bin/env python3
"""Moving objects behind the car are not braked for (2026-12-14 exam notice: what
closes from behind is the other car's job; braking for it only invites a rear-end)."""
import math
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import obstacles as ob

FAILS = []


def check(name, ok, detail=''):
    print('%-66s %s %s' % (name, 'ok' if ok else 'FAIL', detail))
    if not ok:
        FAILS.append(name)


class T:
    def __init__(self, i, x, y, vx=0.5, vy=0.0, static=False, hint=False):
        self.id, self._p, self._v = i, (x, y), (vx, vy)
        self.static, self.motion_hint, self.confirmed = static, hint, True

    def pos(self):
        return np.array(self._p)

    def vel(self):
        return np.array(self._v)

    def radius(self):
        return 0.18


def main():
    L = 0.322
    pose = (1.0, 2.0, 0.0)
    tracks = [T(1, 0.5, 2.0),            # 0.50 m behind centre -> behind
              T(2, 0.80, 2.0),           # 0.20 m behind centre, overlaps our rear -> kept
              T(3, 1.6, 2.0),            # ahead -> kept
              T(4, 0.7, 2.3),            # behind-left, 0.3 m off our centreline -> kept
              T(7, 0.5, 2.33, vx=1.2, vy=-0.35),  # review case: behind-left, cutting in -> kept
              T(8, 0.4, 2.08, vx=1.0),            # directly behind, inside our lane -> ignored
              T(5, 0.2, 2.0, static=True),            # static behind -> not a moving track
              T(6, 0.2, 2.0, static=True, hint=True)]  # static with motion hint -> behind
    got = ob.behind_ids(tracks, pose, L, 0.05)
    check('a track 0.5 m behind the centre is ignored', 1 in got)
    check('a track overlapping the rear bumper is kept', 2 not in got)
    check('a track ahead is kept', 3 not in got)
    check('a track behind but 0.3 m to the side is kept (may pass or cut in)', 4 not in got)
    check('the review case (0.5 m behind, 0.33 m left, cutting in) is kept', 7 not in got)
    check('a track directly behind in our lane is ignored', 8 in got)
    check('a static track is left to the static logic', 5 not in got)
    check('a static track with a motion hint behind is ignored', 6 in got)
    turned = ob.behind_ids(tracks, (1.0, 2.0, math.pi), L, 0.05)
    check('heading matters: facing the other way, the ahead one is behind',
          3 in turned and 1 not in turned)
    check('margin < 0 disables the filter', ob.behind_ids(tracks, pose, L, -1.0) == set())
    check('no pose, nothing ignored', ob.behind_ids(tracks, None, L, 0.05) == set())

    # The review case: our car steers left while the rival cuts in from behind-left.
    # It must stay in the dynamic check, which must still refuse that trajectory.
    objs7 = np.array([(0.5, 2.33, 1.2, -0.35, 0.18, 0.5, 2.33)])
    traj_left = [(t, 1.0 + 0.6 * t, 2.0 + 0.25 * t, 0.4) for t in np.arange(0.0, 2.01, 0.1)]
    ok7 = ob.moving_trajectory_safety(traj_left, objs7, L, 0.22, 0.18)[0]
    check('  and the dynamic check still refuses steering into it', not ok7)
    # A rival closing from behind at 0.9 m/s while we drive 0.5 m/s: the full
    # dynamic check says stop; after the filter there is nothing to check.
    objs = np.array([(0.45, 2.0, 0.9, 0.0, 0.18, 0.45, 2.0)])
    traj = [(t, 1.0 + 0.5 * t, 2.0, 0.0) for t in np.arange(0.0, 2.01, 0.1)]
    ok, clear = ob.moving_trajectory_safety(traj, objs, L, 0.22, 0.18)[:2]
    check('without the filter a rival from behind fails the dynamic check', not ok,
          '(clearance %.2f m)' % clear)

    # Review 2 (12-14): 0.55 m behind, 0.25 m left, cutting in.  Inside the 0.26 m
    # lane, so the filter (if on) would drop it - which is why it ships off.
    cut = [T(9, 0.45, 2.25, vx=1.2, vy=-0.4)]
    check('review 2: with the filter on, the 0.25 m cut-in is dropped (known limit)',
          9 in ob.behind_ids(cut, pose, L, 0.05))
    check('review 2: with the shipped setting (-1) nothing is dropped',
          ob.behind_ids(cut, pose, L, -1.0) == set())
    here = os.path.dirname(os.path.dirname(HERE))
    for name in ('robot.yaml', 'default_LIMO1.yaml'):
        with open(os.path.join(here, 'config', name)) as fh:
            dyn = yaml.safe_load(fh)['race']['obs2']['dynamic']
        check('%s keeps the rear filter off (ignore_behind_m < 0)' % name,
              float(dyn.get('ignore_behind_m', 0.05)) < 0)
        check('%s sets ignore_behind_side_m' % name,
              float(dyn.get('ignore_behind_side_m', -9)) == 0.15)
    print('')
    if FAILS:
        print('%d FAILURES: %s' % (len(FAILS), ', '.join(FAILS)))
        return 1
    print('all checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
