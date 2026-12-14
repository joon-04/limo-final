#!/usr/bin/env python3
"""12-14: the rejoin target is reached nearly parallel to the path when it can be."""
import math
from pathlib import Path
import sys
import types
import unittest

import numpy as np

RACE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RACE), str(RACE / 'tests')]
import race_node_real as rn
from test_safety import circle_path, make_checker


def arrive_err(n, pose, i):
    x = n.path_xy[i, 0]
    y = n.path_xy[i, 1]
    dx, dy = x - pose[0], y - pose[1]
    along = dx * math.cos(pose[2]) + dy * math.sin(pose[2])
    ly = -dx * math.sin(pose[2]) + dy * math.cos(pose[2])
    a = pose[2] + 2.0 * math.atan2(ly, along) - n.path_heading[i]
    return abs(math.atan2(math.sin(a), math.cos(a)))


class RejoinArrivesAlongThePath(unittest.TestCase):
    def node(self, arrive_max):
        path = circle_path()
        ch = make_checker(path)
        n = types.SimpleNamespace(
            checker=ch, planner=types.SimpleNamespace(mean_ds=float(path['path_ds'][0])),
            rejoin_search_m=3.0, rejoin_budget_s=5.0, rejoin_cursor=1,
            rejoin_blocked_since=None, wall_creep_after_s=0.0, body_wall_clr=1.0,
            rejoin_margin=0.03, rejoin_obs_margin=0.10, nearest_idx=0, n_path=len(path['path_xy']),
            path_xy=path['path_xy'], path_normals=path['path_normals'],
            path_heading=path['path_heading'], body_len=0.322, body_wid=0.22,
            field=ch.field, kappa_max=2.0, rejoin_speed=0.3, v_meas=0.3, kappa_prev=0.0,
            rejoin_horizon=12.0, rejoin_dt=0.05, recovery_dynamic=(), plan_age_now=0.0,
            body_obs_clr=float('inf'), dynguard=None, cfg={}, rejoin_arrive_max=arrive_max,
            wall_creep_events=0, log=lambda *a: None)
        # Car 0.3 m outside the path at index 0, heading along the path.
        p = path['path_xy'][0] + path['path_normals'][0] * 0.3
        pose = (float(p[0]), float(p[1]), float(path['path_heading'][0]))
        return n, pose

    def test_off_keeps_the_old_nearest_target(self):
        n, pose = self.node(0.0)
        best = rn.RaceNodeReal.rejoin_pick_target(n, pose, 0.3)
        self.assertIsNotNone(best)
        self.assertGreater(arrive_err(n, pose, best[0]), 0.35)

    def test_on_picks_a_target_reached_within_the_limit(self):
        n, pose = self.node(0.35)
        old = rn.RaceNodeReal.rejoin_pick_target(self.node(0.0)[0], pose, 0.3)
        best = rn.RaceNodeReal.rejoin_pick_target(n, pose, 0.3)
        self.assertIsNotNone(best)
        self.assertLessEqual(arrive_err(n, pose, best[0]), 0.35 + 1e-9)
        self.assertGreater(best[0], old[0])
        self.assertGreater(n.rejoin_why.get('arrive_heading', 0), 0)

    def test_a_steep_target_is_still_used_when_nothing_lines_up(self):
        n, pose = self.node(1e-6)
        best = rn.RaceNodeReal.rejoin_pick_target(n, pose, 0.3)
        self.assertIsNotNone(best)


if __name__ == '__main__':
    unittest.main()
