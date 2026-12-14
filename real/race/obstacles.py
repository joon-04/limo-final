#!/usr/bin/env python3
import math
from bisect import bisect_left
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import racelib as rl
import scan_align_cpp as sac


class ScanAligner:
    def __init__(self, field, cfg):
        self.field = field
        a = cfg or {}
        self.enable = bool(a.get('enable', True))
        self.trans_range = float(a.get('trans_range_m', 0.15))
        self.rot_range = float(a.get('rot_range_rad', 0.0873))
        self.coarse_trans = float(a.get('coarse_trans_m', 0.05))
        self.coarse_rot = float(a.get('coarse_rot_rad', 0.0291))
        self.fine_steps = int(a.get('fine_steps', 3))
        self.wall_band = float(a.get('wall_band_m', 0.30))
        self.min_points = int(a.get('min_points', 40))
        self.max_points = int(a.get('max_points', 200))
        self.quality_floor = float(a.get('quality_floor', 0.25))
        self.inside = rl.edt_m(~field.free, field.resolution,
                               max(2.0 * self.wall_band, 0.4))
        self.cpp = bool(float(a.get('cpp', 0)))
        self.cpp_backend, self.cpp_error = ('python', None)
        self.cpp_clear = None
        self.cpp_inside = None
        if self.cpp:
            self.cpp_backend, self.cpp_error = sac.status()
            if self.cpp_backend == 'cpp':
                self.cpp_clear = np.ascontiguousarray(field.clear, dtype=np.float64)
                self.cpp_inside = np.ascontiguousarray(self.inside, dtype=np.float64)
        self.last = {'dx': 0.0, 'dy': 0.0, 'dyaw': 0.0, 'quality': 0.0,
                     'points': 0, 'applied': False, 'backend': self.cpp_backend}

    def _boundary_abs(self, x, y):
        h = self.field.shape[0]
        px, py = rl.world_to_pixel(np.asarray(x), np.asarray(y), h,
                                   self.field.resolution, self.field.origin)
        out = self.field.clearance(x, y) - rl.sample_field(self.inside, px, py)
        return np.abs(out)

    def _cost(self, pts, dx, dy, dyaw, cx, cy):
        c, s = math.cos(dyaw), math.sin(dyaw)
        rx = cx + c * (pts[:, 0] - cx) - s * (pts[:, 1] - cy) + dx
        ry = cy + s * (pts[:, 0] - cx) + c * (pts[:, 1] - cy) + dy
        return float(np.mean(np.minimum(self._boundary_abs(rx, ry), self.wall_band)))

    def search(self, sel, cx, cy):
        if self.cpp_backend == 'cpp':
            res = sac.search(sel, cx, cy, self.cpp_clear, self.cpp_inside,
                             self.field.resolution, self.field.origin, self.wall_band,
                             self.trans_range, self.rot_range, self.coarse_trans,
                             self.coarse_rot, self.fine_steps)
            if res is not None:
                dx, dy, dyaw, cost, base = res
                return cost, dx, dy, dyaw, base, 'cpp'
            self.cpp_backend, self.cpp_error = 'python', 'call returned no result'
        cost, dx, dy, dyaw, base = self.search_py(sel, cx, cy)
        return cost, dx, dy, dyaw, base, 'python'

    def search_py(self, sel, cx, cy):
        best = (self._cost(sel, 0.0, 0.0, 0.0, cx, cy), 0.0, 0.0, 0.0)
        base = best[0]
        tr, rr = self.trans_range, self.rot_range
        st, sr = self.coarse_trans, self.coarse_rot
        for _ in range(self.fine_steps):
            txs = np.arange(-tr, tr + 1e-9, st)
            tys = np.arange(-tr, tr + 1e-9, st)
            trs = np.arange(-rr, rr + 1e-9, sr) if sr > 0 else np.array([0.0])
            c0 = best
            for dyaw in trs:
                for dx in txs:
                    for dy in tys:
                        ddx, ddy, ddr = c0[1] + dx, c0[2] + dy, c0[3] + dyaw
                        if abs(ddx) > self.trans_range or abs(ddy) > self.trans_range:
                            continue
                        if abs(ddr) > self.rot_range:
                            continue
                        c = self._cost(sel, ddx, ddy, ddr, cx, cy)
                        if c < best[0]:
                            best = (c, ddx, ddy, ddr)
            tr, st = st, st * 0.5
            rr, sr = sr, sr * 0.5
            if st < 0.004:
                break
        return best[0], best[1], best[2], best[3], base

    def align(self, pts, origin_xy):
        n = len(pts)
        self.last = {'dx': 0.0, 'dy': 0.0, 'dyaw': 0.0, 'quality': 0.0,
                     'points': 0, 'applied': False, 'backend': self.cpp_backend}
        if not self.enable or n < self.min_points:
            return 0.0, 0.0, 0.0, 0.0
        clr0 = self._boundary_abs(pts[:, 0], pts[:, 1])
        wall = np.where(clr0 < self.wall_band)[0]
        if len(wall) < self.min_points:
            return 0.0, 0.0, 0.0, 0.0
        if len(wall) > self.max_points:
            wall = wall[np.linspace(0, len(wall) - 1, self.max_points).astype(int)]
        sel = pts[wall]
        cx, cy = float(origin_xy[0]), float(origin_xy[1])
        cost, dx, dy, dyaw, base, backend = self.search(sel, cx, cy)
        quality = 0.0 if base <= 1e-9 else max(0.0, 1.0 - cost / base)
        applied = quality >= self.quality_floor
        self.last = {'dx': dx, 'dy': dy, 'dyaw': dyaw, 'quality': quality,
                     'points': int(len(sel)), 'applied': bool(applied),
                     'cost': cost, 'cost0': base, 'backend': backend}
        if not applied:
            return 0.0, 0.0, 0.0, quality
        return dx, dy, dyaw, quality


def apply_correction(pts, dx, dy, dyaw, cx, cy):
    if dx == 0.0 and dy == 0.0 and dyaw == 0.0:
        return pts
    c, s = math.cos(dyaw), math.sin(dyaw)
    rx = cx + c * (pts[:, 0] - cx) - s * (pts[:, 1] - cy) + dx
    ry = cy + s * (pts[:, 0] - cx) + c * (pts[:, 1] - cy) + dy
    return np.stack([rx, ry], axis=1)


def wall_threshold(dist, base_m, yaw_sigma_rad, extra_m=0.0, cap_m=1.0):
    return np.minimum(base_m + np.asarray(dist) * math.tan(max(yaw_sigma_rad, 0.0)) + extra_m,
                      cap_m)


def detect_range(v, cfg, v_max):
    c = cfg or {}
    stop = float(v) ** 2 / (2.0 * max(float(c.get('decel_mps2', 1.2)), 1e-3))
    return float(min(max(stop + float(c.get('entry_m', 2.0)) + float(c.get('pad_m', 0.6)),
                         float(c.get('min_m', 1.5))),
                     float(c.get('max_m', 4.0))))


def cluster_points(pts, cell_m, link_cells=1, min_points=2):
    if len(pts) == 0:
        return []
    keys = np.round(np.asarray(pts, dtype=np.float64) / cell_m).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    lookup = {(int(a), int(b)): i for i, (a, b) in enumerate(uniq)}
    parent = list(range(len(uniq)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for i, (a, b) in enumerate(uniq):
        for da in range(-link_cells, link_cells + 1):
            for db in range(-link_cells, link_cells + 1):
                if da == 0 and db == 0:
                    continue
                j = lookup.get((int(a) + da, int(b) + db))
                if j is not None:
                    union(i, j)
    groups = {}
    for i in range(len(uniq)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for members in groups.values():
        mask = np.isin(inv, members)
        p = np.asarray(pts)[mask]
        if len(p) < min_points:
            continue
        out.append({
            'points': p,
            'centre': np.array([p[:, 0].mean(), p[:, 1].mean()]),
            'lo': np.array([p[:, 0].min(), p[:, 1].min()]),
            'hi': np.array([p[:, 0].max(), p[:, 1].max()]),
            'n': int(len(p)),
        })
    out.sort(key=lambda c: -c['n'])
    return out


class Track:
    _next_id = 1

    def __init__(self, cluster, t, cfg):
        self.id = Track._next_id
        Track._next_id += 1
        self.x = np.array([cluster['centre'][0], cluster['centre'][1], 0.0, 0.0])
        q = float(cfg.get('init_pos_var', 0.02))
        self.P = np.diag([q, q, float(cfg.get('init_vel_var', 0.25)),
                          float(cfg.get('init_vel_var', 0.25))])
        self.size = cluster['hi'] - cluster['lo']
        self.n_points = cluster['n']
        self.t_first = t
        self.t_last = t
        self.hits = 1
        self.misses = 0
        self.confirmed = False
        self.static = True
        self.slow_since = t
        self.speed = 0.0
        self.kind = 'unknown'
        self.origin = np.array([cluster['centre'][0], cluster['centre'][1]])
        self.displacement = 0.0
        self.free_hits = 0
        self.fast_hits = 0
        self.motion_hint = False

    def predict(self, dt, cfg):
        F = np.array([[1.0, 0.0, dt, 0.0],
                      [0.0, 1.0, 0.0, dt],
                      [0.0, 0.0, 1.0, 0.0],
                      [0.0, 0.0, 0.0, 1.0]])
        a = float(cfg.get('accel_sigma', 0.8))
        q = a * a
        dt2 = dt * dt
        Q = q * np.array([[dt2 * dt2 / 4.0, 0.0, dt2 * dt / 2.0, 0.0],
                          [0.0, dt2 * dt2 / 4.0, 0.0, dt2 * dt / 2.0],
                          [dt2 * dt / 2.0, 0.0, dt2, 0.0],
                          [0.0, dt2 * dt / 2.0, 0.0, dt2]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, cluster, t, cfg):
        z = np.asarray(cluster['centre'], dtype=np.float64)
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        r = float(cfg.get('meas_sigma', 0.06)) ** 2
        R = np.diag([r, r])
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P
        self.size = np.maximum(0.7 * self.size, cluster['hi'] - cluster['lo'])
        self.n_points = cluster['n']
        self.t_last = t
        self.hits += 1
        self.misses = 0
        self.speed = float(math.hypot(self.x[2], self.x[3]))
        if self.hits >= int(cfg.get('confirm_hits', 3)):
            self.confirmed = True
        self.displacement = float(math.hypot(self.x[0] - self.origin[0],
                                             self.x[1] - self.origin[1]))
        moving = (self.speed >= float(cfg.get('dynamic_speed', 0.1))
                  and self.displacement > float(cfg.get('static_disp_max_m', 0.30)))
        self.fast_hits = self.fast_hits+1 if self.speed>=float(cfg.get('dynamic_speed',.1)) else 0
        # A confirmed crossing can hit the car before travelling the 0.30 m
        # classification threshold. Keep its static occupancy, but also include
        # sustained velocity in the safety prediction during classification.
        self.motion_hint = bool(self.confirmed and self.hits>=int(cfg.get('dynamic_hits',4))
                                and self.fast_hits>=2)
        if moving:
            self.slow_since = None
            if self.hits >= int(cfg.get('dynamic_hits', 4)):
                self.static = False
        else:
            if self.slow_since is None:
                self.slow_since = t
            if t - self.slow_since >= float(cfg.get('static_hold_s', 0.6)):
                self.static = True
        big = max(self.size[0], self.size[1])
        if big >= float(cfg.get('rival_size_m', 0.55)):
            self.kind = 'rival-sized'
        elif big <= float(cfg.get('obstacle_size_max_m', 0.5)):
            self.kind = 'obstacle-sized'
        else:
            self.kind = 'unknown'

    def pos(self):
        return np.array([self.x[0], self.x[1]])

    def vel(self):
        return np.array([self.x[2], self.x[3]])

    def predict_at(self, dt):
        return self.pos() + self.vel() * dt

    def radius(self):
        return 0.5 * float(math.hypot(self.size[0], self.size[1]))

    def as_dict(self):
        return {'id': self.id, 'displacement': self.displacement,
                'x': float(self.x[0]), 'y': float(self.x[1]),
                'vx': float(self.x[2]), 'vy': float(self.x[3]),
                'speed': self.speed, 'static': bool(self.static),
                'confirmed': bool(self.confirmed), 'hits': self.hits,
                'size': [float(self.size[0]), float(self.size[1])],
                'kind': self.kind, 'misses': self.misses, 'motion_hint': self.motion_hint,
                't_first': self.t_first, 't_last': self.t_last}


def _longest_gap(measured):
    gap = best = 0
    for ok in measured:
        gap = 0 if ok else gap + 1
        best = max(best, gap)
    return best


def _clear_scan_cone(laser_pose, angles, ranges, range_min, range_max, x, y,
                     radius, gap_max=2):
    dx, dy = x - laser_pose[0], y - laser_pose[1]
    distance = math.hypot(dx, dy)
    bearing = math.atan2(dy, dx) - laser_pose[2]
    delta = np.arctan2(np.sin(angles - bearing), np.cos(angles - bearing))
    half_angle = math.atan2(radius, max(distance, 1e-3))
    cone = np.abs(delta) <= half_angle
    if int(cone.sum()) < 3:
        return False
    rr = ranges[cone]
    covered = delta[cone]
    measured = np.isfinite(rr) & (rr > range_min) & (rr < range_max)
    if int(measured.sum()) < 3 or _longest_gap(measured) > gap_max:
        return False
    covered = covered[measured]
    step = float(np.max(np.abs(np.diff(angles))))
    if covered.min() > -half_angle + step or covered.max() < half_angle - step:
        return False
    return float(rr[measured].min()) > distance + radius


class MappedObstacles:
    def __init__(self, boxes, resolution):
        self.boxes = [(x, y, sx / 2, sy / 2) for x, y, sx, sy in boxes]
        self.points = [box_outline(x, y, sx, sy, n=4) for x, y, sx, sy in boxes]
        self.free_scans = [0] * len(self.boxes)
        self.hit_padding = resolution / 2
        self.near_padding = resolution * 1.5
        self.near_hits = [np.empty((0, 2)) for _ in self.boxes]

    def update(self, laser_pose, angles, ranges, range_min, range_max, returns,
               *, padding, max_distance, obstacle_returns=None, gap_max=2):
        if obstacle_returns is None:
            obstacle_returns = returns[:0]
        active = []
        for i, (x, y, hx, hy) in enumerate(self.boxes):
            radius = math.hypot(hx, hy)
            if math.hypot(x - laser_pose[0], y - laser_pose[1]) > max_distance + radius:
                if self.free_scans[i] < 2:
                    self.free_scans[i] = 0
                continue
            hit = ((np.abs(returns[:, 0] - x) <= hx + self.hit_padding)
                   & (np.abs(returns[:, 1] - y) <= hy + self.hit_padding)).any()
            nearby = obstacle_returns[(np.abs(obstacle_returns[:, 0] - x) <= hx + self.near_padding)
                                      & (np.abs(obstacle_returns[:, 1] - y) <= hy + self.near_padding)]
            if len(nearby):
                self.near_hits[i] = nearby
            if hit or len(nearby):
                self.free_scans[i] = 0
            elif self.free_scans[i] < 2:
                extent = self.near_hits[i]
                if len(extent):
                    radius = max(radius, float(np.linalg.norm(extent - [x, y], axis=1).max()))
                free = _clear_scan_cone(laser_pose, angles, ranges, range_min, range_max,
                                        x, y, radius + padding, gap_max)
                self.free_scans[i] = self.free_scans[i] + 1 if free else 0
            if self.free_scans[i] < 2:
                active.append(self.points[i])
                active.append(self.near_hits[i])
            else:
                self.near_hits[i] = returns[:0].copy()
        return np.vstack(active) if active else np.empty((0, 2))


class Tracker:
    def __init__(self, cfg):
        self.cfg = cfg or {}
        self.tracks = []
        self.t_last = None
        self.dropped_remembered = 0

    def step(self, clusters, t):
        dt = 0.1 if self.t_last is None else max(1e-3, t - self.t_last)
        self.t_last = t
        fixed = {tr.id: tr.x[:2].copy() for tr in self.tracks if tr.static}
        for tr in self.tracks:
            tr.predict(dt, self.cfg)
        gate = float(self.cfg.get('gate_m', 0.5))
        used = set()
        if self.tracks and clusters:
            cost = np.zeros((len(self.tracks), len(clusters)))
            for i, tr in enumerate(self.tracks):
                p = tr.pos()
                for j, c in enumerate(clusters):
                    cost[i, j] = math.hypot(c['centre'][0] - p[0], c['centre'][1] - p[1])
            order = np.dstack(np.unravel_index(np.argsort(cost, axis=None), cost.shape))[0]
            taken_t = set()
            for i, j in order:
                if cost[i, j] > gate:
                    break
                if i in taken_t or j in used:
                    continue
                self.tracks[i].update(clusters[j], t, self.cfg)
                taken_t.add(int(i))
                used.add(int(j))
        for j, c in enumerate(clusters):
            if j in used:
                continue
            self.tracks.append(Track(c, t, self.cfg))
        keep = []
        for tr in self.tracks:
            if tr.t_last < t - 1e-9:
                tr.misses += 1
                if tr.static and tr.id in fixed:
                    tr.x[:2] = fixed[tr.id]
                    if t-tr.t_last>.5:
                        tr.motion_hint=False
            age = t - tr.t_last
            limit = math.inf if tr.static else float(self.cfg.get('dynamic_forget_s', 0.8))
            if not tr.confirmed:
                limit = min(limit, float(self.cfg.get('tentative_forget_s', 0.5)))
            if age <= limit:
                keep.append(tr)
        self.tracks = self.cap_remembered(keep, t)
        return self.tracks

    def cap_remembered(self, tracks, t):
        cap = int(self.cfg.get('static_max_remembered', 0))
        if cap <= 0:
            return tracks
        hold = float(self.cfg.get('static_hold_s', 0.6))
        stale = [tr for tr in tracks
                 if tr.static and tr.confirmed and t - tr.t_last > hold]
        if len(stale) <= cap:
            return tracks
        drop = set(id(tr) for tr in sorted(stale, key=lambda tr: tr.t_last)[:len(stale) - cap])
        self.dropped_remembered += len(drop)
        return [tr for tr in tracks if id(tr) not in drop]

    def clear_visible_free(self, laser_pose, angles, ranges, range_min,
                           range_max, t, padding=0.2, confirmations=2):
        """Forget remembered boxes only after repeated full-cone free evidence.

        A nearer return, missing ray, occlusion or out-of-view track never counts
        as free. Freshly associated tracks are retained regardless of evidence.
        """
        ranges = np.asarray(ranges)
        angles = np.asarray(angles)
        keep = []
        removed = 0
        for tr in self.tracks:
            if not tr.static or tr.t_last >= t - 1e-9:
                tr.free_hits = 0
                keep.append(tr)
                continue
            free = _clear_scan_cone(laser_pose, angles, ranges, range_min, range_max,
                                    *tr.x[:2], tr.radius() + padding,
                                    int(self.cfg.get('free_gap_beams', 2)))
            tr.free_hits = tr.free_hits + 1 if free else 0
            if tr.free_hits >= confirmations:
                removed += 1
            else:
                keep.append(tr)
        self.tracks = keep
        return removed

    def confirmed_tracks(self):
        return [t for t in self.tracks if t.confirmed]

    def static_points(self, t, fresh_only_s=None):
        out = []
        for tr in self.tracks:
            if not tr.confirmed or not tr.static:
                continue
            if fresh_only_s is not None and (t - tr.t_last) > fresh_only_s:
                continue
            out.append(tr)
        return out


def footprint(x, y, yaw, length, width, n_side=5):
    hx, hy = 0.5 * length, 0.5 * width
    xs = np.linspace(-hx, hx, n_side)
    ys = np.linspace(-hy, hy, n_side)
    pts = []
    for a in xs:
        pts += [(a, -hy), (a, hy)]
    for b in ys:
        pts += [(-hx, b), (hx, b)]
    p = np.array(pts)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([x + c * p[:, 0] - s * p[:, 1],
                     y + s * p[:, 0] + c * p[:, 1]], axis=1)


def footprint_obstacle_distance(fp, obs_pts):
    if len(obs_pts) == 0:
        return float('inf')
    d = np.sqrt(((fp[:, None, :] - np.asarray(obs_pts)[None, :, :]) ** 2).sum(axis=2))
    return float(d.min())


def solid_body_obstacle_distance(pose, length, width, obs_pts):
    """Point clearance from the solid body, including its interior."""
    if not len(obs_pts):
        return float('inf')
    pts = np.asarray(obs_pts, dtype=float)
    if (not np.isfinite(pts).all() or not all(math.isfinite(v) for v in pose)
            or not math.isfinite(length) or not math.isfinite(width)
            or min(length, width) <= 0.):
        return -1.
    dx, dy = pts[:, 0] - pose[0], pts[:, 1] - pose[1]
    c, s = math.cos(pose[2]), math.sin(pose[2])
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    return float(np.hypot(np.maximum(np.abs(lx) - length / 2., 0.),
                         np.maximum(np.abs(ly) - width / 2., 0.)).min())


def box_outline(cx, cy, sx, sy, yaw=0.0, n=14):
    hx, hy = sx / 2.0, sy / 2.0
    pts = []
    for t in np.linspace(-hx, hx, n):
        pts += [(t, -hy), (t, hy)]
    for t in np.linspace(-hy, hy, n):
        pts += [(-hx, t), (hx, t)]
    p = np.array(pts)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([cx + c * p[:, 0] - s * p[:, 1],
                     cy + s * p[:, 0] + c * p[:, 1]], axis=1)


def footprint_box_distance(fp, cx, cy, sx, sy, yaw=0.0):
    c, s = math.cos(-yaw), math.sin(-yaw)
    lx = c * (fp[:, 0] - cx) - s * (fp[:, 1] - cy)
    ly = s * (fp[:, 0] - cx) + c * (fp[:, 1] - cy)
    dx = np.maximum(np.abs(lx) - sx / 2.0, 0.0)
    dy = np.maximum(np.abs(ly) - sy / 2.0, 0.0)
    d1 = float(np.sqrt(dx ** 2 + dy ** 2).min())
    bo = box_outline(cx, cy, sx, sy, yaw)
    d2 = float(np.sqrt(((bo[:, None, :] - fp[None, :, :]) ** 2).sum(axis=2)).min())
    inside = bool(np.any((np.abs(lx) <= sx / 2.0) & (np.abs(ly) <= sy / 2.0)))
    return 0.0 if inside else min(d1, d2)


class PathMotion:
    """Advance a tracked vehicle along the circuit instead of off its tangent.

    A constant-velocity extrapolation of a car that is driving the track leaves
    the corridor on every corner, which the guard then reads as a conflict and
    answers with a speed cap. Anything whose velocity is not aligned with the
    path keeps the straight-line prediction, so a box crossing the track is
    still judged the conservative way.
    """

    def __init__(self, path, along_cos=0.8, travel_min_m=0.3):
        self.xy = np.asarray(path['path_xy'], dtype=float)
        self.normals = np.asarray(path['path_normals'], dtype=float)
        self.heading = np.asarray(path['path_heading'], dtype=float)
        ds = np.asarray(path['path_ds'], dtype=float)
        self.s = np.concatenate([[0.0], np.cumsum(ds)])[:-1]
        self.total = float(ds.sum())
        self.n = len(self.xy)
        self.along_cos = float(along_cos)
        self.travel_min = float(travel_min_m)

    def __call__(self, objects, times):
        objects = np.asarray(objects, dtype=float)
        times = np.asarray(times, dtype=float)
        px = objects[None, :, 0] + times[:, None] * objects[None, :, 2]
        py = objects[None, :, 1] + times[:, None] * objects[None, :, 3]
        if not (np.isfinite(objects).all() and np.isfinite(times).all()):
            return px, py
        for j in range(objects.shape[0]):
            x, y, vx, vy = objects[j, 0], objects[j, 1], objects[j, 2], objects[j, 3]
            sp = math.hypot(vx, vy)
            if sp < 1e-3:
                continue
            i = int(np.argmin(((self.xy - [x, y]) ** 2).sum(axis=1)))
            tangent = (math.cos(self.heading[i]), math.sin(self.heading[i]))
            ux, uy, un = vx, vy, sp
            if objects.shape[1] >= 7:
                tx, ty = x - objects[j, 5], y - objects[j, 6]
                travel = math.hypot(tx, ty)
                if travel >= self.travel_min:
                    ux, uy, un = tx, ty, travel
            along = (ux * tangent[0] + uy * tangent[1]) / un
            if abs(along) < self.along_cos:
                continue
            lat = float((x - self.xy[i, 0]) * self.normals[i, 0]
                        + (y - self.xy[i, 1]) * self.normals[i, 1])
            s = (self.s[i] + math.copysign(sp, along) * times) % self.total
            k = np.searchsorted(self.s, s, side='right') - 1
            k = np.clip(k, 0, self.n - 1)
            px[:, j] = self.xy[k, 0] + self.normals[k, 0] * lat
            py[:, j] = self.xy[k, 1] + self.normals[k, 1] * lat
        return px, py


def behind_ids(tracks, pose, body_len, margin_m, body_wid=0.22, side_m=0.15):
    """Ids of moving tracks directly behind the car (2026-12-14).

    Ignored = the track's centre is more than half a body length + margin_m behind
    the car's centre along its heading, AND within half the body width + side_m of
    its centreline.  That is the rear-end case: the follower must avoid us, and
    braking for it only invites the hit.  A track behind but off to the side (a
    car about to pass or cut in) is kept, so the planner and the final check still
    refuse to steer into it (review 12-14: behind-left 0.33 m, cutting in).
    margin_m < 0 disables the filter."""
    if pose is None or margin_m < 0:
        return set()
    c, s = math.cos(pose[2]), math.sin(pose[2])
    limit = -(0.5 * float(body_len) + float(margin_m))
    lane = 0.5 * float(body_wid) + float(side_m)
    out = set()
    for t in tracks:
        if getattr(t, 'static', False) and not getattr(t, 'motion_hint', False):
            continue
        p = t.pos()
        dx, dy = p[0] - pose[0], p[1] - pose[1]
        along = dx * c + dy * s
        lateral = -dx * s + dy * c
        if along < limit and abs(lateral) <= lane:
            out.add(t.id)
    return out


def moving_trajectory_safety(traj, objects, length, width, margin, age=0., predict=None):
    """Check time-matched moving circles against a solid vehicle rectangle."""
    if traj is None or len(traj)<2:
        return False,-1.,0.,0
    if not len(objects):
        return True,float('inf'),0.,0
    objects=np.asarray(objects,dtype=float)
    if (not np.isfinite(objects).all() or not np.isfinite(np.asarray(traj)).all()
            or np.any(objects[:,4]<0.)):
        return False,-1.,0.,0
    states = np.asarray(traj)
    tt,x,y,yaw = states.T
    if predict is None:
        ox = objects[None,:,0] + (tt[:,None]+age)*objects[None,:,2]
        oy = objects[None,:,1] + (tt[:,None]+age)*objects[None,:,3]
    else:
        ox, oy = predict(objects, tt + age)
    dx,dy = ox-x[:,None],oy-y[:,None]
    c,sn = np.cos(yaw)[:,None],np.sin(yaw)[:,None]
    lx,ly = c*dx+sn*dy,-sn*dx+c*dy
    gaps = np.hypot(np.maximum(np.abs(lx)-length/2,0.),
                    np.maximum(np.abs(ly)-width/2,0.))-np.maximum(objects[None,:,4],.1)
    # Already-close objects may be escaped only without moving closer,
    # and with the full margin restored by the end of the rollout.
    need = np.minimum(margin, np.maximum(gaps[0], 0.))
    safe = bool(np.all(gaps.min(axis=0) >= need-1e-8)
                and np.all(gaps[-1] >= margin)
                and np.all(gaps[0] > 0.))
    k,j = np.unravel_index(np.argmin(gaps),gaps.shape)
    return safe,float(gaps[k,j]),float(tt[k]),int(j)


class DynamicGuard:
    def __init__(self, path, cfg, body):
        self.path_xy = path['path_xy']
        self.normals = path['path_normals']
        self.heading = path['path_heading']
        self.path_s = np.concatenate([[0.0], np.cumsum(path['path_ds'])])[:-1]
        self.n = len(self.path_xy)
        c = cfg or {}
        self.horizon_s = float(c.get('horizon_s', 2.0))
        self.horizon_lo_s = float(c.get('horizon_min_s', 1.5))
        self.dt = float(c.get('step_s', 0.25))
        self.clear_min = float(c.get('clear_min_m', 0.18))
        self.brake_clear_m = float(c.get('brake_clear_m', 0.35))
        self.follow_gap_s = float(c.get('follow_gap_s', 0.8))
        self.stop_hold_s = float(c.get('stop_hold_s', 4.0))
        self.creep_speed = float(c.get('creep_speed_mps', 0.1))
        self.slow_speed = float(c.get('slow_speed_mps', 0.35))
        self.same_dir_cos = float(c.get('same_dir_cos', 0.6))
        self.predictor = (PathMotion(path, c.get('predict_along_cos', 0.8),
                                     c.get('predict_travel_min_m', 0.3))
                          if int(c.get('predict_along_path', 0)) else None)
        self.length = float(body['length'])
        self.width = float(body['width'])

    def _ego_poses(self, idx, v, offset_full):
        out = []
        t = 0.0
        s0 = self.path_s[idx]
        total = self.path_s[-1] + (self.path_s[-1] - self.path_s[-2])
        while t <= self.horizon_s + 1e-9:
            s = (s0 + max(v, 0.05) * t) % total
            i = int(np.searchsorted(self.path_s, s) % self.n)
            o = float(offset_full[i])
            x = self.path_xy[i, 0] + self.normals[i, 0] * o
            y = self.path_xy[i, 1] + self.normals[i, 1] * o
            out.append((t, x, y, float(self.heading[i])))
            t += self.dt
        return out

    def assess_motion(self, ego_factory, requested_speed, tracks, age=0.0):
        """Choose a speed on actual-pose rollouts against time-matched tracks."""
        dyn = [t for t in tracks if t.confirmed and (not t.static or getattr(t,'motion_hint',False))]
        res = dict(action='none', min_clear=float('inf'), speed_cap=None,
                   track_id=None, kind=None, conflict=False, follow=False,
                   min_t=None, motion_verified=True)
        if not dyn:
            return res
        objects = np.array([(*t.pos(), *t.vel(), max(t.radius(), .1),
                             *np.asarray(getattr(t, 'origin', t.pos()), dtype=float)[:2])
                            for t in dyn])

        def grade(traj):
            return moving_trajectory_safety(traj,objects,self.length,self.width,self.clear_min,age,
                                            predict=self.predictor)

        speeds = sorted(set([requested_speed, requested_speed*.75, requested_speed*.5,
                             requested_speed*.25, min(self.creep_speed,requested_speed),0.]),reverse=True)
        worst = None
        for speed in speeds:
            trajectories = ego_factory(speed)
            graded = [grade(traj) for traj in trajectories if traj is not None]
            if len(graded) != len(trajectories) or not graded:
                continue
            worst = min(graded,key=lambda v:v[1])
            if all(g[0] for g in graded):
                res.update(min_clear=worst[1],min_t=worst[2],track_id=dyn[worst[3]].id,
                           kind=dyn[worst[3]].kind)
                if speed < requested_speed-1e-6:
                    res.update(action='slow' if speed>1e-6 else 'stop',
                               speed_cap=speed, conflict=True)
                return res
        res.update(action='stop',speed_cap=0.,conflict=True)
        if worst is not None:
            res.update(min_clear=worst[1],min_t=worst[2],track_id=dyn[worst[3]].id,
                       kind=dyn[worst[3]].kind)
        return res

    def assess(self, idx, v, offset_full, tracks):
        res = {'conflict': False, 'min_clear': float('inf'), 'min_t': None,
               'track_id': None, 'kind': None, 'follow': False, 'action': 'none',
               'speed_cap': None, 'detail': []}
        dyn = [t for t in tracks if t.confirmed and not t.static]
        if not dyn:
            return res
        ego = self._ego_poses(idx, v, offset_full)
        for tr in dyn:
            vel = tr.vel()
            rad = max(tr.radius(), 0.10)
            worst = float('inf')
            worst_t = None
            for (t, x, y, yaw) in ego:
                if t < self.horizon_lo_s * 0.0:
                    continue
                p = tr.predict_at(t)
                fp = footprint(x, y, yaw, self.length, self.width, n_side=3)
                d = float(np.sqrt(((fp - p) ** 2).sum(axis=1)).min()) - rad
                if d < worst:
                    worst = d
                    worst_t = t
            heading_vec = np.array([math.cos(ego[0][3]), math.sin(ego[0][3])])
            sp = float(np.hypot(vel[0], vel[1]))
            same_dir = bool(sp > 1e-3 and float(np.dot(vel / sp, heading_vec)) >= self.same_dir_cos)
            res['detail'].append({'id': tr.id, 'clear': worst, 't': worst_t,
                                  'speed': sp, 'same_dir': same_dir, 'kind': tr.kind})
            if worst < res['min_clear']:
                res['min_clear'] = worst
                res['min_t'] = worst_t
                res['track_id'] = tr.id
                res['kind'] = tr.kind
                res['follow'] = same_dir
        if res['min_clear'] >= self.brake_clear_m:
            return res
        res['conflict'] = True
        if res['follow']:
            res['action'] = 'follow'
            tr = next((t for t in dyn if t.id == res['track_id']), None)
            if tr is not None:
                d = float(np.hypot(tr.pos()[0] - self.path_xy[idx, 0],
                                   tr.pos()[1] - self.path_xy[idx, 1]))
                want = max(d - 0.0, 0.0) / max(self.follow_gap_s, 1e-3)
                res['speed_cap'] = max(min(want, float(np.hypot(*tr.vel())) + 0.1),
                                       self.creep_speed)
        elif res['min_clear'] <= self.clear_min:
            res['action'] = 'stop'
            res['speed_cap'] = 0.0
        else:
            res['action'] = 'slow'
            res['speed_cap'] = self.slow_speed
        return res


class TrajectoryChecker:
    def __init__(self, path, field, ctl, body, cfg):
        self.path_xy = path['path_xy']
        self.normals = path['path_normals']
        self.heading = path['path_heading']
        self.path_s = np.concatenate([[0.0], np.cumsum(path['path_ds'])])[:-1]
        self.total_s = float(path['path_ds'].sum())
        self.n = len(self.path_xy)
        self.field = field
        c = cfg or {}
        self.dt = float(c.get('step_s', 0.06))
        self.horizon = float(c.get('horizon_s', 2.0))
        self.min_horizon = float(c.get('horizon_min_s', 1.5))
        self.max_horizon = float(c.get('horizon_max_s', 9.0))
        self.reach_pad_m = float(c.get('reach_pad_m', 0.6))
        self.length = float(body['length'])
        self.width = float(body['width'])
        self.ld_base = float(ctl.get('lookahead_base', 0.20))
        self.ld_gain = float(ctl.get('lookahead_gain', 0.30))
        self.ld_min = float(ctl.get('lookahead_min', 0.12))
        self.kappa_max = float(ctl.get('kappa_max', 2.0))
        self.kappa_rate = float(ctl.get('kappa_rate_limit', 5.0))
        self.lat_i_gain = float(ctl.get('lat_i_gain', 0.08))
        self.lat_i_clamp = float(ctl.get('lat_i_clamp', 0.15))
        self.lat_i_leak = float(ctl.get('lat_i_leak_s', 2.0))
        self.avoid_ctl = dict(ctl.get('avoid_control', {}))
        # Fixed circuit geometry, cached as scalars for the control guard.
        self._xy_tuples=tuple(map(tuple,self.path_xy.tolist()))
        self._normal_tuples=tuple(map(tuple,self.normals.tolist()))
        self._s_tuple=tuple(self.path_s.tolist())

    def lookahead(self, v):
        return max(self.ld_min, self.ld_base + self.ld_gain * max(v, 0.0))

    def nearest_global(self, x, y):
        d = np.hypot(self.path_xy[:, 0] - x, self.path_xy[:, 1] - y)
        return int(np.argmin(d))

    def nearest(self, x, y, hint):
        window = 50
        lo = hint - 10
        idxs = (np.arange(lo, lo + window) % self.n)
        d = np.hypot(self.path_xy[idxs, 0] - x, self.path_xy[idxs, 1] - y)
        return int(idxs[int(np.argmin(d))])

    def horizon_for(self, distance_m, v):
        need = (float(distance_m) + self.reach_pad_m) / max(float(v), 0.1)
        return float(min(max(need, self.horizon), self.max_horizon))

    def rollout(self, pose, v, kappa0, offset_full, horizon=None, start_idx=None, deadline=None, v_target=None, accel=0.6, initial_lat_i=0., lookahead_speed=None, avoiding=None):
        horizon = self.horizon if horizon is None else horizon
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        kappa = float(kappa0)
        lat_i = initial_lat_i
        if avoiding is None:
            avoiding = bool(np.any(np.abs(offset_full) > .02))
        ac = self.avoid_ctl if avoiding else {}
        ld_base = float(ac.get('lookahead_base_m', self.ld_base))
        ld_gain = float(ac.get('lookahead_gain', self.ld_gain))
        ld_min = float(ac.get('lookahead_min_m', self.ld_min))
        i_gain = float(ac.get('lat_i_gain', self.lat_i_gain))
        i_clamp = float(ac.get('lat_i_clamp', self.lat_i_clamp))
        if start_idx is None:
            idx = self.nearest_global(x, y)
        else:
            idx = self.nearest(x, y, int(start_idx))
        out = [(0.0, x, y, yaw)]
        steps = max(1, int(round(horizon / self.dt)))
        for k in range(steps):
            if deadline is not None and k % 8 == 0 and time.monotonic() >= deadline:
                return None
            idx = self.nearest(x, y, idx)
            ld = max(ld_min,ld_base+ld_gain*max(v,0. if lookahead_speed is None else lookahead_speed))
            s = (self.path_s[idx] + ld) % self.total_s
            t_idx = int(np.searchsorted(self.path_s, s) % self.n)
            o = float(offset_full[t_idx])
            tx = self.path_xy[t_idx, 0] + self.normals[t_idx, 0] * o
            ty = self.path_xy[t_idx, 1] + self.normals[t_idx, 1] * o
            dx, dy = tx - x, ty - y
            lx = math.cos(-yaw) * dx - math.sin(-yaw) * dy
            ly = math.sin(-yaw) * dx + math.cos(-yaw) * dy
            ld2 = lx * lx + ly * ly
            k_pp = 0.0 if ld2 < 1e-6 else 2.0 * ly / ld2
            nrm = self.normals[idx]
            lat = ((x - self.path_xy[idx, 0]) * nrm[0] + (y - self.path_xy[idx, 1]) * nrm[1])
            lat_i += -i_gain * (lat - float(offset_full[idx])) * self.dt
            lat_i -= lat_i * (self.dt / max(self.lat_i_leak,1e-3))
            lat_i = max(-i_clamp, min(i_clamp, lat_i))
            k_cmd = max(-self.kappa_max, min(self.kappa_max, k_pp + lat_i))
            step_lim = self.kappa_rate * self.dt
            k_cmd = max(kappa - step_lim, min(kappa + step_lim, k_cmd))
            kappa = k_cmd
            if v_target is not None:
                v = max(v-accel*self.dt,min(v+accel*self.dt,v_target))
            x += v * math.cos(yaw) * self.dt
            y += v * math.sin(yaw) * self.dt
            yaw = wrap_angle(yaw + v * kappa * self.dt)
            out.append(((k + 1) * self.dt, x, y, yaw))
        return out

    def rollout_fast(self, pose, v, kappa0, offset_full, horizon=None, start_idx=None, deadline=None, v_target=None, accel=0.6, initial_lat_i=0., lookahead_speed=None, avoiding=None):
        horizon = self.horizon if horizon is None else horizon
        # Keep the same PP/acceleration recurrence, but avoid releasing the
        # GIL to NumPy for every tiny nearest-point query. A concurrent planner
        # otherwise repeatedly preempts the 12 ms control-guard budget.
        xy=self._xy_tuples;normal=self._normal_tuples;s_path=self._s_tuple
        n=self.n
        def near_scalar(px,py,hint):
            best=None;distance=float('inf')
            for j in range(hint-10,hint+40):
                i=j%n
                d=math.hypot(xy[i][0]-px,xy[i][1]-py)
                if d<distance:best=i;distance=d
            return best
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        kappa = float(kappa0)
        lat_i = initial_lat_i
        if avoiding is None:
            avoiding = bool(np.any(np.abs(offset_full) > .02))
        ac = self.avoid_ctl if avoiding else {}
        ld_base = float(ac.get('lookahead_base_m', self.ld_base))
        ld_gain = float(ac.get('lookahead_gain', self.ld_gain))
        ld_min = float(ac.get('lookahead_min_m', self.ld_min))
        i_gain = float(ac.get('lat_i_gain', self.lat_i_gain))
        i_clamp = float(ac.get('lat_i_clamp', self.lat_i_clamp))
        if start_idx is None:
            idx = min(range(n),key=lambda i:math.hypot(xy[i][0]-x,xy[i][1]-y))
        else:
            idx = near_scalar(x,y,int(start_idx))
        out = [(0.0, x, y, yaw)]
        steps = max(1, int(round(horizon / self.dt)))
        for k in range(steps):
            if deadline is not None and k % 8 == 0 and time.monotonic() >= deadline:
                return None
            idx = near_scalar(x,y,idx)
            ld = max(ld_min,ld_base+ld_gain*max(v,0. if lookahead_speed is None else lookahead_speed))
            s = (s_path[idx] + ld) % self.total_s
            t_idx = bisect_left(s_path,s)%n
            o = float(offset_full[t_idx])
            tx = xy[t_idx][0] + normal[t_idx][0] * o
            ty = xy[t_idx][1] + normal[t_idx][1] * o
            dx, dy = tx - x, ty - y
            lx = math.cos(-yaw) * dx - math.sin(-yaw) * dy
            ly = math.sin(-yaw) * dx + math.cos(-yaw) * dy
            ld2 = lx * lx + ly * ly
            k_pp = 0.0 if ld2 < 1e-6 else 2.0 * ly / ld2
            nrm = normal[idx]
            lat = ((x - xy[idx][0]) * nrm[0] + (y - xy[idx][1]) * nrm[1])
            lat_i += -i_gain * (lat - float(offset_full[idx])) * self.dt
            lat_i -= lat_i * (self.dt / max(self.lat_i_leak,1e-3))
            lat_i = max(-i_clamp, min(i_clamp, lat_i))
            k_cmd = max(-self.kappa_max, min(self.kappa_max, k_pp + lat_i))
            step_lim = self.kappa_rate * self.dt
            k_cmd = max(kappa - step_lim, min(kappa + step_lim, k_cmd))
            kappa = k_cmd
            if v_target is not None:
                v = max(v-accel*self.dt,min(v+accel*self.dt,v_target))
            x += v * math.cos(yaw) * self.dt
            y += v * math.sin(yaw) * self.dt
            yaw = wrap_angle(yaw + v * kappa * self.dt)
            out.append(((k + 1) * self.dt, x, y, yaw))
        return out

    def clearances(self, traj, obs_pts, stride=2, dynamic_obstacles=(), age=0.0, predict=None):
        if not traj:
            return -1.0, -1.0
        states = np.asarray(traj, dtype=float)[::stride]
        if not np.isfinite(states).all():
            return -1.0, -1.0
        t, x, y, yaw = states.T
        c, sn = np.cos(yaw), np.sin(yaw)
        local = footprint(0., 0., 0., self.length, self.width, n_side=3)
        fx = x[:, None] + c[:, None]*local[:, 0] - sn[:, None]*local[:, 1]
        fy = y[:, None] + sn[:, None]*local[:, 0] + c[:, None]*local[:, 1]
        wall = float(self.field.clearance(fx.ravel(), fy.ravel()).min())

        def solid_distance(px, py, radii=0.):
            dx, dy = px-x[:,None], py-y[:,None]
            lx = c[:,None]*dx + sn[:,None]*dy
            ly = -sn[:,None]*dx + c[:,None]*dy
            ddx = np.maximum(np.abs(lx)-self.length/2., 0.)
            ddy = np.maximum(np.abs(ly)-self.width/2., 0.)
            return float((np.hypot(ddx,ddy)-radii).min())

        obs = float('inf')
        if len(obs_pts):
            points = np.asarray(obs_pts)
            obs = solid_distance(points[None,:,0], points[None,:,1])
        if len(dynamic_obstacles):
            dyn = np.asarray(dynamic_obstacles,dtype=float)
            if predict is None:
                px = dyn[None,:,0] + (t[:,None]+age)*dyn[None,:,2]
                py = dyn[None,:,1] + (t[:,None]+age)*dyn[None,:,3]
            else:
                px, py = predict(dyn, t + age)
            obs = min(obs,solid_distance(px,py,dyn[None,:,4]))
        return obs, wall


def wrap_angle(a):
    return math.atan2(math.sin(a), math.cos(a))
