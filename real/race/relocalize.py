import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import racelib as rl

DEFAULTS = {
    'enable': True,
    'beams': 120,
    'range_min_m': 0.15,
    'range_max_m': 8.0,
    'cap_m': 0.5,
    'trim': 0.8,
    'step_m': 0.25,
    'lat_offsets_m': [-0.25, 0.0, 0.25],
    'yaw_offsets_rad': [-0.17, 0.0, 0.17],
    'refine_lat_m': 0.12,
    'refine_yaw_rad': 0.09,
    'refine_steps': 3,
    'cost_max_m': 0.14,
    'margin_min_m': 0.05,
    'separate_m': 2.0,
    # v2 (2026-12-13): wider grid, truncated cost without trimming, both
    # finalists refined before the ambiguity test.  'legacy' restores the
    # 12-12 search exactly.
    'mode': 'v2',
    'v2_lat_offsets_m': [-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4],
    'v2_yaw_offsets_rad': [-0.35, -0.2625, -0.175, -0.0875, 0.0, 0.0875, 0.175,
                           0.2625, 0.35],
    'v2_tau_m': 0.2,
    'v2_trim': 1.0,
    'v2_cost_max_m': 0.14,
    'v2_margin_min_m': 0.03,
    'v2_chunk': 1500,
}


def config(cfg):
    out = dict(DEFAULTS)
    for k, v in (cfg or {}).items():
        if k in out:
            out[k] = v
    return out


def inside_field(field, cap):
    return rl.edt_m(~field.free, field.resolution, max(2.0 * float(cap), 0.4))


def boundary_distance(field, inside, x, y):
    h = field.shape[0]
    px, py = rl.world_to_pixel(np.asarray(x), np.asarray(y), h,
                               field.resolution, field.origin)
    return np.abs(field.clearance(x, y) - rl.sample_field(inside, px, py))


def match_cost(field, inside, pts, cap, trim=0.8):
    if len(pts) == 0:
        return float('inf')
    d = np.minimum(boundary_distance(field, inside, pts[:, 0], pts[:, 1]), float(cap))
    keep = max(1, int(float(trim) * len(d)))
    return float(np.mean(np.sort(d)[:keep]))


def thin_scan(ranges, angles, cfg):
    r = np.asarray(ranges, dtype=np.float64)
    a = np.asarray(angles, dtype=np.float64)
    ok = np.isfinite(r) & (r > float(cfg['range_min_m'])) & (r < float(cfg['range_max_m']))
    r, a = r[ok], a[ok]
    n = int(cfg['beams'])
    if n > 0 and len(r) > n:
        take = np.linspace(0, len(r) - 1, n).astype(int)
        r, a = r[take], a[take]
    return r, a


def points_at(pose, r, a, lidar):
    lx, ly, lyaw = lidar
    c, s = math.cos(pose[2]), math.sin(pose[2])
    mx = pose[0] + c * lx - s * ly
    my = pose[1] + s * lx + c * ly
    ang = pose[2] + lyaw + a
    return np.stack([mx + r * np.cos(ang), my + r * np.sin(ang)], axis=1)


def pose_cost(field, inside, pose, r, a, lidar, cap, trim=0.8):
    return match_cost(field, inside, points_at(pose, r, a, lidar), cap, trim)


def candidate_poses(path_xy, path_heading, cfg):
    ds = float(np.mean(np.hypot(np.diff(path_xy[:, 0]), np.diff(path_xy[:, 1]))))
    stride = max(1, int(round(float(cfg['step_m']) / max(ds, 1e-6))))
    idxs = np.arange(0, len(path_xy), stride)
    out = []
    for i in idxs:
        x, y = float(path_xy[i, 0]), float(path_xy[i, 1])
        h = float(path_heading[i])
        nx, ny = -math.sin(h), math.cos(h)
        for lat in cfg['lat_offsets_m']:
            for dy in cfg['yaw_offsets_rad']:
                out.append((int(i), x + nx * float(lat), y + ny * float(lat),
                            rl.wrap(h + float(dy))))
    return out


def refine(field, inside, pose, r, a, lidar, cfg):
    best = (pose_cost(field, inside, pose, r, a, lidar, cfg['cap_m'], cfg['trim']), pose)
    lat = float(cfg['refine_lat_m'])
    yaw = float(cfg['refine_yaw_rad'])
    for _ in range(int(cfg['refine_steps'])):
        improved = False
        base = best[1]
        for dx in (-lat, 0.0, lat):
            for dy in (-lat, 0.0, lat):
                for da in (-yaw, 0.0, yaw):
                    if dx == 0.0 and dy == 0.0 and da == 0.0:
                        continue
                    cand = (base[0] + dx, base[1] + dy, rl.wrap(base[2] + da))
                    c = pose_cost(field, inside, cand, r, a, lidar, cfg['cap_m'], cfg['trim'])
                    if c < best[0]:
                        best = (c, cand)
                        improved = True
        lat *= 0.5
        yaw *= 0.5
        if not improved and lat < 0.01:
            break
    return best[1], best[0]


def search(field, path_xy, path_heading, ranges, angles, lidar, cfg=None, inside=None):
    cfg = config(cfg)
    if str(cfg.get('mode', 'v2')) == 'v2':
        return search_v2(field, path_xy, path_heading, ranges, angles, lidar, cfg, inside)
    return search_legacy(field, path_xy, path_heading, ranges, angles, lidar, cfg, inside)


def search_legacy(field, path_xy, path_heading, ranges, angles, lidar, cfg=None, inside=None):
    cfg = config(cfg)
    out = {'ok': False, 'why': '', 'pose': None, 'cost': float('inf'),
           'runner_cost': float('inf'), 'margin': 0.0, 'idx': -1, 'runner_idx': -1,
           'beams': 0, 'candidates': 0}
    r, a = thin_scan(ranges, angles, cfg)
    out['beams'] = int(len(r))
    if len(r) < 20:
        out['why'] = 'only %d usable beams' % len(r)
        return out
    if inside is None:
        inside = inside_field(field, cfg['cap_m'])
    cands = candidate_poses(path_xy, path_heading, cfg)
    out['candidates'] = len(cands)
    costs = np.array([pose_cost(field, inside, (x, y, h), r, a, lidar, cfg['cap_m'], cfg['trim'])
                      for _, x, y, h in cands])
    order = np.argsort(costs)
    best = order[0]
    bi = cands[best][0]
    sep = float(cfg['separate_m'])
    ds = float(np.mean(np.hypot(np.diff(path_xy[:, 0]), np.diff(path_xy[:, 1]))))
    gap = max(1, int(round(sep / max(ds, 1e-6))))
    n = len(path_xy)
    runner = None
    for k in order[1:]:
        di = abs(cands[k][0] - bi)
        if min(di, n - di) >= gap:
            runner = k
            break
    pose, cost = refine(field, inside, (cands[best][1], cands[best][2], cands[best][3]),
                        r, a, lidar, cfg)
    out['pose'] = [float(pose[0]), float(pose[1]), float(pose[2])]
    out['cost'] = float(cost)
    out['idx'] = int(bi)
    if runner is not None:
        out['runner_cost'] = float(costs[runner])
        out['runner_idx'] = int(cands[runner][0])
        out['margin'] = float(costs[runner] - cost)
    else:
        out['margin'] = float('inf')
    if cost > float(cfg['cost_max_m']):
        out['why'] = ('best match %.3f m is over the %.3f m limit'
                      % (cost, float(cfg['cost_max_m'])))
        return out
    if out['margin'] < float(cfg['margin_min_m']):
        out['why'] = ('two places on the track match almost equally (%.3f m apart in cost, '
                      'need %.3f m)' % (out['margin'], float(cfg['margin_min_m'])))
        return out
    out['ok'] = True
    out['why'] = 'matched at path index %d' % bi
    return out


def pose_costs(field, inside, poses, r, a, lidar, tau, trim=1.0, chunk=1500):
    """Vectorised match cost for many poses: mean of min(d, tau) over the beams.

    d is the distance from each scan point to the nearest map boundary.  Unlike
    the legacy cost the worst 20 % of points are kept by default: on a wrong pose
    those are exactly the points that disagree with the map, and min(d, tau)
    already bounds what an unmapped object (opponent, cone) can add."""
    poses = np.asarray(poses, dtype=np.float64).reshape(-1, 3)
    out = np.empty(len(poses))
    lx, ly, lyaw = lidar
    r = np.asarray(r, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    keep = max(1, int(float(trim) * len(r)))
    step = max(1, int(chunk))
    for lo in range(0, len(poses), step):
        p = poses[lo:lo + step]
        c, s = np.cos(p[:, 2]), np.sin(p[:, 2])
        mx = p[:, 0] + c * lx - s * ly
        my = p[:, 1] + s * lx + c * ly
        ang = p[:, 2:3] + lyaw + a[None, :]
        x = mx[:, None] + r[None, :] * np.cos(ang)
        y = my[:, None] + r[None, :] * np.sin(ang)
        d = boundary_distance(field, inside, x.ravel(), y.ravel()).reshape(x.shape)
        d = np.minimum(d, float(tau))
        if keep < d.shape[1]:
            d = np.partition(d, keep - 1, axis=1)[:, :keep]
        out[lo:lo + step] = d.mean(axis=1)
    return out


def candidate_grid(path_xy, path_heading, step_m, lats, yaws):
    ds = float(np.mean(np.hypot(np.diff(path_xy[:, 0]), np.diff(path_xy[:, 1]))))
    stride = max(1, int(round(float(step_m) / max(ds, 1e-6))))
    idx = np.arange(0, len(path_xy), stride)
    lat, yaw = np.meshgrid(np.asarray(lats, float), np.asarray(yaws, float), indexing='ij')
    lat, yaw = lat.ravel(), yaw.ravel()
    ii = np.repeat(idx, len(lat))
    ll = np.tile(lat, len(idx))
    yy = np.tile(yaw, len(idx))
    h = np.asarray(path_heading, float)[ii]
    poses = np.stack([path_xy[ii, 0] - np.sin(h) * ll, path_xy[ii, 1] + np.cos(h) * ll,
                      np.arctan2(np.sin(h + yy), np.cos(h + yy))], axis=1)
    return ii, poses, ds


_STEPS = np.array([(dx, dy, da) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                   for da in (-1, 0, 1) if (dx, dy, da) != (0, 0, 0)], dtype=np.float64)


def refine_v2(field, inside, pose, r, a, lidar, cfg):
    tau, trim = float(cfg['v2_tau_m']), float(cfg['v2_trim'])
    best = np.asarray(pose, dtype=np.float64)
    cost = float(pose_costs(field, inside, best[None], r, a, lidar, tau, trim)[0])
    lat, yaw = float(cfg['refine_lat_m']), float(cfg['refine_yaw_rad'])
    for _ in range(max(1, int(cfg['refine_steps'])) + 1):
        for _rep in range(3):
            cand = best[None, :] + _STEPS * np.array([lat, lat, yaw])
            cc = pose_costs(field, inside, cand, r, a, lidar, tau, trim)
            k = int(np.argmin(cc))
            if cc[k] >= cost:
                break
            cost, best = float(cc[k]), cand[k].copy()
        lat *= 0.5
        yaw *= 0.5
    best[2] = rl.wrap(float(best[2]))
    return best, cost


def search_v2(field, path_xy, path_heading, ranges, angles, lidar, cfg=None, inside=None):
    """Place the car on the track from one stationary scan, or refuse.

    Accept only if (1) the best pose's v2 cost is under v2_cost_max_m, (2) the best
    pose found at least separate_m along the path away is worse by v2_margin_min_m
    after both are refined, and (3) the legacy cost of the answer is still under
    cost_max_m, so everything downstream (self check, go) sees the same gate."""
    cfg = config(cfg)
    out = {'ok': False, 'why': '', 'pose': None, 'cost': float('inf'),
           'runner_cost': float('inf'), 'margin': 0.0, 'idx': -1, 'runner_idx': -1,
           'beams': 0, 'candidates': 0, 'mode': 'v2', 'v2_cost': float('inf')}
    r, a = thin_scan(ranges, angles, cfg)
    out['beams'] = int(len(r))
    if len(r) < 20:
        out['why'] = 'only %d usable beams' % len(r)
        return out
    if inside is None:
        inside = inside_field(field, max(float(cfg['cap_m']), float(cfg['v2_tau_m'])))
    tau, trim = float(cfg['v2_tau_m']), float(cfg['v2_trim'])
    ii, poses, ds = candidate_grid(path_xy, path_heading, cfg['step_m'],
                                   cfg['v2_lat_offsets_m'], cfg['v2_yaw_offsets_rad'])
    out['candidates'] = int(len(poses))
    costs = pose_costs(field, inside, poses, r, a, lidar, tau, trim, cfg['v2_chunk'])
    b = int(np.argmin(costs))
    bi = int(ii[b])
    pose, cost = refine_v2(field, inside, poses[b], r, a, lidar, cfg)
    out['pose'] = [float(pose[0]), float(pose[1]), float(pose[2])]
    out['v2_cost'] = float(cost)
    out['idx'] = bi
    n = len(path_xy)
    gap = max(1, int(round(float(cfg['separate_m']) / max(ds, 1e-6))))
    di = np.abs(ii - bi)
    far = np.where(np.minimum(di, n - di) >= gap)[0]
    if len(far):
        k = int(far[np.argmin(costs[far])])
        _, rcost = refine_v2(field, inside, poses[k], r, a, lidar, cfg)
        out['runner_cost'] = float(rcost)
        out['runner_idx'] = int(ii[k])
        out['margin'] = float(rcost - cost)
    else:
        out['margin'] = float('inf')
    legacy = pose_cost(field, inside, pose, r, a, lidar, cfg['cap_m'], cfg['trim'])
    out['cost'] = float(legacy)
    if cost > float(cfg['v2_cost_max_m']):
        out['why'] = ('best match %.3f m is over the %.3f m limit'
                      % (cost, float(cfg['v2_cost_max_m'])))
        return out
    if out['margin'] < float(cfg['v2_margin_min_m']):
        out['why'] = ('two places on the track match almost equally (%.3f m apart in cost, '
                      'need %.3f m)' % (out['margin'], float(cfg['v2_margin_min_m'])))
        return out
    if legacy > float(cfg['cost_max_m']):
        out['why'] = ('best match %.3f m is over the %.3f m limit (legacy gate)'
                      % (legacy, float(cfg['cost_max_m'])))
        return out
    out['ok'] = True
    out['why'] = 'matched at path index %d' % bi
    return out


def synth_scan(field, pose, lidar, n, max_range):
    lx, ly, lyaw = lidar
    c, s = math.cos(pose[2]), math.sin(pose[2])
    mx = pose[0] + c * lx - s * ly
    my = pose[1] + s * lx + c * ly
    angles = np.linspace(-math.pi, math.pi, int(n), endpoint=False)
    ranges = np.zeros(len(angles))
    for i, ang in enumerate(angles):
        d = pose[2] + lyaw + ang
        ranges[i] = rl.ray_clearance(field.free, field.resolution, field.origin,
                                     (mx, my), (math.cos(d), math.sin(d)), max_range)
    ranges[ranges <= 0.0] = float('inf')
    return ranges, angles
