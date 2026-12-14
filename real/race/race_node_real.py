#!/usr/bin/env python3
import csv
import copy
from collections import deque
import json
import math
import os
import select
import signal
import sys
import threading
import time
import traceback

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'diag'))
import diaglib
import racelib as rl
import map_session
import official_map
import relocalize as rz
import obstacles as ob
import frenet_planner as fp

import rclpy
import rclpy.executors
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSHistoryPolicy, QoSReliabilityPolicy
from geometry_msgs.msg import Twist, PoseStamped, Point
from rosgraph_msgs.msg import Clock
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String
from std_srvs.srv import Empty
from visualization_msgs.msg import Marker
from tf2_msgs.msg import TFMessage
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from tf2_ros import Buffer, TransformListener, LookupException, ConnectivityException, ExtrapolationException

MAPS_DIR = os.path.join(HERE, 'maps')
SENSOR = QoSProfile(reliability=QoSReliabilityPolicy.BEST_EFFORT,
                    durability=QoSDurabilityPolicy.VOLATILE,
                    history=QoSHistoryPolicy.KEEP_LAST, depth=10)
LATCHED = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE,
                     durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                     history=QoSHistoryPolicy.KEEP_LAST, depth=1)

CSV_COLS = ['t', 'lap', 'mode', 'state', 'map_x', 'map_y', 'map_yaw', 'tf_age',
            'idx', 'lat_err', 'head_err', 'kappa_cmd', 'kappa_pp', 'lat_i',
            'v_cmd', 'v_meas', 'avoiding', 'obs_cells', 'obs_offset', 'speed_cap',
            'gt_x', 'gt_y', 'gt_yaw', 'loc_err_m', 'loc_err_yaw',
            'align_dx', 'align_dy', 'align_dyaw', 'align_q', 'yaw_sigma',
            'cov_xx', 'cov_yy', 'cov_aa', 'cov_xy', 'cov_along', 'cov_across',
            'detect_range', 'n_tracks', 'n_static', 'n_dynamic', 'obs_clear',
            'wall_clear', 'dyn_action', 'dyn_clear', 'progress_m',
            'scan_ms', 'plan_ms', 'loop_dt', 'idx_jump',
            'plan_age', 'rtf', 'amcl_ms', 'scan_valid_frac', 'scan_below_min',
            'scan_near_m', 'body_wall_clr', 'relax_stage', 'rejoin', 'stop_reasons']

SLIM_COLS = ['t', 'lap', 'state', 'stop_reasons', 'rejoin', 'map_x', 'map_y', 'map_yaw',
             'lat_err', 'v_cmd', 'v_meas', 'kappa_cmd', 'avoiding', 'n_tracks',
             'obs_clear', 'wall_clear', 'body_wall_clr', 'scan_ms', 'plan_ms',
             'plan_age', 'tf_age', 'loop_dt']
SLIM_PERIOD_S = 0.5


class Keyboard(threading.Thread):
    def __init__(self, auto):
        super().__init__(daemon=True)
        self.lines = []
        self.lock = threading.Lock()
        self.auto = auto
        self.stopping = threading.Event()

    def run(self):
        # input() in a daemon can own stdin's buffered-reader lock when CPython
        # finalizes after SIGTERM, aborting the otherwise clean shutdown.
        try:
            fd = sys.stdin.fileno()
        except (AttributeError, ValueError, OSError):
            return
        pending = b''
        while not self.stopping.is_set():
            try:
                readable, _, _ = select.select([fd], [], [], .1)
                if not readable:
                    continue
                chunk = os.read(fd, 4096)
            except (ValueError, OSError):
                return
            if not chunk:
                return
            pending += chunk
            while b'\n' in pending:
                line, pending = pending.split(b'\n', 1)
                with self.lock:
                    self.lines.append(line.decode('utf-8',errors='ignore').strip().lower())
            if len(pending)>4096:
                pending=b''

    def stop(self):
        self.stopping.set()

    def take(self):
        with self.lock:
            out = self.lines
            self.lines = []
        return out


class PlanSnapshot(object):
    __slots__ = ('offset', 'cap', 'dyn', 'scan_t', 'pose_t', 'done_t', 'info',
                 'obs_pts', 'mapped_pts', 'scan_pts', 'dynamic_obstacles', 'vehicles',
                 'avoiding')

    def __init__(self, offset, cap, dyn, scan_t, pose_t, done_t, info,
                 obs_pts=None, dynamic_obstacles=(), mapped_pts=None, scan_pts=None,
                 vehicles=()):
        self.obs_pts = np.array([] if obs_pts is None else obs_pts,
                                dtype=float).reshape(-1, 2).copy()
        self.obs_pts.setflags(write=False)
        self.mapped_pts = np.array([] if mapped_pts is None else mapped_pts,
                                   dtype=float).reshape(-1, 2).copy()
        self.mapped_pts.setflags(write=False)
        self.scan_pts = np.array([] if scan_pts is None else scan_pts,
                                 dtype=float).reshape(-1, 2).copy()
        self.scan_pts.setflags(write=False)
        self.vehicles = tuple(tuple(float(v) for v in car) for car in vehicles)
        offset.setflags(write=False)
        cap.setflags(write=False)
        self.offset = offset
        self.cap = cap
        self.dyn = dyn
        self.scan_t = scan_t
        self.pose_t = pose_t
        self.done_t = done_t
        self.info = info
        self.dynamic_obstacles = tuple(tuple(o) for o in dynamic_obstacles)
        self.avoiding = bool(np.any(np.abs(offset) > 0.02))


def build_snapshot(n_path, idxs, off, cap, speed_max, dyn, scan_t, pose_t,
                   done_t, info, obs_pts=None, dynamic_obstacles=(), mapped_pts=None,
                   scan_pts=None, vehicles=()):
    new_off = np.zeros(n_path)
    new_cap = np.full(n_path, speed_max)
    if idxs is not None and len(idxs):
        new_off[idxs] = off
        new_cap[idxs] = np.minimum(cap, speed_max)
    return PlanSnapshot(new_off, new_cap, copy.deepcopy(dyn), scan_t, pose_t,
                        done_t, copy.deepcopy(info), obs_pts, dynamic_obstacles, mapped_pts,
                        scan_pts, vehicles)


def yaw_from_quat(x, y, z, w):
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def scan_to_map(lx, ly, lyaw, angles, ranges):
    a = lyaw + angles
    return lx + ranges * np.cos(a), ly + ranges * np.sin(a)


def lidar_mismatch(beams, angle_min, hz, exp):
    out = []
    if not exp:
        return out
    want_beams = int(exp.get('beams', 0))
    if want_beams and abs(int(beams) - want_beams) > 2:
        out.append('beams %d (expected %d)' % (int(beams), want_beams))
    want_min = exp.get('angle_min_rad')
    if want_min is not None and abs(float(angle_min) - float(want_min)) > 0.05:
        out.append('angle_min %.4f (expected %.4f)' % (float(angle_min), float(want_min)))
    want_hz = float(exp.get('rate_hz', 0.0))
    if want_hz > 0.0 and hz and abs(float(hz) - want_hz) > 0.25 * want_hz:
        out.append('%.1f Hz (expected %.1f Hz)' % (float(hz), want_hz))
    return out


def integrate_arc(x, y, yaw, distance, kappa):
    turn = distance * kappa
    if abs(kappa) < 1e-9:
        return x + distance * math.cos(yaw), y + distance * math.sin(yaw), yaw
    return (x + (math.sin(yaw + turn) - math.sin(yaw)) / kappa,
            y - (math.cos(yaw + turn) - math.cos(yaw)) / kappa,
            rl.wrap(yaw + turn))


def target_trajectory(checker, pose, target, v, kappa0, horizon, require_reach=True,
                      v_target=None, accel=.6, deadline=None, dt=None):
    # Match the fixed-target rejoin controller, including steering slew.
    x, y, yaw = pose
    if require_reach and math.hypot(target[0] - x, target[1] - y) > v * horizon + 0.03:
        return None
    kappa = kappa0
    dt = min(checker.dt, 0.05 if dt is None else dt)
    traj = [(0.0, x, y, yaw)]
    for j in range(int(math.ceil(horizon / dt))):
        if deadline is not None and j%8==0 and time.monotonic()>=deadline:
            return None
        dx, dy = target[0] - x, target[1] - y
        d2 = dx * dx + dy * dy
        if d2 <= 0.03 ** 2 and require_reach:
            return traj
        ly = -math.sin(yaw) * dx + math.cos(yaw) * dy
        # The actual controller keeps commanding speed and selects another
        # target next tick. Never model an instantaneous stop at this target.
        pp = 0.0 if d2 < 1e-6 else 2.0 * ly / d2
        want = max(-checker.kappa_max, min(checker.kappa_max, pp))
        kappa = max(kappa - checker.kappa_rate * dt,
                    min(kappa + checker.kappa_rate * dt, want))
        if v_target is not None:
            v=max(v-accel*dt,min(v+accel*dt,v_target))
        x, y, yaw = integrate_arc(x, y, yaw, v * dt, kappa)
        traj.append(((j + 1) * dt, x, y, yaw))
    return traj if not require_reach or math.hypot(target[0] - x, target[1] - y) <= 0.03 else None


def trajectory_clearances(checker, traj, obs_pts, dynamic_obstacles=(), age=0.0):
    if not traj:
        return -1.0, -1.0
    return checker.clearances(traj, obs_pts, stride=1,
                              dynamic_obstacles=dynamic_obstacles, age=age,
                              predict=getattr(checker, 'predictor', None))


def defer_vehicle_track(track, pose, now, hold_s, size_m, range_m, disp_m=0.0):
    """True while a newly seen, car-sized track far ahead must not become a gate.

    A rival driving away is reborn as a static track every time it leaves and
    re-enters the detection range, and each birth made the planner commit a
    lateral pass around a car that was not there any more. Deferring the gate
    for hold_s only delays the decision: the clearance caps, the dynamic guard
    and the next plan are unchanged, and the track is far enough to brake for.
    """
    if hold_s <= 0.0:
        return False
    try:
        age = float(now) - float(track.t_first)
        big = max(float(track.size[0]), float(track.size[1]))
        gap = math.hypot(float(track.x[0]) - pose[0], float(track.x[1]) - pose[1])
        moved = float(getattr(track, 'displacement', 0.0))
    except (TypeError, ValueError, IndexError):
        return False
    if not all(math.isfinite(v) for v in (age, big, gap, moved)):
        return False
    car_like = big >= size_m or (disp_m > 0.0 and moved >= disp_m)
    return bool(age < hold_s and car_like and gap > range_m)


def reseed_due(untrusted_s, moved_m, since_last_s, events, cfg):
    """True when a stationary car should re-seed AMCL from its last trusted pose.

    A car-sized obstacle standing in front of the lidar flattens the likelihood
    field, so the covariance grows while the car is held and never recovers:
    no motion -> no useful update -> the hold is permanent. Re-seeding is what
    the operator does with set_initialpose.py, and the car is not moving.
    """
    if not cfg.get('enable', True):
        return False
    if not all(math.isfinite(float(v)) for v in (untrusted_s, moved_m, since_last_s)):
        return False
    return bool(untrusted_s >= float(cfg.get('after_s', 2.0))
                and moved_m <= float(cfg.get('max_move_m', 0.05))
                and since_last_s >= float(cfg.get('min_interval_s', 3.0))
                and int(events) < int(cfg.get('max_events', 20)))


def rejoin_candidate_order(start, span):
    """Indices 1..span once each, beginning at start, so a standing car that
    runs out of search budget resumes instead of retrying the same few."""
    if span < 1:
        return []
    s = 1 if start < 1 or start > span else int(start)
    return [((s - 1 + j) % span) + 1 for j in range(span)]


def rejoin_path_clear(checker, pose, tgt_xy, obs_pts, v=0.3, kappa0=0.0,
                      horizon=9.0, dynamic_obstacles=(), age=0.0, deadline=None,
                      dt=None):
    traj = target_trajectory(checker, pose, tgt_xy, v, kappa0, horizon,
                             deadline=deadline, dt=dt)
    return trajectory_clearances(checker, traj, obs_pts, dynamic_obstacles, age)


def rejoin_is_safe(obs_clear, wall_clear, obs_margin, wall_margin,
                   cur_obs_clear=None, tol=0.02):
    if (math.isnan(obs_clear) or obs_clear <= 0. or not math.isfinite(wall_clear)
            or (cur_obs_clear is not None and
                (math.isnan(cur_obs_clear) or cur_obs_clear < 0.))):
        return False
    if obs_clear == float('inf'):
        obs_ok = True
    else:
        need = obs_margin
        if cur_obs_clear is not None and math.isfinite(cur_obs_clear):
            need = min(need, max(0.0, cur_obs_clear - tol))
        obs_ok = obs_clear >= need
    return bool(obs_ok and wall_clear >= wall_margin)


def rejoin_future_is_safe(checker, pose, target, obs_pts, speed, measured_speed,
                          kappa0, horizon, obs_margin, wall_margin, current_clear,
                          dynamic_obstacles=(), dynamic_margin=.18, age=0.,
                          accel=.6, deadline=None, dt=None):
    """A reachable target must also have a safe continuation after reaching it."""
    trajectories = [
        target_trajectory(checker, pose, target, speed, kappa0, horizon,
                          require_reach=False, deadline=deadline, dt=dt),
        target_trajectory(checker, pose, target, abs(measured_speed), kappa0,
                          horizon, require_reach=False, v_target=speed,
                          accel=accel, deadline=deadline, dt=dt)]
    for trajectory in trajectories:
        if trajectory is None:
            return False
        oc, wc = trajectory_clearances(checker, trajectory, obs_pts)
        if not rejoin_is_safe(oc, wc, obs_margin, wall_margin,
                              cur_obs_clear=current_clear):
            return False
        if not ob.moving_trajectory_safety(trajectory, dynamic_obstacles,
                checker.length, checker.width, dynamic_margin, age,
                predict=getattr(checker, 'predictor', None))[0]:
            return False
    return deadline is None or time.monotonic() < deadline


def cov_along_across(xx, yy, xy, heading):
    """The position covariance split into travel and lateral directions."""
    c, sn = math.cos(float(heading)), math.sin(float(heading))
    xx, yy, xy = float(xx), float(yy), float(xy)
    along = c * c * xx + 2.0 * c * sn * xy + sn * sn * yy
    across = sn * sn * xx - 2.0 * c * sn * xy + c * c * yy
    return max(0.0, along), max(0.0, across)


def start_match_hard(config_m, env=None):
    """The refusal limit, which the operator may raise but never lower."""
    env = os.environ if env is None else env
    raw = (env.get('LIMO_START_MATCH_MAX') or '').strip()
    base = float(config_m)
    if not raw:
        return base
    try:
        want = float(raw)
    except ValueError:
        return base
    if not math.isfinite(want) or want <= 0.0:
        return base
    return max(base, want)


def match_gate_ok(node, now, cov_ok=True):
    """Whether the laser-to-map cost may start the run, grade included."""
    cost = getattr(node, 'match_cost', None)
    limit = float(getattr(node, 'match_max', 0.14))
    if cost is None:
        # No comparison yet is not a verdict: the self check has its own
        # "cannot compare the laser scan with the map" failure for that.
        return True
    if cost <= limit:
        node.degraded_since = None
        return True
    hard = float(getattr(node, 'match_hard', limit))
    if not getattr(node, 'degraded_enable', False) or not cov_ok or cost > hard:
        node.degraded_since = None
        return False
    grace = float(getattr(node, 'degraded_grace_s', 10.0))
    if getattr(node, 'degraded_since', None) is None:
        node.degraded_since = now
        return False
    if now - node.degraded_since < grace:
        return False
    node.degraded_match = float(cost)
    if not getattr(node, 'degraded_logged', False):
        node.degraded_logged = True
        node.log('경고: 지도 일치 %.3f m 가 한계 %.3f m 를 넘지만 %.0f s 동안 %.3f m 이내로 '
                 '유지됐다 — 등급을 낮춰 출발한다 (거부 한계 %.3f m, 자세는 다시 심지 않는다)'
                 % (cost, limit, grace, hard, hard))
    return True


def cov_heading(node, pose=None):
    """The path direction the covariance is judged in."""
    idx = getattr(node, 'nearest_idx', None)
    heading = getattr(node, 'path_heading', None)
    if heading is None:
        return 0.0
    if idx is not None and getattr(node, 'initialized', False):
        return float(heading[int(idx) % len(heading)])
    p = pose if pose is not None else getattr(node, 'pose', None)
    if p is None:
        return 0.0
    try:
        d = np.hypot(node.path_xy[:, 0] - p[0], node.path_xy[:, 1] - p[1])
        return float(heading[int(np.argmin(d))])
    except (AttributeError, IndexError, TypeError):
        return float(p[2])


def cov_gate_ok(cov, cov_xy, heading, across_max, yaw_max, along_max):
    """Whether localization may drive. Returns (ok, along, across).

    Lateral error and every collision margin follow the ACROSS component and
    yaw, so those keep the old limit. Uncertainty along the corridor costs lap
    counting and corner timing, not clearance, and the laser cannot resolve it
    in a corridor, so it gets a wider limit instead of a stop.
    """
    if cov is None:
        return None, None, None
    values = (float(cov[0]), float(cov[1]), float(cov[2]), float(cov_xy or 0.0))
    if not all(math.isfinite(v) for v in values):
        return False, None, None
    along, across = cov_along_across(cov[0], cov[1], cov_xy or 0.0, heading)
    ok = (across <= float(across_max) and along <= float(along_max)
          and float(cov[2]) <= float(yaw_max))
    return bool(ok), along, across


def track_has_moved(track, disp_m=0.30):
    """A track that moved is a car, and a car is never forgotten as a ghost."""
    return bool(not getattr(track, 'static', False)
                or float(getattr(track, 'displacement', 0.0)) > float(disp_m)
                or getattr(track, 'motion_hint', False))


def vehicle_snapshot(tracks, now, size_m, disp_m=0.30):
    """Tracks that have moved, with how long each has been standing still.

    Size is a poor test for a car: the real lidar sees a corner of a rival and
    reports 0.2-0.5 m frame to frame, so a size threshold flickers. Having
    moved is the honest signal - scenery never does.
    """
    out = []
    for tr in tracks:
        if not getattr(tr, 'confirmed', False):
            continue
        try:
            big = max(float(tr.size[0]), float(tr.size[1]))
        except (TypeError, IndexError, ValueError):
            continue
        if big < float(size_m):
            continue
        if not track_has_moved(tr, disp_m):
            continue
        slow = getattr(tr, 'slow_since', None)
        stopped = 0.0
        if getattr(tr, 'static', False) and slow is not None:
            stopped = max(0.0, float(now) - float(slow))
        out.append((float(tr.x[0]), float(tr.x[1]), big, stopped))
    return tuple(out)


def vehicle_ahead(pose, vehicles, half_width, range_m, moved_s, size_m=0.0):
    """A car that moved within moved_s and sits in the corridor ahead."""
    c, sn = math.cos(pose[2]), math.sin(pose[2])
    for vx, vy, big, stopped in vehicles or ():
        if big < float(size_m) or stopped >= float(moved_s):
            continue
        dx, dy = vx - pose[0], vy - pose[1]
        x = dx * c + dy * sn
        y = -dx * sn + dy * c
        if 0.0 < x <= float(range_m) and abs(y) <= half_width + 0.5 * big:
            return True
    return False


def forward_scan_clear(pose, pts, half_width, front_m, reach=3.0):
    """Free distance straight ahead measured from the scan alone, no map."""
    if pose is None or pts is None or not len(pts):
        return None
    rel = np.asarray(pts, dtype=float) - np.asarray(pose[:2], dtype=float)
    c, sn = math.cos(pose[2]), math.sin(pose[2])
    x = rel[:, 0] * c + rel[:, 1] * sn
    y = -rel[:, 0] * sn + rel[:, 1] * c
    ahead = (x > 0.0) & (np.abs(y) <= half_width)
    if not bool(ahead.any()):
        return float(reach)
    return float(max(0.0, x[ahead].min() - front_m))


def plan_age_of(snap, now):
    if snap is None or snap.scan_t is None:
        return None
    return max(now-snap.scan_t,now-snap.pose_t if snap.pose_t is not None else float('inf'))


def resolve_speed(v_plan, v_min, v_gain, stop_reasons):
    if stop_reasons:
        return 0.0
    return max(v_plan, v_min) * v_gain


def decide_speed(st):
    required = ('v_arc','speed_max','plan_cap','v_min','v_gain','tf_age')
    if (any(not math.isfinite(float(st[k])) for k in required)
            or (st['dyn_cap'] is not None and not math.isfinite(float(st['dyn_cap'])))):
        return 0., ['nonfinite_input']
    reasons = []
    v = min(st['v_arc'], st['speed_max'])
    recovering = bool(st['rejoining']) and bool(st['rejoin_reachable'])
    if not recovering:
        v = min(v, st['plan_cap'])
        if st['plan_cap'] <= 1e-6:
            reasons.append('blocked')
    if st['dyn_cap'] is not None:
        v = min(v, st['dyn_cap'])
    if st['dyn_action'] == 'stop':
        reasons.append('dynamic_stop')
    if st['tf_age'] > st['tf_slow']:
        v *= st['tf_slow_factor']
    if st['tf_age'] > st['tf_stop']:
        reasons.append('sensor_stale')
    pa = st['plan_age']
    if pa is None:
        reasons.append('no_plan')
    elif pa > st['plan_stop_after']:
        reasons.append('plan_stale')
    elif pa > st['plan_slow_after']:
        v *= st['plan_slow_factor']
    if st['scan_age'] is not None and st['scan_age'] > st['scan_stop_after']:
        reasons.append('scan_stale')
    if st['rejoining']:
        v = min(v, st['rejoin_speed'])
    if st['estop']:
        reasons.append('estop')
    if st['halted']:
        reasons.append('halted')
    speed = resolve_speed(v, st['v_min'], st['v_gain'], reasons)
    upper = st['speed_max']
    if not recovering:
        upper = min(upper, st['plan_cap'])
    if st['dyn_cap'] is not None:
        upper = min(upper, st['dyn_cap'])
    if st['rejoining']:
        upper = min(upper, st['rejoin_speed'])
    return max(0., min(speed, upper)), reasons


def finite_cmd(v, omega):
    if not (math.isfinite(v) and math.isfinite(omega)):
        return 0.0, 0.0, False
    return float(v), float(omega), True


def lap_time_floor(path_len, speed_max, fraction):
    values = (path_len, speed_max, fraction)
    if not all(math.isfinite(float(v)) for v in values) or speed_max <= 0. or path_len <= 0.:
        return 0.
    return float(max(0., fraction) * path_len / speed_max)


def apply_speed_cap(mode_speed, cap):
    mode_speed = float(mode_speed)
    if cap is None:
        return mode_speed
    cap = float(cap)
    if not math.isfinite(cap) or cap <= 0. or cap > mode_speed + 1e-9:
        raise ValueError('--speed-cap %r must lie in (0, %.3f]; it only lowers the mode limit'
                         % (cap, mode_speed))
    return min(mode_speed, cap)


def resolve_mode_speed(mode, limits, cap):
    mode_speed = float(mode.get('speed_max', limits.get('speed_max_mps', 1.0)))
    try:
        return apply_speed_cap(mode_speed, cap)
    except ValueError as exc:
        raise SystemExit(str(exc))


def scan_is_usable(msg):
    # +inf is a valid no-return beam. NaN, -inf, zero and malformed geometry
    # cannot turn a blind lidar into an obstacle-free fresh plan.
    geometry=(msg.angle_min,msg.angle_max,msg.angle_increment,msg.range_min,msg.range_max)
    if (not all(math.isfinite(v) for v in geometry) or len(msg.ranges)<3
            or abs(msg.angle_increment)<1e-8 or msg.range_min<0.
            or msg.range_max<=msg.range_min):
        return False
    if abs(msg.angle_max-msg.angle_min-(len(msg.ranges)-1)*msg.angle_increment) > 2*abs(msg.angle_increment):
        return False
    values=np.asarray(msg.ranges)
    usable=np.isposinf(values) | (np.isfinite(values) & (values>msg.range_min)
                                 & (values<=msg.range_max))
    return bool(usable.mean()>=.2)


def rejoin_why_add(node, key):
    why = getattr(node, 'rejoin_why', None)
    if why is None:
        why = {}
        try:
            node.rejoin_why = why
        except AttributeError:
            return
    why[key] = why.get(key, 0) + 1


def vehicle_status_issues(status, received_t, now, cfg, manual_mode=False):
    check=cfg.get('race',{}).get('selfcheck',{})
    if status is None:
        if manual_mode or not check.get('require_limo_status',True):
            return []
        return ['vehicle_status_missing']
    issues=[]
    if received_t is None or now-received_t>1.:
        issues.append('vehicle_status_stale')
    if (not manual_mode and getattr(status,'motion_mode',None)
            !=cfg.get('limo_status',{}).get('ackermann_motion_mode',1)):
        issues.append('wrong_motion_mode')
    want_cm=cfg.get('limo_status',{}).get('command_control_mode',1)
    if not manual_mode and getattr(status,'control_mode',want_cm)!=want_cm:
        issues.append('remote_control_on')
    if getattr(status,'error_code',0):
        issues.append('vehicle_error')
    battery=getattr(status,'battery_voltage',None)
    if battery is not None and (not math.isfinite(float(battery)) or
                               float(battery)<float(check.get('battery_min_v',10.))):
        issues.append('battery_untrusted')
    return issues


class RaceNodeReal(Node):
    def __init__(self, session, args, bundle):
        super().__init__('race_node_real')
        if session.sim:
            self.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.session = session
        self.args = args
        self.manual_mode = bool(getattr(args, 'manual_mode_confirmed', False))
        self.cb_control = MutuallyExclusiveCallbackGroup()
        self.cb_sensor = MutuallyExclusiveCallbackGroup()
        self.cb_plan = MutuallyExclusiveCallbackGroup()
        self.plan_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.out_lock = threading.Lock()
        self.halted = False
        self.start_time = None
        self.events = []
        self.last_cmd = None
        self.last_scan_t = None
        self.scan_usable = None
        self.pending_scans = deque(maxlen=4)
        self.scan_tf_wait_s = 0.3
        self.stop_reasons = []
        self.nonfinite_blocked = 0
        cfg = session.cfg
        self.cfg = cfg
        topics = cfg.get('topics', {})
        rc = cfg.get('race', {})
        ctl = rc.get('control', {})
        tfc = rc.get('tf', {})
        self.ocfg = rc.get('obstacles', {})
        self.sck = rc.get('selfcheck', {})
        mode = rc.get('modes', {}).get(args.mode, {})

        self.body_half = float(cfg.get('body', {}).get('half_width_plan_m', 0.155))
        self.speed_cap = getattr(args, 'speed_cap', None)
        self.speed_max = resolve_mode_speed(mode, cfg.get('limits', {}), self.speed_cap)
        self.a_lat_mode = float(mode.get('a_lat_max', cfg.get('limits', {}).get('a_lat_max', 1.4)))
        self.rate_hz = float(ctl.get('rate_hz', 30.0))
        self.ld_base = float(ctl.get('lookahead_base', 0.20))
        self.ld_gain = float(ctl.get('lookahead_gain', 0.30))
        self.kappa_max = float(ctl.get('kappa_max', 2.0))
        self.kappa_rate = float(ctl.get('kappa_rate_limit', 5.0))
        self.lat_i_gain = float(ctl.get('lat_i_gain', 0.08))
        self.lat_i_clamp = float(ctl.get('lat_i_clamp', 0.15))
        self.lat_i_leak = float(ctl.get('lat_i_leak_s', 2.0))
        self.v_gain = float(ctl.get('speed_cmd_gain', 1.0))
        self.v_min = float(ctl.get('v_min', 0.10))
        self.tf_slow = float(tfc.get('slow_after_s', 0.2))
        self.tf_stop = float(tfc.get('stop_after_s', 0.5))
        self.tf_slow_factor = float(tfc.get('slow_factor', 0.4))

        self.path_xy = bundle['path_xy']
        self.path_heading = bundle['path_heading']
        self.path_normals = bundle['path_normals']
        self.left_b = bundle['left_b']
        self.right_b = bundle['right_b']
        self.n_path = len(self.path_xy)
        ds = bundle['path_ds']
        self.path_s = np.concatenate([[0.0], np.cumsum(ds)])[:-1]
        self.path_len = float(ds.sum())
        self.lap_min_fraction = float(ctl.get('lap_min_fraction', 0.5))
        self.lap_min_s = lap_time_floor(self.path_len, self.speed_max, self.lap_min_fraction)
        self.laps_rejected = []
        base_speed = np.asarray(bundle['path_speed'], dtype=np.float64)
        a_lat_path = float(bundle['meta'].get('a_lat_max', self.a_lat_mode) or self.a_lat_mode)
        scale = math.sqrt(max(self.a_lat_mode, 1e-6) / max(a_lat_path, 1e-6))
        self.path_speed = np.minimum(base_speed * scale, self.speed_max)
        self.localization_field = bundle['field']
        self.field = bundle.get('fixed_field', self.localization_field)
        self.meta = bundle['meta']

        mean_ds = self.path_len / self.n_path
        o = self.ocfg
        self.avoid_enable = bool(o.get('enable', True)) and not args.no_avoid
        self.obs_range = float(o.get('range_m', 4.0))
        self.wall_ignore = float(o.get('wall_ignore_m', 0.15))
        self.obs_need = self.body_half + float(o.get('margin_m', 0.20))
        self.obs_need_max = self.body_half + float(o.get('margin_max_m', 0.28))
        self.obs_need_reserve = float(o.get('margin_reserve_m', 0.05))
        self.wall_margin = float(o.get('wall_margin_m', 0.05))
        self.obs_detect_pad = float(o.get('detect_pad_m', 0.25))
        self.obs_memory = float(o.get('memory_s', 3.0))
        self.obs_min_hits = int(o.get('min_hits', 2))
        self.obs_cell = float(o.get('cell_m', 0.05))
        self.obs_shortfall = float(o.get('shortfall_m', 0.25))
        self.obs_ray_step = float(o.get('ray_step_m', 0.025))
        self.use_ray_shortfall = bool(o.get('use_ray_shortfall', False))
        self.obs_max_cells = int(o.get('max_cells', 120))
        self.obs_untrusted_speed = min(float(o.get('untrusted_speed', 0.35)), self.speed_max)
        self.obs_untrusted = False
        self.ramp_in_pts = max(2, int(round(float(o.get('ramp_in_m', 2.5)) / mean_ds)))
        self.ramp_out_pts = max(2, int(round(float(o.get('ramp_out_m', 1.5)) / mean_ds)))
        self.n_ahead = int(round(self.obs_range / mean_ds)) + self.ramp_in_pts
        self.gap_pts = max(2, int(round(0.5 / mean_ds)))
        self.lat_pts = max(1, int(round(float(o.get('lat_window_m', 0.35)) / mean_ds)))
        self.avoid_speed = min(float(o.get('speed_max', 1.0)), self.speed_max)
        self.avoid_speed_min = min(float(o.get('speed_min', 1.0)), self.speed_max)
        self.avoid_slack = float(o.get('slack', 0.0))
        self.avoid_slack_ref = float(o.get('slack_ref', 0.0))
        self.narrow_pad = float(o.get('narrow_pad', 0.0))
        self.narrow_speed = min(float(o.get('narrow_speed', 1.0)), self.speed_max)
        self.narrow_pts = max(1, int(round(float(o.get('narrow_window_m', 1.0)) / mean_ds)))
        self.ramp_in_narrow_pts = int(round(float(o.get('ramp_in_narrow_m', 0.0)) / mean_ds))
        self.narrow_gate = float(o.get('narrow_gate', 0.25))
        self.obs_hold_pts = int(round(float(o.get('hold_m', 0.0)) / mean_ds))
        self.tight_slack = float(o.get('tight_slack', 0.0))
        self.obs_cells = {}
        self.offset_full = np.zeros(self.n_path)
        self.speed_cap_full = np.full(self.n_path, self.speed_max)
        self.avoiding = False
        self.obs_count = 0
        self.last_obs_log = 0.0

        o2 = rc.get('obs2', {})
        self.o2 = o2
        body_sim = bool(session.sim)
        self.body_len = float(cfg.get('body', {}).get(
            'sim_length_m' if body_sim else 'length_m', 0.322))
        self.body_wid = float(cfg.get('body', {}).get(
            'sim_width_m' if body_sim else 'width_m', 0.220))
        self.log_init = ('body footprint %.3f x %.3f m (%s)'
                         % (self.body_len, self.body_wid,
                            'simulator model' if body_sim else 'real vehicle'))
        self.aligner = ob.ScanAligner(self.localization_field, o2.get('align', {}))
        self.reloc_cfg = rz.config((rc.get('localization', {}) or {}).get('search', {}))
        self.reloc_inside = None
        self.match_max = float(self.sck.get('match_max_m', 0.14))
        self.match_wait_s = float(self.sck.get('match_wait_s', 180.0))
        _dg = self.sck.get('degraded_start', {}) or {}
        self.degraded_enable = bool(int(_dg.get('enable', 1)))
        self.degraded_grace_s = float(_dg.get('grace_s', 10.0))
        self.match_hard = start_match_hard(_dg.get('hard_m', 0.35))
        self.degraded_since = None
        self.degraded_match = None
        self.degraded_logged = False
        self.match_cost = None
        self.match_beams = 0
        self._match_log = 0.0
        self._match_seen_bad = False
        self.tracker = ob.Tracker(o2.get('track', {}))
        self.free_gap_beams = int(o2.get('track', {}).get('free_gap_beams', 2))
        self.mapped_obstacles = ob.MappedObstacles(bundle.get('mapped_obstacles', ()),
                                                   self.field.resolution)
        _tr = o2.get('track', {})
        self.vehicle_hold_s = float(_tr.get('vehicle_hold_s', 0.8))
        self.vehicle_hold_size_m = float(_tr.get('vehicle_hold_size_m', 0.30))
        self.vehicle_hold_range_m = float(_tr.get('vehicle_hold_range_m', 1.5))
        self.vehicle_hold_disp_m = float(_tr.get('vehicle_hold_disp_m', 0.12))
        self.vehicle_hold_events = 0
        self._veh_hold_log = 0.0
        self.planner_kind = 'frenet'
        body_shape = {'length': self.body_len, 'width': self.body_wid}
        fcfg = dict(o2.get('frenet', {}))
        fcfg.setdefault('kappa_max', ctl.get('kappa_max', 2.0))
        fcfg.setdefault('a_lat_max', self.a_lat_mode)
        fcfg.setdefault('a_long_max', cfg.get('limits', {}).get('a_long_max', 0.6))
        self.planner = fp.FrenetPlanner(self.field, bundle, fcfg, body_shape,
                                        plan_cfg=o2.get('plan', {}))
        rcfg = o2.get('rollout', {})
        self.rollout_enable = bool(rcfg.get('enable', True))
        ctl_roll = dict(ctl)
        ctl_roll['lookahead_min'] = float(ctl.get('lookahead_min_m', 0.12))
        ctl_roll['avoid_control'] = dict(o2.get('avoid_control', {}))
        self.checker = ob.TrajectoryChecker(
            bundle, self.field, ctl_roll,
            {'length': self.body_len, 'width': self.body_wid}, rcfg)
        if self.rollout_enable:
            self.planner.attach_checker(self.checker)
        ac = o2.get('avoid_control', {})
        self.ld_min = float(ctl.get('lookahead_min_m', 0.12))
        self.ld_floor_enable = bool(ctl.get('lookahead_floor_enable', False))
        self.ld_floor = float(ctl.get('lookahead_floor_m', 0.35))
        bc = o2.get('blocked_creep', {}) or {}
        self.bcreep_enable = bool(int(bc.get('enable', 1)))
        self.bcreep_after_s = float(bc.get('after_s', 1.0))
        self.bcreep_speed = float(bc.get('speed_mps', 0.1))
        self.bcreep_scan_clear = float(bc.get('scan_clear_m', 0.30))
        self.bcreep_max_s = float(bc.get('max_s', 10.0))
        self.bcreep_progress_m = float(bc.get('progress_m', 0.15))
        self.bcreep_vehicle_skip = bool(int(bc.get('vehicle_skip', 1)))
        self.bcreep_vehicle_moved_s = float(bc.get('vehicle_moved_s', 5.0))
        self.bcreep_vehicle_range = float(bc.get('vehicle_range_m', 2.0))
        self.bcreep_vehicle_size = float(bc.get('vehicle_size_m', 0.20))
        self.bcreep_vehicle_disp = float(bc.get('vehicle_moved_disp_m', 0.30))
        _tk = o2.get('track', {}) or {}
        self.treset_after_s = float(_tk.get('blocked_reset_after_s', 3.0))
        self.treset_grace_s = float(_tk.get('blocked_reset_grace_s', 2.0))
        self.treset_max = int(_tk.get('blocked_reset_max', 3))
        self.treset_requested = False
        self.treset_events = 0
        self.treset_requests = 0
        self.treset_last = 0.0
        self.treset_applied = 0
        self.treset_dropped = 0
        self.cov_along = None
        self.cov_across = None
        self.bcreep_blocked_since = None
        self.bcreep_since = None
        self.bcreep_from = None
        self.bcreep_gave_up = False
        self.bcreep_active = False
        self.bcreep_events = 0
        self.bcreep_seconds = 0.0
        self.bcreep_refused = {}
        self.bcreep_min_obs_clear = float('inf')
        self.bcreep_min_scan_clear = float('inf')
        self.bcreep_scan_clear_now = None
        self.bcreep_last_log = 0.0
        rj = o2.get('rejoin', {})
        self.proj_back = int(rj.get('project_back_idx', 6))
        self.proj_fwd = int(rj.get('project_forward_idx', 46))
        self.rejoin_trigger = float(rj.get('trigger_lat_err_m', 0.35))
        self.rejoin_trigger_hold_s = float(rj.get('trigger_hold_s', 1.0))
        self._rejoin_hi_since = None
        self.rejoin_clear = float(rj.get('clear_lat_err_m', 0.15))
        self.rejoin_clear_heading = float(rj.get('clear_heading_err_rad', .25))
        self.rejoin_speed = float(rj.get('speed_mps', 0.3))
        # 12-14: prefer a target the car reaches nearly parallel to the path, so
        # the planner can take over without a turn sharper than the steering.
        self.rejoin_arrive_max = float(rj.get('arrive_heading_max_rad', 0.35))
        self.rejoin_ld = float(rj.get('lookahead_m', 0.22))
        self.rejoin_search_m = float(rj.get('search_ahead_m', 3.0))
        self.rejoin_horizon = float(rj.get('rollout_horizon_s', 5.0))
        self.rejoin_dt = float(rj.get('rollout_dt_s', 0.05))
        self.rejoin_budget_s = max(1e-3, float(rj.get('search_budget_ms', 20.0)) / 1000.0)
        self.wall_creep_after_s = float(rj.get('wall_creep_after_s', 2.0))
        self.wall_creep_speed = float(rj.get('wall_creep_speed_mps', 0.15))
        self.wall_creep_events = 0
        self.rejoin_creep = False
        self.rejoin_handover_s = float(rj.get('handover_after_s', 3.0))
        self.rejoin_suppress_s = float(rj.get('suppress_s', 2.0))
        self.rejoin_suppressed_until = 0.0
        self.rejoin_giveups = 0
        self.rejoin_margin = float(rj.get('footprint_clear_m', 0.03))
        self.rejoin_obs_margin = float(rj.get('obstacle_clear_m', 0.10))
        self.rejoin_rejects = 0
        self.rejoin_rejects_total = 0
        self.rejoin_obs_pts = np.empty((0, 2))
        self.rejoin_snap_off = None
        self.body_obs_clr = float('inf')
        self.rejoin_state = 'off'
        self.rejoin_armed = True
        self.rejoin_cursor = 1
        self.rejoin_cursor_resumes = 0
        _rs = cfg.get('race', {}).get('localization', {}).get('reseed', {})
        self.reseed_cfg = dict(_rs)
        self.reseed_events = 0
        self.reseed_last = 0.0
        self.recover_events = 0
        self.recover_failed = 0
        self.recover_seconds = 0.0
        self.recover_last = None
        self._recover_place = None
        self._recover_fails = 0
        self._recover_capped = False
        self.pre_cfg = dict((rc.get('localization', {}) or {}).get('pre_corner', {}) or {})
        self.narrow_width = float(cfg.get('limits', {}).get('track_width_narrow_m', 1.05))
        self.narrow_kappa = float(cfg.get('limits', {}).get('track_kappa_narrow', 0.6))
        self.pre_fix_events = 0
        self.pre_fix_refused = 0
        self._pre_corner_idx = None
        self._pre_tries = 0
        self._pre_last = float('-inf')
        self._pre_pending = False
        self.untrusted_since = None
        self.last_trusted_pose = None
        self.rejoin_block_s = float(rj.get('block_handover_s', 1.5))
        self.rejoin_handovers = 0
        self.rejoin_events = []
        self.rejoin_target = None
        self.detect_first = []
        self.detect_confirm = []
        self.detect_pairs = []
        self.depart_events = []
        self.max_lat_err_seen = 0.0
        mo = o2.get('motion', {})
        self.motion_window = float(mo.get('window_s', 1.0))
        self.motion_eps = float(mo.get('min_move_m', 0.04))
        self.motion_speed_eps = float(mo.get('min_speed_mps', 0.03))
        self.motion_hist = []
        self.moved_window_m = -1.0
        self.tick_prev = None
        self.tick_dt = 0.0
        self.tick_dt_max = 0.0
        self.tick_late = 0
        self.tick_hist = []
        self.rejoin_blocked_since = None
        self.rejoin_why = {k: 0 for k in ('wall_cell', 'behind', 'kappa', 'path_clear',
                                          'future_clear', 'budget', 'arrive_heading')}
        self.rejoin_blocked_s_max = 0.0
        self.av_ld_min = float(ac.get('lookahead_min_m', self.ld_min))
        self.av_ld_base = float(ac.get('lookahead_base_m', self.ld_base))
        self.av_ld_gain = float(ac.get('lookahead_gain', self.ld_gain))
        self.av_lat_i_gain = float(ac.get('lat_i_gain', self.lat_i_gain))
        self.av_lat_i_clamp = float(ac.get('lat_i_clamp', self.lat_i_clamp))
        self.plan_clear_gap = []
        self.relax_min_obs_clear = {}
        pl = o2.get('plan_age', {})
        self.plan_slow_after = float(pl.get('slow_after_s', 0.6))
        self.plan_stop_after = float(pl.get('stop_after_s', 1.5))
        self.scan_stop_after = float(pl.get('scan_stop_after_s', 1.0))
        self.plan_slow_factor = float(pl.get('slow_factor', 0.4))
        self.plan_stamp = None
        self.plan = None
        self.pose_t = None
        self.pose = None
        self.planning_input = None
        self.plan_age_now = 0.0
        self.plan_age_max = 0.0
        self.plan_slowdown = max(1, int(getattr(args, 'plan_slowdown', 1) or 1))
        self.ctl_dt_max = 0.0
        self.ctl_late_count = 0
        self.tf_age_max = 0.0
        self.scan_cb_overruns = 0
        self.rtf = 0.0
        self.rtf_min = 9.9
        self.sim_t = None
        self.sim_wall = None
        self.amcl_ms = 0.0
        self.amcl_ms_max = 0.0
        self.amcl_last_wall = None
        self.amcl_count = 0
        self.go_pending = False
        self._converge_since = None
        self._converge_t0 = None
        self._converge_log = 0.0
        if session.sim:
            self.create_subscription(Clock, '/clock', self.on_clock, SENSOR,
                                     callback_group=self.cb_sensor)
        self.dynguard = ob.DynamicGuard(
            bundle, o2.get('dynamic', {}),
            {'length': self.body_len, 'width': self.body_wid})
        self.checker.predictor = self.dynguard.predictor
        self.dyn_enable = bool(o2.get('dynamic', {}).get('enable', True))
        self.dyn_steer = bool(o2.get('dynamic', {}).get('steer_around', True))
        self.dyn_same_cos = float(o2.get('dynamic', {}).get('same_dir_cos', 0.6))
        self.wall_base = float(o2.get('wall_base_m', 0.12))
        self.ignore_behind_m = float((o2.get('dynamic', {}) or {}).get('ignore_behind_m', -1.0))
        self.ignore_behind_side_m = float((o2.get('dynamic', {}) or {}).get('ignore_behind_side_m', 0.15))
        # Final command check budget.  12 ms fits the PRO (Orin); the LIMO1's Jetson
        # Nano runs out of it on nearly every tick ('final command trajectory timed
        # out', 2026-12-13), so its config raises it.
        self.guard_budget_s = float(o2.get('final_guard_budget_s', 0.012))
        self.behind_ignored = 0
        self.wall_cap = float(o2.get('wall_cap_m', 0.60))
        self.yaw_sigma_floor = float(o2.get('yaw_sigma_floor_rad', 0.0175))
        self.yaw_sigma_max = float(o2.get('yaw_sigma_max_rad', 0.0698))
        self.range_cfg = o2.get('range_from_speed', {})
        self.confirm_frames = int(o2.get('confirm_frames', 3))
        self.confirm_window = float(o2.get('confirm_window_s', 0.8))
        self.cluster_link = int(o2.get('cluster_link_cells', 1))
        self.cluster_min = int(o2.get('cluster_min_points', 3))
        self.ghost_events = 0
        self.ghost_avoid_events = 0
        self.align_log = []
        self.last_align = {'dx': 0.0, 'dy': 0.0, 'dyaw': 0.0, 'quality': 0.0}
        self.yaw_sigma = self.yaw_sigma_floor
        self.cur_detect_range = float(self.range_cfg.get('max_m', 4.0))
        self.plan_info = []
        self.dyn = {'action': 'none', 'min_clear': float('inf'), 'speed_cap': None,
                    'track_id': None, 'kind': None}
        self.dyn_stop_since = None
        self.obs_clear_now = float('inf')
        self.wall_clear_now = float('inf')
        self.scan_ms = 0.0
        self.plan_ms = 0.0
        self.scan_ms_max = 0.0
        self.scan_ms_sum = 0.0
        self.scan_ms_n = 0
        self._banner_done = False
        self.banner_after_s = float(self.sck.get('status_banner_after_s', 10.0))
        self.plan_ms_max = 0.0
        self.loop_dt = 0.0
        self.idx_jump = 0
        self.scan_valid_frac = 0.0
        self.scan_below_min = 0
        self.scan_near_m = 0.0
        self.body_wall_clr = 0.0
        self.relax_stage_now = 0
        self.n_tracks = 0
        self.n_static = 0
        self.n_dynamic = 0

        self.standstill_log_s = float(self.sck.get('standstill_log_s', 4.5))
        self.path_progress_m = 0.0
        self.last_prog_idx = None
        self.last_prog_t = None
        self.stop_run_start = None
        self.max_stop_s = 0.0

        self.buf = Buffer()
        self.listener = TransformListener(self.buf, self, spin_thread=False)
        self.cmd_pub = self.create_publisher(Twist, topics.get('cmd_vel', '/cmd_vel'), 10)
        self.path_pub = self.create_publisher(Path, '/race_path', LATCHED)
        self.local_pub = self.create_publisher(Path, '/local_path', 10)
        self.obs_pub = self.create_publisher(Marker, '/obstacles', 10)
        self.viz_period = (1.0 / float(rc.get('viz', {}).get('rate_hz', 2.0))
                           if float(rc.get('viz', {}).get('rate_hz', 2.0)) > 0.0 else 0.0)
        self._viz_last = 0.0
        self.viz_skipped = 0
        self.create_subscription(LaserScan, topics.get('scan', '/scan'), self.on_scan, SENSOR,
                                 callback_group=self.cb_plan)
        self.create_subscription(Bool, '/race/estop', self.on_estop, 10)
        self.create_subscription(Bool, '/race/go', self.on_go, 10)
        self.create_subscription(Bool, '/race/repose', self.on_repose, 10)
        self.state_pub = self.create_publisher(String, '/race/state', 10)
        self.state_pub_t = float('-inf')
        self.nomotion_client = self.create_client(Empty, '/request_nomotion_update',
                                                  callback_group=self.cb_sensor)
        self.nomotion_future = None
        self.nomotion_last = float('-inf')
        self.odom_topic = bundle['odom_topic']
        self.create_subscription(Odometry, self.odom_topic, self.on_odom, SENSOR,
                                 callback_group=self.cb_sensor)
        self.create_subscription(TFMessage, '/tf', self.on_tf, SENSOR,
                                 callback_group=self.cb_sensor)

        self.status_type = None
        self.status = None
        self.last_status_t = None
        self.vehicle_state = (None,None)
        self.status_count = 0
        self._status_retry_t = float('-inf')
        self.ensure_status_subscription()

        self.gt = None
        self.gt_count = 0
        self.T_map_gt = bundle.get('T_map_gt')
        if args.sim and args.gt_topic:
            self.create_subscription(Odometry, args.gt_topic, self.on_gt, SENSOR)

        self.scan = None
        self.scan_count = 0
        self.scan_t0 = None
        self.odom = None
        self.odom_count = 0
        self.last_odom_t = None
        self.v_meas = 0.0
        self.lidar_x = float(cfg.get('body', {}).get('lidar_x_m', 0.124))
        self.lidar_y = 0.0
        self.lidar_from_tf = False
        self.lidar_yaw = 0.0
        self.lidar_frame = None
        self.scan_tf_missing = 0
        self.tf_watch = {}
        for pair in (('odom', 'base_link'), ('map', 'odom')):
            self.tf_watch[pair] = {'count': 0, 'last': None, 'bad': 0}

        self.state = 'wait'
        self.estop = False
        self.started = False
        self.rc_estop_events = 0
        self.restart_fix = 'passed'
        self.restart_fix_t = 0.0
        self.restart_fix_ok = 0
        self.restart_fix_refused = 0
        self.repose_ok = 0
        self.repose_refused = 0
        self.repose_why = ''
        self.lap_count = 0
        self.lap_start = None
        self.progress = 0
        self.nearest_idx = 0
        self.initialized = False
        self.kappa_prev = 0.0
        self.lat_i = 0.0
        self.last_ctl = None
        self.stopped_since = None
        self.last_progress_t = None
        self.rows = []
        self.exam_log = bool(getattr(args, 'exam_log', False))
        self._slim_t = float('-inf')
        self._slim_key = None
        self.laps = []
        self.loc_err = []
        self.lat_abs = []
        self.lap_lat_abs = []
        self.finished = False
        self.exit_reason = None
        self.kb = Keyboard(args.yes)
        self.kb.start()
        self.publish_path()
        self.scan_timer = self.create_timer(0.02, self.process_pending_scan,
                                            callback_group=self.cb_plan)
        self.timer = self.create_timer(1.0 / self.rate_hz, self.control_step,
                                       callback_group=self.cb_control)

    def log(self, msg):
        print(msg, flush=True)
        self.events.append({'t': self.run_time(), 'msg': msg})

    def run_time(self):
        return 0.0 if self.start_time is None else time.time() - self.start_time

    def status_line(self, tag):
        cov = self.localization_cov()
        last = self.recover_last or {}
        return ('%s: scan %.1f / %.1f ms mean/max, plan_age max %.3f s, cov %s, align %s, '
                'recovery %d ok / %d refused in %.1f s, pre-corner %d ok / %d refused, '
                '리모컨 비상정지 %d회, 재정합 %d통과 / %d거부%s'
                % (tag, self.scan_ms_sum / max(self.scan_ms_n, 1), self.scan_ms_max,
                   self.plan_age_max,
                   'none' if cov is None else '%.4f/%.4f/%.4f' % cov,
                   getattr(self.aligner, 'cpp_backend', 'python'),
                   self.recover_events, self.recover_failed, self.recover_seconds,
                   self.pre_fix_events, self.pre_fix_refused,
                   self.rc_estop_events, self.restart_fix_ok, self.restart_fix_refused,
                   '' if not last else ' (last %s at %.3f m)'
                   % (last.get('fix'), last.get('cost', float('nan'))))
                + self.rejoin_status())

    def rejoin_status(self):
        why = {k: v for k, v in getattr(self, 'rejoin_why', {}).items() if v}
        if not why and not self.rejoin_blocked_s_max:
            return ''
        top = ', '.join('%s %d' % kv for kv in
                        sorted(why.items(), key=lambda kv: -kv[1])[:3])
        return (', 복귀 타깃 거부 %s, 최장 막힘 %.1f s'
                % (top or 'none', self.rejoin_blocked_s_max))

    def banner_once(self):
        if self._banner_done or self.start_time is None:
            return
        if self.run_time() < self.banner_after_s:
            return
        self._banner_done = True
        self.log(self.status_line('%.0f s' % self.banner_after_s))

    def on_clock(self, msg):
        t = msg.clock.sec + msg.clock.nanosec * 1e-9
        w = time.time()
        if self.sim_t is None:
            self.sim_t, self.sim_wall = t, w
        elif w > self.sim_wall + 0.5:
            dt_sim = t - self.sim_t
            dt_wall = w - self.sim_wall
            if dt_wall > 0:
                self.rtf = dt_sim / dt_wall
                self.rtf_min = min(self.rtf_min, self.rtf)
            self.sim_t, self.sim_wall = t, w

    def on_odom(self, msg):
        self.odom = msg
        self.odom_count += 1
        self.v_meas = float(msg.twist.twist.linear.x)
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        age=self.get_clock().now().nanoseconds*1e-9-stamp
        if math.isfinite(age) and -.1<=age<=.5:
            self.last_odom_t = time.time()-max(age,0.)

    def on_gt(self, msg):
        p = msg.pose.pose.position
        self.gt = [float(p.x), float(p.y), float(rl.yaw_from_quat(msg.pose.pose.orientation))]
        self.gt_count += 1

    def message_type_for(self, name):
        from rosidl_runtime_py.utilities import get_message
        return get_message(name)

    def ensure_status_subscription(self, now=None):
        if self.status_type is not None:
            return True
        now = time.time() if now is None else now
        if now - self._status_retry_t < 2.0:
            return False
        self._status_retry_t = now
        st = self.cfg.get('topics', {}).get('limo_status', '/limo_status')
        try:
            names = dict(self.get_topic_names_and_types())
            if st not in names or not names[st]:
                return False
            type_name = names[st][0]
            self.create_subscription(self.message_type_for(type_name), st,
                                     self.on_status, SENSOR)
        except Exception as exc:
            self.status_type = None
            if now - getattr(self, '_status_fail_log', float('-inf')) > 10.0:
                self._status_fail_log = now
                self.log('cannot subscribe to %s yet: %s: %s (source the limo_msgs overlay)'
                         % (st, type(exc).__name__, exc))
            return False
        self.status_type = type_name
        self.log('subscribed to %s (%s)' % (st, type_name))
        return True

    def on_status(self, msg):
        self.status = msg
        self.status_count += 1
        self.last_status_t = time.time()
        self.vehicle_state = (msg,self.last_status_t)

    def set_estop(self, engaged=None, source='keyboard'):
        with self.out_lock:
            want = not self.estop if engaged is None else bool(engaged)
            if want == self.estop:
                return
            # Disarm before releasing estop; no publish can interleave.
            self.started = False
            self.estop = want
            self.kappa_prev = 0.
            self.lat_i = 0.
            self.last_ctl = None
            self._publish_twist(0.0, 0.0)
        if not want:
            self.restart_fix = 'pending'
            self.treset_requested = True
            self.treset_events = 0
        self.log('estop %s from %s; clear 로 해제한 뒤 go 를 다시 친다'
                 % ('ENGAGED' if want else 'released', source))

    def on_estop(self, msg):
        self.set_estop(msg.data, '/race/estop')

    def remote_estop_if_needed(self, quality):
        if 'remote_control_on' not in quality or self.estop:
            return False
        self.rc_estop_events += 1
        self.set_estop(True, source='리모컨')
        self.log('리모컨 비상정지 %d회: control_mode=%s. 리모컨을 끄고 clear 다음 go'
                 % (self.rc_estop_events, getattr(self.status, 'control_mode', None)))
        return True

    def remote_blocked(self):
        if self.session.sim or self.manual_mode or self.status is None:
            return None
        want = int(self.cfg.get('limo_status', {}).get('command_control_mode', 1))
        cm = getattr(self.status, 'control_mode', None)
        if cm == want:
            return None
        return ('control_mode=%s: 리모컨을 끄면 1 로 돌아온다(bringup 재시작 불필요), 그 다음 go'
                % cm)

    def restart_pose_fix(self, force=False):
        if self.restart_fix == 'passed':
            return True
        now = time.time()
        if not force and now - self.restart_fix_t < 1.0:
            return False
        self.restart_fix_t = now
        pose = self.pose
        if pose is None or not getattr(self, 'scan_usable', False):
            if force:
                self.log('출발 거부: 재정합에 쓸 스캔·자세가 아직 없다. 잠시 뒤 go 를 다시 친다')
            return False
        prop, why, cost = self.verified_reseed_pose(pose, prefer_refine=True)
        if prop is None and getattr(self, 'degraded_match', None) is not None:
            self.restart_fix = 'passed'
            self.log('등급을 낮춘 출발: 재정합은 실패했지만 지도 일치 %.3f m 가 거부 한계 '
                     '%.3f m 안이다 (%s) — 자세를 다시 심지 않고 출발한다'
                     % (self.degraded_match, self.match_hard, why))
            return True
        if prop is None:
            if self.restart_fix != 'failed' or force:
                self.restart_fix_refused += 1
                self.log('출발 거부: 정지 자세 재정합 실패 (%s). 차를 통로 가운데 진행 방향으로 '
                         '놓고 go 를 다시 친다' % why)
            self.restart_fix = 'failed'
            return False
        self.reseed_pose(prop)
        self.restart_fix = 'passed'
        self.restart_fix_ok += 1
        self.log('정지 자세 재정합 통과: 지도 일치 %.3f m (한계 %.3f), %s — go 로 출발한다'
                 % (cost, self.match_max, why))
        return True

    def request_go(self, source='keyboard'):
        blocked = self.remote_blocked()
        if blocked is not None:
            self.log('go from %s ignored: %s' % (source, blocked))
            return False
        if self.initialized and not self.estop and not self.halted \
                and not self.started and not self.restart_pose_fix(force=True):
            return False
        pending = False
        with self.out_lock:
            can_start = not (self.started or self.estop or self.halted or not self.initialized)
            if can_start:
                self.started = True
            elif not self.initialized and not self.estop and not self.halted:
                self.go_pending = True
                pending = True
        if can_start:
            self.log('GO from %s' % source)
        elif pending:
            self.log('출발 신호를 받았다 (%s). 위치추정이 수렴한 뒤 출발한다' % source)
        elif not self.started:
            self.log('go from %s ignored (initialized=%s estop=%s halted=%s)'
                     % (source, self.initialized, self.estop, self.halted))
        return can_start

    def on_go(self, msg):
        if msg.data:
            self.request_go('/race/go')

    def search_pose_globally(self):
        msg = self.scan
        if msg is None or not getattr(self, 'scan_usable', False):
            self.repose_why = '쓸 수 있는 스캔이 없다'
            return None
        try:
            r = np.asarray(msg.ranges, dtype=np.float64)
            ang = msg.angle_min + np.arange(len(r)) * msg.angle_increment
            cfg = dict(self.reloc_cfg)
            cfg['range_max_m'] = min(float(cfg['range_max_m']), float(msg.range_max))
            if self.reloc_inside is None:
                self.reloc_inside = rz.inside_field(self.localization_field, cfg['cap_m'])
            out = rz.search(self.localization_field, self.path_xy, self.path_heading, r, ang,
                            (self.lidar_x, self.lidar_y, self.lidar_yaw), cfg,
                            inside=self.reloc_inside)
        except (ValueError, TypeError, AttributeError, IndexError) as exc:
            self.repose_why = 'search raised %s' % type(exc).__name__
            return None
        if not out['ok'] or out['pose'] is None:
            self.repose_why = out['why']
            return None
        return (tuple(float(v) for v in out['pose']), int(out['idx']),
                float(out['cost']), float(out['margin']))

    def request_repose(self, source='keyboard'):
        if self.started and not self.estop and not self.halted:
            self.log('위치 재설정 거부 (%s): 주행 중이다. stop 으로 세운 뒤 pose 를 친다' % source)
            return False
        pose = self.pose
        if pose is None or not getattr(self, 'scan_usable', False):
            self.repose_refused += 1
            self.log('위치 재설정 거부: 쓸 수 있는 스캔·자세가 아직 없다. 잠시 뒤 pose 를 다시 친다')
            return False
        prop, why, cost = self.verified_reseed_pose(pose, prefer_refine=True)
        if prop is not None:
            self.reseed_pose(prop)
            self.restart_fix = 'passed'
            self.repose_ok += 1
            self.log('위치 재설정 통과: 지도 일치 %.3f m (한계 %.3f), %s — go 로 출발한다'
                     % (cost, self.match_max, why))
            return True
        found = self.search_pose_globally()
        if found is None:
            self.repose_refused += 1
            self.log('위치 재설정 거부: %s. 차를 코너로 옮기고 pose 를 다시 치거나 '
                     'RViz 2D Pose Estimate 로 자리를 찍는다' % self.repose_why)
            return False
        self.reseed_pose(found[0])
        self.restart_fix = 'pending'
        self.repose_ok += 1
        self.log('위치 재설정: 레이저가 경로 %d 번 지점과 맞았다 (일치 %.3f m, 여유 %.3f m) '
                 '— 지도 일치를 보고 go 를 친다' % (found[1], found[2], found[3]))
        return True

    def on_repose(self, msg):
        if msg.data:
            self.request_repose('/race/repose')

    def publish_state(self, now):
        if now - self.state_pub_t < 0.5:
            return
        self.state_pub_t = now
        cmd = self.last_cmd or (0.0, 0.0)
        pose = self.pose
        m = String()
        m.data = ('degraded=%s state=%s started=%d estop=%d halted=%d finished=%d '
                  'initialized=%d laps=%d '
                  'cmd=%.2f,%.2f run_s=%.1f pose=%s'
                  % ('%.3f' % self.degraded_match if self.degraded_match is not None
                     else 'no',
                     self.state, self.started, self.estop, self.halted, self.finished,
                     self.initialized, self.lap_count, cmd[0], cmd[1], self.run_time(),
                     'none' if pose is None else '%.3f,%.3f,%.3f' % tuple(pose[:3])))
        self.state_pub.publish(m)

    def on_tf(self, msg):
        for tr in msg.transforms:
            key = (tr.header.frame_id.lstrip('/'), tr.child_frame_id.lstrip('/'))
            rec = self.tf_watch.get(key)
            if rec is None:
                continue
            stamp = tr.header.stamp.sec + tr.header.stamp.nanosec * 1e-9
            rec['count'] += 1
            if rec['last'] is not None and stamp <= rec['last'] - 1e-9:
                rec['bad'] += 1
            rec['last'] = stamp

    def map_pose(self):
        try:
            tr = self.buf.lookup_transform('map', 'base_link', rclpy.time.Time())
        except (LookupException, ConnectivityException, ExtrapolationException):
            return None, None
        t = tr.transform.translation
        pose = [float(t.x), float(t.y), float(rl.yaw_from_quat(tr.transform.rotation))]
        stamp = tr.header.stamp.sec + tr.header.stamp.nanosec * 1e-9
        now = self.get_clock().now().nanoseconds * 1e-9
        if not all(math.isfinite(v) for v in (*pose,stamp,now)):
            return None, None
        if now-stamp < -.1:
            return None,None
        return pose, max(0.0, now - stamp)

    def laser_pose_at(self, stamp):
        try:
            tr = self.buf.lookup_transform('map', 'base_link', stamp)
        except (LookupException, ConnectivityException, ExtrapolationException):
            return None
        q = tr.transform.rotation
        bx = float(tr.transform.translation.x)
        by = float(tr.transform.translation.y)
        byaw = yaw_from_quat(float(q.x), float(q.y), float(q.z), float(q.w))
        c, sn = math.cos(byaw), math.sin(byaw)
        return (bx + c * self.lidar_x - sn * self.lidar_y,
                by + sn * self.lidar_x + c * self.lidar_y,
                byaw + self.lidar_yaw)

    def resolve_lidar(self):
        if self.scan is None:
            return
        frame = self.scan.header.frame_id.lstrip('/')
        if not frame:
            return
        try:
            tr = self.buf.lookup_transform('base_link', frame, rclpy.time.Time())
        except (LookupException, ConnectivityException, ExtrapolationException):
            return
        self.lidar_x = float(tr.transform.translation.x)
        self.lidar_y = float(tr.transform.translation.y)
        q = tr.transform.rotation
        self.lidar_yaw = yaw_from_quat(float(q.x), float(q.y), float(q.z), float(q.w))
        self.lidar_frame = frame
        self.lidar_from_tf = True
        self.log('lidar frame "%s" at base_link + (%.4f, %.4f) m, yaw %+.4f rad '
                 'from /tf_static'
                 % (frame, self.lidar_x, self.lidar_y, self.lidar_yaw))

    def on_scan(self, msg):
        received = time.time()
        self.scan = msg
        self.scan_count += 1
        if self.scan_t0 is None:
            self.scan_t0 = received
        if not self.lidar_from_tf:
            self.resolve_lidar()
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        age = self.get_clock().now().nanoseconds * 1e-9 - stamp
        if not math.isfinite(age) or age < -0.1 or age > self.scan_stop_after:
            return
        scan_t = received - max(age, 0.0)
        if self.last_scan_t is not None and scan_t <= self.last_scan_t:
            return
        self.scan_usable=scan_is_usable(msg)
        if not self.scan_usable:
            return
        self.last_scan_t = scan_t
        if not self.initialized or not self.started or self.estop:
            self.pending_scans.clear()
            return
        if self.avoid_enable:
            self.pending_scans.append((msg, scan_t, received))

    def process_pending_scan(self):
        if not self.started or self.estop or self.halted or self.finished:
            self.pending_scans.clear()
            return
        while self.pending_scans:
            msg, scan_t, received = self.pending_scans[0]
            if time.time() - scan_t > self.scan_stop_after:
                self.pending_scans.popleft()
                continue
            lp = self.laser_pose_at(rclpy.time.Time.from_msg(msg.header.stamp))
            if lp is None:
                if time.time() - received < self.scan_tf_wait_s:
                    return
                self.scan_tf_missing += 1
                self.pending_scans.popleft()
                continue
            self.pending_scans.popleft()
            try:
                self.process_scan(msg, scan_t, lp)
            except Exception as exc:
                self.exit_reason = 'planner error: %s: %s' % (type(exc).__name__,exc)
                self.finished = True
                self.request_stop(self.exit_reason)
                traceback.print_exc()
            return

    def process_scan(self, msg, scan_t, lp):
        _t_scan0 = time.time()
        # Read the whole control state once. NumPy releases the GIL during
        # clustering; later independent reads could otherwise mix control ticks.
        state = self.planning_input
        if state is None:
            return
        pose,pose_t,_plan_idx,measured_v,_plan_kappa,_plan_lat_i = state
        if not math.isfinite(measured_v):
            return
        now = time.time()

        cov = self.localization_cov()
        yaw_sigma = self.yaw_sigma_floor
        if cov is not None and cov[2] == cov[2]:
            yaw_sigma = max(yaw_sigma, math.sqrt(max(cov[2], 0.0)))
        self.cur_detect_range = ob.detect_range(abs(self.v_meas), self.range_cfg,
                                                self.speed_max)

        r = np.asarray(msg.ranges, dtype=np.float64)
        ang = msg.angle_min + np.arange(len(r)) * msg.angle_increment
        limit = min(msg.range_max, self.cur_detect_range)
        ok = np.isfinite(r) & (r > msg.range_min) & (r < limit)
        fin = np.isfinite(r)
        valid_all = fin & (r > msg.range_min) & (r < msg.range_max)
        self.scan_valid_frac = float(valid_all.mean()) if len(r) else 0.0
        self.scan_below_min = int((fin & (r <= msg.range_min)).sum())
        self.scan_near_m = float(r[valid_all].min()) if bool(valid_all.any()) else 0.0
        clusters = []
        pts = np.empty((0, 2))
        cand = pts
        corrected_laser_pose = lp
        if np.any(ok):
            lx, ly, lyaw = lp
            a = lyaw + ang[ok]
            rr = r[ok]
            pts = np.stack([lx + rr * np.cos(a), ly + rr * np.sin(a)], axis=1)
            dx, dy, dyaw, q = self.aligner.align(pts, (lx, ly))
            self.last_align = dict(self.aligner.last)
            if self.aligner.last.get('applied'):
                pts = ob.apply_correction(pts, dx, dy, dyaw, lx, ly)
                corrected_laser_pose = (lx + dx, ly + dy, lyaw + dyaw)
                yaw_sigma = max(self.yaw_sigma_floor,
                                yaw_sigma * (1.0 - min(q, 0.9)))
            yaw_sigma = min(yaw_sigma, self.yaw_sigma_max)
            thr = ob.wall_threshold(rr, self.wall_base, yaw_sigma, cap_m=self.wall_cap)
            clr = self.field.clearance(pts[:, 0], pts[:, 1])
            sel = clr > thr
            cand = pts[sel]
            if len(cand):
                clusters = ob.cluster_points(cand, self.obs_cell, self.cluster_link,
                                             self.cluster_min)
        self.yaw_sigma = yaw_sigma
        if len(self.align_log) < 20000:
            self.align_log.append({'t': self.run_time(), 'dx': self.last_align.get('dx', 0.0),
                                   'dy': self.last_align.get('dy', 0.0),
                                   'dyaw': self.last_align.get('dyaw', 0.0),
                                   'q': self.last_align.get('quality', 0.0),
                                   'applied': bool(self.last_align.get('applied')),
                                   'yaw_sigma': yaw_sigma,
                                   'points': self.last_align.get('points', 0)})

        self.apply_track_reset()
        self.tracker.step(clusters, scan_t)
        free_padding = 0.2 + self.cur_detect_range * math.tan(min(yaw_sigma, self.yaw_sigma_max))
        self.tracker.clear_visible_free(
            corrected_laser_pose, ang, r, msg.range_min, msg.range_max, scan_t, padding=free_padding)
        mapped_pts = self.mapped_obstacles.update(
            corrected_laser_pose, ang, r, msg.range_min, msg.range_max, pts,
            padding=free_padding, max_distance=self.cur_detect_range + self.planner.ramp_in_m,
            obstacle_returns=cand, gap_max=self.free_gap_beams)
        tracks = self.tracker.tracks
        if pose is not None:
            for tr in tracks:
                pp = tr.pos()
                rng = float(math.hypot(pp[0] - pose[0], pp[1] - pose[1]))
                if getattr(tr, 'r_first', None) is None:
                    tr.r_first = rng
                    self.detect_first.append(rng)
                if tr.confirmed and getattr(tr, 'r_confirm', None) is None:
                    tr.r_confirm = rng
                    self.detect_confirm.append(rng)
                    self.detect_pairs.append((tr.r_first, rng, float(self.v_meas)))
        confirmed = [t for t in tracks if t.confirmed]
        statics = [t for t in confirmed if t.static]
        dynamics = [t for t in confirmed if not t.static]
        motion_tracks = [t for t in confirmed if not t.static or t.motion_hint]
        behind = ob.behind_ids(motion_tracks, pose, self.body_len, self.ignore_behind_m,
                               self.body_wid, self.ignore_behind_side_m)
        if behind:
            motion_tracks = [t for t in motion_tracks if t.id not in behind]
            self.behind_ignored += 1
            if now - getattr(self, '_behind_log', 0.0) > 2.0:
                self._behind_log = now
                self.log('ignoring %d moving track(s) directly behind the car' % len(behind))
        front = [t for t in confirmed if t.id not in behind]
        self.n_tracks = len(tracks)
        self.n_static = len(statics)
        self.n_dynamic = len(dynamics)

        obs_pts = [mapped_pts] if len(mapped_pts) else []
        deferred = 0
        for t in statics:
            if defer_vehicle_track(t, pose, scan_t, self.vehicle_hold_s,
                                   self.vehicle_hold_size_m, self.vehicle_hold_range_m,
                                   self.vehicle_hold_disp_m):
                deferred += 1
                continue
            obs_pts.append(ob.box_outline(t.x[0], t.x[1],
                                          max(t.size[0], self.obs_cell),
                                          max(t.size[1], self.obs_cell), n=6))
        obs = np.vstack(obs_pts) if obs_pts else np.zeros((0, 2))
        self.obs_count = len(statics) - deferred
        if deferred:
            self.vehicle_hold_events += 1
            if now - self._veh_hold_log > 2.0:
                self._veh_hold_log = now
                self.log('%d car-sized track(s) seen for less than %.1f s and more than '
                         '%.1f m ahead: gate deferred' % (deferred, self.vehicle_hold_s,
                                                          self.vehicle_hold_range_m))

        if len(statics) and now - self.last_obs_log > 2.0:
            self.last_obs_log = now
            dd = [math.hypot(t.x[0] - pose[0], t.x[1] - pose[1]) for t in statics]
            self.log('static tracks %d (nearest %.2f m), dynamic %d, align q %.2f'
                     % (len(statics), min(dd), len(dynamics),
                        self.last_align.get('quality', 0.0)))

        n_ahead = int(round(self.cur_detect_range / self.planner.mean_ds)) + \
            int(round(self.planner.ramp_in_m / self.planner.mean_ds))
        dyn_pts = []
        if self.dyn_enable and self.dyn_steer:
            heading_vec = np.array([math.cos(pose[2]), math.sin(pose[2])])
            for t in dynamics:
                v = t.vel()
                sp = float(np.hypot(v[0], v[1]))
                if sp > 1e-3 and float(np.dot(v / sp, heading_vec)) >= self.dyn_same_cos:
                    continue
                for tt in (0.0,):
                    p = t.predict_at(tt)
                    dyn_pts.append(ob.box_outline(p[0], p[1],
                                                  max(t.size[0], self.obs_cell),
                                                  max(t.size[1], self.obs_cell), n=5))
        plan_obs = np.vstack([obs] + dyn_pts) if dyn_pts else obs
        _plan_v = max(abs(measured_v), 0.2)
        _prev_offset = self.offset_full
        _prev_cap = self.speed_cap_full
        _t_plan0 = time.time()
        _plan_extra = {}
        if self.planner_kind == 'frenet':
            _plan_extra['dynamic_tracks'] = [
                dict(id=t.id, x=float(t.x[0]), y=float(t.x[1]), vx=float(t.x[2]), vy=float(t.x[3]),
                     r=max(t.radius(), .1), static=bool(t.static),
                     disp=float(getattr(t, 'displacement', 0.0))) for t in front]
        idxs, off, cap, info = self.planner.plan(
            _plan_idx, n_ahead, 5, plan_obs, _prev_offset, self.speed_max,
            pose=pose, v=_plan_v, kappa0=_plan_kappa, prev_cap=_prev_cap,
            static_obs=obs, obstacle_age=max(0.,time.time()-scan_t),
            dynamic_obstacles=[(*t.pos(),*t.vel(),max(t.radius(),.1),*t.origin[:2])
                               for t in motion_tracks],
            initial_lat_i=_plan_lat_i, **_plan_extra)
        self.plan_ms = 1000.0 * (time.time() - _t_plan0)
        self.plan_ms_max = max(self.plan_ms_max, self.plan_ms)
        if getattr(self.args, 'debug_plans', False) and any(not i['feasible'] for i in info):
            count = getattr(self, '_debug_count', 0)
            if count < 8 and time.time() - getattr(self, '_debug_last', 0.0) > 2.0:
                self._debug_count = count + 1
                self._debug_last = time.time()
                np.savez_compressed(
                    self.session.path('plan_debug_%02d.npz' % count),
                    path_xy=self.path_xy, path_normals=self.path_normals,
                    path_heading=self.path_heading, path_ds=np.diff(np.r_[self.path_s, self.path_len]),
                    path_kappa=self.planner.kappa, left_b=self.left_b, right_b=self.right_b,
                    field_free=self.field.free, resolution=self.field.resolution,
                    origin=self.field.origin, pose=pose, start_idx=_plan_idx,
                    n_ahead=n_ahead, v=_plan_v, kappa0=_plan_kappa, initial_lat_i=_plan_lat_i,
                    prev_offset=_prev_offset, prev_cap=_prev_cap, speed_max=self.speed_max,
                    obs=obs, plan_obs=plan_obs, tracks=json.dumps([t.as_dict() for t in tracks]),
                    info=json.dumps(info), cfg=json.dumps(self.cfg))
        if self.plan_slowdown > 1:
            time.sleep(0.001 * self.plan_ms * (self.plan_slowdown - 1))
            self.plan_ms *= self.plan_slowdown
            self.plan_ms_max = max(self.plan_ms_max, self.plan_ms)
        if len(cap)>5 and cap[5]<=1e-6 and any(not i['feasible'] for i in info):
            # A stop updates perception/caps, not the committed steering path.
            # That path may resume only after a fresh rollout validates it.
            off = np.asarray(_prev_offset)[idxs].copy()
            for item in info:
                item['executed_offset_source'] = 'retained_while_stopped'
        new_off = np.zeros(self.n_path)
        new_off[idxs] = off
        new_cap = np.full(self.n_path, self.speed_max)
        new_cap[idxs] = np.minimum(cap, self.speed_max)
        self.plan_info = info
        self.obs_clear_now = min([i['obs_clear'] for i in info], default=float('inf'))
        self.relax_stage_now = max([int(i.get('relax_stage', 0)) for i in info], default=0)
        for i in info:
            if i.get('rollout') and 'plan_obs_clear' in i:
                self.plan_clear_gap.append(i['plan_obs_clear'] - i['obs_clear'])
            st = int(i.get('relax_stage', 0))
            if st > 0:
                cur = self.relax_min_obs_clear.get('stage%d' % st)
                v = float(i['obs_clear'])
                if cur is None or v < cur:
                    self.relax_min_obs_clear['stage%d' % st] = v
        self.wall_clear_now = min([i['wall_clear'] for i in info], default=float('inf'))
        active = bool(np.any(np.abs(off) > 0.02))
        if active and not self.avoiding:
            for i in info:
                self.log('obstacle idx %d-%d: pass %s offset %+.2f m, obstacle clearance '
                         '%.3f m (plan %.3f m), wall clearance %.3f m, feasible=%s%s%s, '
                         'speed cap %.2f'
                         % (i['idx_a'], i['idx_b'], i['side'], i['offset'],
                            i['obs_clear'], i.get('plan_obs_clear', i['obs_clear']),
                            i['wall_clear'], i['feasible'],
                            ' (side held)' if i.get('held') else '',
                            (' [lead]' if i.get('lead') else '')
                            + (' [rollout]' if i.get('rollout') else ''), i['speed_cap']))
                if i.get('relax_stage', 0) > 0:
                    self.log('  margins relaxed to stage %d: obstacle %.3f m, wall %.3f m'
                             % (i['relax_stage'], i['need_obs'], i['need_wall']))
            if not statics and not len(mapped_pts):
                self.ghost_avoid_events += 1
        if not active and self.avoiding:
            self.log('obstacle passed, back to the global path')
        self.avoiding = active

        if self.dyn_enable and motion_tracks:
            def ego_factory(speed):
                return [self.checker.rollout_fast(pose, speed, _plan_kappa, new_off,
                                            horizon=self.dynguard.horizon_s, start_idx=_plan_idx,
                                            initial_lat_i=_plan_lat_i),
                        self.checker.rollout_fast(pose, abs(measured_v), _plan_kappa, new_off,
                                            horizon=self.dynguard.horizon_s, start_idx=_plan_idx,
                                            v_target=speed, accel=float(self.cfg['limits']['a_long_max']),
                                            initial_lat_i=_plan_lat_i)]
            plan_limit=float(new_cap[_plan_idx])
            intended=min(float(self.path_speed[_plan_idx]),self.speed_max,plan_limit)
            intended=min(max(intended,self.v_min)*self.v_gain,self.speed_max,plan_limit)
            new_dyn = self.dynguard.assess_motion(
                ego_factory,max(0.,intended),
                front,age=max(0.,time.time()-scan_t))
            self.dyn = new_dyn
            if self.dyn['conflict'] and now - getattr(self, '_dyn_log', 0.0) > 1.0:
                self._dyn_log = now
                self.log('dynamic track %s (%s): clearance %.3f m at t+%.2f s -> %s'
                         % (self.dyn['track_id'], self.dyn['kind'], self.dyn['min_clear'],
                            self.dyn['min_t'] or 0.0, self.dyn['action']))
        else:
            new_dyn = {'action': 'none', 'min_clear': float('inf'), 'speed_cap': None,
                       'track_id': None, 'kind': None, 'conflict': False,
                       'follow': False}
            self.dyn = new_dyn
        snap = build_snapshot(self.n_path, idxs, off, cap, self.speed_max, new_dyn,
                              scan_t=scan_t, pose_t=pose_t, done_t=time.time(),
                              info=info, obs_pts=obs, mapped_pts=mapped_pts,
                              dynamic_obstacles=[(*t.pos(), *t.vel(), max(t.radius(),.1),
                                                  *t.origin[:2]) for t in motion_tracks],
                              scan_pts=pts,
                              vehicles=vehicle_snapshot(confirmed, scan_t,
                                                        self.bcreep_vehicle_size,
                                                        self.bcreep_vehicle_disp))
        with self.plan_lock:
            self.plan = snap
            self.offset_full = snap.offset
            self.speed_cap_full = snap.cap
        self.publish_local(idxs, off, obs)
        self.scan_ms = 1000.0 * (time.time() - _t_scan0)
        self.scan_ms_max = max(self.scan_ms_max, self.scan_ms)
        self.scan_ms_sum += self.scan_ms
        self.scan_ms_n += 1
        if self.scan_ms > 1000.0 / max(self.scan_hz(), 1.0):
            self.scan_cb_overruns += 1


    def publish_path(self):
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        for i in range(self.n_path):
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = float(self.path_xy[i, 0])
            ps.pose.position.y = float(self.path_xy[i, 1])
            _, _, qz, qw = rl.yaw_to_quat(float(self.path_heading[i]))
            ps.pose.orientation.z = qz
            ps.pose.orientation.w = qw
            msg.poses.append(ps)
        msg.poses.append(msg.poses[0])
        self.path_pub.publish(msg)

    def publish_local(self, idxs, off, obs):
        # RViz only: no control path reads these. Building ~110 PoseStamped and a
        # point Marker on every scan is pure overhead on the robot, where nothing
        # subscribes during a run, so throttle it and skip it when nobody listens.
        now = time.time()
        if self.viz_period <= 0.0 or now - self._viz_last < self.viz_period:
            return
        try:
            want = (self.local_pub.get_subscription_count()
                    + self.obs_pub.get_subscription_count())
        except AttributeError:
            want = 1
        if not want:
            self.viz_skipped += 1
            return
        self._viz_last = now
        stamp = self.get_clock().now().to_msg()
        lp = Path()
        lp.header.frame_id = 'map'
        lp.header.stamp = stamp
        for i, oo in zip(idxs, off):
            ps = PoseStamped()
            ps.header = lp.header
            ps.pose.position.x = float(self.path_xy[i, 0] + self.path_normals[i, 0] * oo)
            ps.pose.position.y = float(self.path_xy[i, 1] + self.path_normals[i, 1] * oo)
            ps.pose.orientation.w = 1.0
            lp.poses.append(ps)
        self.local_pub.publish(lp)
        mk = Marker()
        mk.header.frame_id = 'map'
        mk.header.stamp = stamp
        mk.ns = 'obstacles'
        mk.id = 0
        mk.type = Marker.POINTS
        mk.action = Marker.ADD
        mk.scale.x = 0.06
        mk.scale.y = 0.06
        mk.color.r = 1.0
        mk.color.a = 1.0
        mk.pose.orientation.w = 1.0
        for ox, oy in obs:
            mk.points.append(Point(x=float(ox), y=float(oy), z=0.1))
        self.obs_pub.publish(mk)

    def publish_cmd(self, v, kappa, force=False):
        with self.out_lock:
            if not force and (self.halted or self.finished or self.estop
                              or not self.started):
                v, kappa = 0.0, 0.0
            omega = kappa * v
            v, omega, ok = finite_cmd(v, omega)
            if not ok:
                self.nonfinite_blocked += 1
                self.state = 'nonfinite'
                if time.time() - getattr(self, '_nf_log', 0.0) > 1.0:
                    self._nf_log = time.time()
                    self.log('non-finite command blocked, publishing zero')
            self._publish_twist(v, omega)
            return v

    def _publish_twist(self, v, omega):
        wire_v, wire_omega = diaglib.stop_safe_cmd(v, omega)
        out = Twist()
        out.linear.x = wire_v
        out.angular.z = wire_omega
        self.cmd_pub.publish(out)
        self.last_cmd = (float(v), float(omega))

    def request_stop(self, reason):
        with self.out_lock:
            self.halted = True
        self.halt()
        self.log('stop requested: %s' % reason)

    def halt(self, n=1):
        for _ in range(n):
            with self.out_lock:
                self._publish_twist(0.0, 0.0)

    def scan_hz(self):
        if self.scan_t0 is None or self.scan_count < 2:
            return 0.0
        dt = time.time() - self.scan_t0
        return (self.scan_count - 1) / dt if dt > 0 else 0.0

    def selfcheck(self):
        fails = []
        notes = []
        want_hz = float(self.sck.get('scan_min_hz', 5.0))
        hz = self.scan_hz()
        if self.scan is None:
            fails.append('no /scan message at all')
        elif not scan_is_usable(self.scan):
            fails.append('malformed or unusable /scan data')
        elif hz < want_hz:
            fails.append('/scan at %.1f Hz, under the %.1f Hz minimum' % (hz, want_hz))
        else:
            notes.append('/scan %.1f Hz, %d beams, %.1f deg span'
                         % (hz, len(self.scan.ranges),
                            math.degrees(self.scan.angle_max - self.scan.angle_min)))
        if not self.lidar_from_tf:
            (notes if self.session.sim else fails).append(
                'lidar mount not found in TF (config fallback x=%.3f m)' % self.lidar_x)
        if self.odom_count == 0:
            fails.append('no message on %s' % self.odom_topic)
        else:
            notes.append('%s %d messages' % (self.odom_topic, self.odom_count))
        pose, age = self.map_pose()
        max_age = float(self.sck.get('tf_max_age_s', 0.3))
        if pose is None:
            fails.append('no map -> base_link transform, localization is not running')
        elif age > max_age:
            fails.append('map -> base_link is %.3f s old, over the %.2f s limit' % (age, max_age))
        else:
            notes.append('map -> base_link fresh (%.3f s), pose (%.2f, %.2f, %.2f rad)'
                         % (age, pose[0], pose[1], pose[2]))
        for (par, chi), rec in sorted(self.tf_watch.items()):
            name = '%s -> %s' % (par, chi)
            if rec['bad']:
                fails.append('%s showed %d stamp regressions, more than one node is '
                             'publishing it' % (name, rec['bad']))
            elif rec['count'] == 0:
                notes.append('no %s seen on /tf yet' % name)
            else:
                notes.append('%s: %d messages, single publisher' % (name, rec['count']))
        want_status = bool(self.sck.get('require_limo_status', True)) and not self.session.sim
        want_mode = self.cfg.get('limo_status', {}).get('ackermann_motion_mode', 1)
        manual = self.manual_mode
        if self.session.sim:
            notes.append('sim: motion_mode and battery checks skipped')
        elif self.status is None:
            msg = 'no %s message, cannot confirm Ackermann mode or battery' % \
                  self.cfg.get('topics', {}).get('limo_status', '/limo_status')
            if manual:
                notes.append('WARNING %s; --manual-mode-confirmed: Ackermann mode taken from '
                             'the wheels-off steering check, battery not checked' % msg)
            else:
                (fails if want_status else notes).append(msg)
        else:
            mm = getattr(self.status, 'motion_mode', None)
            if mm == want_mode:
                notes.append('motion_mode=%s (Ackermann)' % mm)
            elif manual:
                notes.append('WARNING motion_mode=%s not checked (--manual-mode-confirmed)' % mm)
            else:
                fails.append('motion_mode=%s, Ackermann is %s' % (mm, want_mode))
            cm = getattr(self.status, 'control_mode', None)
            want_cm = int(self.cfg.get('limo_status', {}).get('command_control_mode', 1))
            if cm == want_cm:
                notes.append('control_mode=%s (commands accepted)' % cm)
            else:
                fails.append('control_mode=%s, not %s: the driver ignores our commands. '
                             '다음 행동: 리모컨을 끈다. 끄면 같은 bringup 에서 1 로 돌아온다'
                             % (cm, want_cm))
            bv = getattr(self.status, 'battery_voltage', None)
            bmin = float(self.sck.get('battery_min_v', 10.0))
            if bv is not None:
                if float(bv) < bmin:
                    fails.append('battery %.2f V under the %.2f V minimum' % (float(bv), bmin))
                else:
                    notes.append('battery %.2f V' % float(bv))
            ec = getattr(self.status, 'error_code', None)
            if ec:
                fails.append('limo_status error_code=%s' % ec)
        cmd_topic = self.cfg.get('topics', {}).get('cmd_vel', '/cmd_vel')
        try:
            n_sub = int(self.count_subscribers(cmd_topic))
        except Exception:
            n_sub = -1
        if self.session.sim:
            notes.append('sim: %s listener count not checked' % cmd_topic)
        elif n_sub >= 1:
            notes.append('%s has %d listener(s)' % (cmd_topic, n_sub))
        else:
            relay = bool((self.cfg.get('bridge') or {}).get('enable', True))
            fails.append('nothing subscribes to %s, so no command reaches the wheels. '
                         '다음 행동: bringup 이 떠 있는지 본다(%s)'
                         % (cmd_topic, '중계 노드 twist_to_ack' if relay
                            else 'limo_base 드라이버'))
        exp = self.cfg.get('lidar') or {}
        if self.scan is not None and exp:
            bad = lidar_mismatch(len(self.scan.ranges), self.scan.angle_min, hz, exp)
            if bad:
                notes.append('WARNING the lidar does not match the %s profile: %s. '
                             '다음 행동: 받은 차의 기종이 맞는지 보고 NOTES 에 적는다'
                             % (self.session.model, ', '.join(bad)))
            else:
                notes.append('lidar matches the %s profile in the config'
                             % self.session.model)
        cov = self.localization_cov()
        if cov is not None:
            cxy = float(self.sck.get('cov_xy_max', 0.25))
            caa = float(self.sck.get('cov_yaw_max', 0.20))
            cal = float(self.sck.get('cov_along_max', 0.60))
            ok, along, across = cov_gate_ok(cov, getattr(self, '_amcl_cov_xy', 0.0),
                                            cov_heading(self, pose), cxy, caa, cal)
            if along is None:
                fails.append('nonfinite localization covariance')
            elif not ok and across > cxy:
                fails.append('localization covariance across the path %.4f over %.2f '
                             '(along %.4f)' % (across, cxy, along))
            elif not ok and along > cal:
                fails.append('localization covariance along the path %.4f over %.2f'
                             % (along, cal))
            elif not ok:
                fails.append('localization yaw covariance %.4f over %.2f' % (cov[2], caa))
            elif self.amcl_count < int(self.sck.get('converge_updates', 3)):
                fails.append('localization has only %d /amcl_pose updates, under the %d needed '
                             'to call it converged'
                             % (self.amcl_count, int(self.sck.get('converge_updates', 3))))
            else:
                notes.append('localization converged: covariance along %.4f across %.4f '
                             'yaw %.4f over %d /amcl_pose updates'
                             % (along, across, cov[2], self.amcl_count))
        else:
            notes.append('no /amcl_pose covariance available (Cartographer publishes none)')
        if pose is not None:
            cost = self.update_match(pose)
            if cost is None:
                fails.append('cannot compare the laser scan with the map: no usable scan yet')
            elif cost > self.match_max and self.degraded_match is not None \
                    and cost <= self.match_hard:
                notes.append('WARNING the laser scan matches the map only at %.3f m '
                             '(limit %.3f m, refusal %.3f m over %d beams): starting at a '
                             'lower grade, the pose is not re-seeded'
                             % (cost, self.match_max, self.match_hard, self.match_beams))
            elif cost > self.match_max:
                fails.append('the laser scan does not match the map at this pose '
                             '(%.3f m, limit %.3f m, refusal %.3f m over %d beams): the car '
                             'is not where localization thinks it is'
                             % (cost, self.match_max, self.match_hard, self.match_beams))
            else:
                notes.append('laser scan matches the map at this pose (%.3f m over %d beams, '
                             'limit %.3f m)' % (cost, self.match_beams, self.match_max))
            clr = self.localization_field.clearance_at(pose[0], pose[1])
            if clr < self.body_half:
                fails.append('the robot sits %.3f m from the nearest wall cell, under the '
                             '%.3f m body half-width' % (clr, self.body_half))
            else:
                notes.append('wall clearance at the start pose %.3f m' % clr)
            d = np.hypot(self.path_xy[:, 0] - pose[0], self.path_xy[:, 1] - pose[1])
            notes.append('%.3f m from the global path' % float(d.min()))
        notes.append(self.align_backend_note())
        return fails, notes

    def align_backend_note(self):
        want = bool(float(self.cfg.get('race', {}).get('obs2', {})
                          .get('align', {}).get('cpp', 0)))
        backend = getattr(self.aligner, 'cpp_backend', 'python')
        if backend == 'cpp':
            return 'scan alignment runs the C++ backend'
        if not want:
            return 'scan alignment runs python (C++ not requested in the config)'
        return ('WARNING scan alignment fell back to python: %s. Run '
                '"apt update && apt install -y g++" then "bash real/race/cpp/build.sh"'
                % (getattr(self.aligner, 'cpp_error', None) or 'unknown'))

    def localization_cov(self):
        if not hasattr(self, '_amcl_sub'):
            from geometry_msgs.msg import PoseWithCovarianceStamped
            self._amcl_cov = None
            self._amcl_cov_xy = None
            self._amcl_sub = self.create_subscription(
                PoseWithCovarianceStamped, '/amcl_pose', self._on_amcl, LATCHED)
        return self._amcl_cov

    def _on_amcl(self, msg):
        c = msg.pose.covariance
        self._amcl_cov = (float(c[0]), float(c[7]), float(c[35]))
        self._amcl_cov_xy = float(c[1])
        self.amcl_count += 1
        w = time.time()
        if self.amcl_last_wall is not None:
            self.amcl_ms = 1000.0 * (w - self.amcl_last_wall)
            self.amcl_ms_max = max(self.amcl_ms_max, self.amcl_ms)
        self.amcl_last_wall = w

    def scan_match_cost(self, pose):
        msg = self.scan
        if msg is None or pose is None or not getattr(self, 'scan_usable', False):
            return None, 0
        try:
            r = np.asarray(msg.ranges, dtype=np.float64)
            ang = msg.angle_min + np.arange(len(r)) * msg.angle_increment
            cfg = dict(self.reloc_cfg)
            cfg['range_max_m'] = min(float(cfg['range_max_m']), float(msg.range_max))
            rr, aa = rz.thin_scan(r, ang, cfg)
            if len(rr) < 20:
                return None, int(len(rr))
            if self.reloc_inside is None:
                self.reloc_inside = rz.inside_field(self.localization_field, cfg['cap_m'])
            lidar = (self.lidar_x, self.lidar_y, self.lidar_yaw)
            cost = rz.pose_cost(self.localization_field, self.reloc_inside, pose, rr, aa, lidar,
                                cfg['cap_m'], cfg['trim'])
            return float(cost), int(len(rr))
        except (ValueError, TypeError, AttributeError, IndexError):
            return None, 0

    def update_match(self, pose):
        cost, beams = self.scan_match_cost(pose)
        if cost is not None:
            self.match_cost = cost
            self.match_beams = beams
        return cost

    def localization_converged(self, now):
        cov = self.localization_cov()
        cxy = float(self.sck.get('cov_xy_max', 0.25))
        caa = float(self.sck.get('cov_yaw_max', 0.20))
        cal = float(self.sck.get('cov_along_max', 0.60))
        need = int(self.sck.get('converge_updates', 3))
        hold = float(self.sck.get('converge_hold_s', 1.5))
        gate = cov_gate_ok(cov, getattr(self, '_amcl_cov_xy', 0.0), cov_heading(self),
                           cxy, caa, cal)[0]
        ok = (cov is not None and all(math.isfinite(v) for v in cov)
              and self.amcl_count >= need
              and max(cov) > 0.0 and bool(gate))
        if ok and not match_gate_ok(self, now, cov_ok=True):
            ok = False
        if not ok:
            self._converge_since = None
            return False, cov
        if self._converge_since is None:
            self._converge_since = now
        return (now - self._converge_since) >= hold, cov

    def wait_for_localization(self, now):
        if self._converge_t0 is None:
            self._converge_t0 = now
        done, cov = self.localization_converged(now)
        if done:
            return True
        self.update_match(self.pose)
        if cov is None and self.amcl_count == 0 and now - self._converge_t0 > 10.0:
            print('  /amcl_pose 가 없다(Cartographer 등): 공분산 수렴 조건을 건너뛴다', flush=True)
            return True
        zero_wait = float(self.sck.get('converge_zero_s', 20.0))
        if (cov is not None and max(cov) <= 0.0
                and now - self._converge_t0 > zero_wait):
            print('  공분산이 %.0f s 동안 0 이다: 레이저 갱신 없이 시드 값만 왔다. '
                  '경고로 남기고 진행한다 — 첫 랩에서 위치추정이 흔들릴 수 있다' % zero_wait,
                  flush=True)
            self.log('localization covariance stayed zero for %.0f s before the start' % zero_wait)
            return True
        self.state = 'localization_converging'
        self.refresh_localization_while_stopped(now)
        limit = float(self.sck.get('converge_timeout_s', 45.0))
        pose_wrong = self.match_cost is not None and self.match_cost > self.match_max
        if pose_wrong:
            self._match_seen_bad = True
        if self._match_seen_bad:
            limit = max(limit, self.match_wait_s)
        if pose_wrong:
            if now - self._match_log > 5.0:
                self._match_log = now
                print('  차가 위치추정이 믿는 자리에 없다 (지도 일치 %.3f m > %.3f m). '
                      '%.0f s 안에 아래 중 하나를 하면 그때 출발 준비가 뜬다:'
                      % (self.match_cost, self.match_max,
                         limit - (now - self._converge_t0)), flush=True)
                print('    1) RViz 의 2D Pose Estimate 로 차가 있는 자리를 찍는다', flush=True)
                print('    2) 차를 코너로 옮기고 pose 를 친다', flush=True)
                print('    3) 출발 표시 위치에 맞춰 놓고 pose 를 친다', flush=True)
        if now - self._converge_log > 1.0:
            self._converge_log = now
            _, _along, _across = cov_gate_ok(
                cov, getattr(self, '_amcl_cov_xy', 0.0), cov_heading(self),
                float(self.sck.get('cov_xy_max', 0.25)),
                float(self.sck.get('cov_yaw_max', 0.20)),
                float(self.sck.get('cov_along_max', 0.60)))
            print('  위치추정 수렴 대기 %.0f s: /amcl_pose %d회, cov 진행 %s 횡 %s yaw %s, '
                  '지도 일치 %s (목표 진행 <= %.2f, 횡 <= %.2f, yaw <= %.2f, %.1f s 유지, '
                  '일치 <= %.2f m)'
                  % (now - self._converge_t0, self.amcl_count,
                     'none' if _along is None else '%.4f' % _along,
                     'none' if _across is None else '%.4f' % _across,
                     'none' if cov is None else '%.4f' % cov[2],
                     'none' if self.match_cost is None else '%.3f m' % self.match_cost,
                     float(self.sck.get('cov_along_max', 0.60)),
                     float(self.sck.get('cov_xy_max', 0.25)),
                     float(self.sck.get('cov_yaw_max', 0.20)),
                     float(self.sck.get('converge_hold_s', 1.5)),
                     self.match_max),
                  flush=True)
        if now - self._converge_t0 > limit:
            bar = '=' * 72
            print(bar)
            why = ('차가 위치추정이 믿는 자리에 없다'
                   if self._match_seen_bad else '위치추정이 수렴하지 않았다')
            print('  REFUSING TO START: %s (%.0f s, /amcl_pose %d회, cov %s, 지도 일치 %s)'
                  % (why, limit, self.amcl_count,
                     'none' if cov is None else '%.4f/%.4f/%.4f' % cov,
                     'none' if self.match_cost is None else '%.3f m' % self.match_cost))
            if self.match_cost is not None and self.match_cost > self.match_max:
                print('  지도 일치 %.3f m 가 한계 %.3f m 를 넘는다: 차가 위치추정이 믿는 자리에 없다.'
                      % (self.match_cost, self.match_max))
            print('  다음 행동: RViz 의 2D Pose Estimate 로 차가 있는 자리를 찍거나,')
            print('            차를 출발 표시 위치에 맞춰 놓고 pose 를 한 번 친다.')
            print('            그래도 수렴하지 않으면 매핑 launch 로 맵을 다시 만든다.')
            print(bar, flush=True)
            self.exit_reason = 'localization did not converge in %.0f s' % limit
            self.finished = True
        return False

    def align_corrected_pose(self, pose):
        a = self.last_align or {}
        if not a or int(a.get('points', 0)) <= 0:
            return None, 'no alignment result'
        dx, dy, dyaw = (float(a.get('dx', 0.0)), float(a.get('dy', 0.0)),
                        float(a.get('dyaw', 0.0)))
        if not all(math.isfinite(v) for v in (dx, dy, dyaw)):
            return None, 'alignment returned a nonfinite correction'
        tr = float(getattr(self.aligner, 'trans_range', 0.0))
        rr = float(getattr(self.aligner, 'rot_range', 0.0))
        if (tr > 0.0 and max(abs(dx), abs(dy)) >= 0.999 * tr) \
                or (rr > 0.0 and abs(dyaw) >= 0.999 * rr):
            return None, ('alignment saturated at its search limit (%.3f m, %.4f rad)'
                          % (tr, rr))
        c, sn = math.cos(pose[2]), math.sin(pose[2])
        lx = pose[0] + c * self.lidar_x - sn * self.lidar_y
        ly = pose[1] + sn * self.lidar_x + c * self.lidar_y
        nx, ny = lx + dx, ly + dy
        nyaw = rl.wrap(pose[2] + dyaw)
        c2, s2 = math.cos(nyaw), math.sin(nyaw)
        return ((nx - (c2 * self.lidar_x - s2 * self.lidar_y),
                 ny - (s2 * self.lidar_x + c2 * self.lidar_y), nyaw),
                'dx %+.3f dy %+.3f dyaw %+.4f' % (dx, dy, dyaw))

    def refine_corrected_pose(self, pose):
        msg = self.scan
        if msg is None or not getattr(self, 'scan_usable', False):
            return None, 'no usable scan'
        try:
            r = np.asarray(msg.ranges, dtype=np.float64)
            ang = msg.angle_min + np.arange(len(r)) * msg.angle_increment
            cfg = dict(self.reloc_cfg)
            cfg['range_max_m'] = min(float(cfg['range_max_m']), float(msg.range_max))
            rr, aa = rz.thin_scan(r, ang, cfg)
            if len(rr) < 20:
                return None, 'only %d beams survive thinning' % len(rr)
            if self.reloc_inside is None:
                self.reloc_inside = rz.inside_field(self.localization_field, cfg['cap_m'])
            out, _ = rz.refine(self.localization_field, self.reloc_inside, tuple(pose), rr, aa,
                               (self.lidar_x, self.lidar_y, self.lidar_yaw), cfg)
        except (ValueError, TypeError, AttributeError, IndexError) as exc:
            return None, 'refine raised %s' % type(exc).__name__
        return ((float(out[0]), float(out[1]), float(out[2])),
                'refine dx %+.3f dy %+.3f dyaw %+.4f'
                % (out[0] - pose[0], out[1] - pose[1], rl.wrap(out[2] - pose[2])))

    def verified_reseed_pose(self, pose, prefer_refine=False):
        if prefer_refine:
            prop, why = self.refine_corrected_pose(pose)
            if prop is None:
                alt, why2 = self.align_corrected_pose(pose)
                why = '%s, then %s' % (why, why2) if alt is None else why2
                prop = alt
        else:
            prop, why = self.align_corrected_pose(pose)
            if prop is None:
                alt, why2 = self.refine_corrected_pose(pose)
                why = '%s, then %s' % (why, why2) if alt is None else why2
                prop = alt
        if prop is not None:
            fix = math.hypot(prop[0] - pose[0], prop[1] - pose[1])
            fyaw = abs(rl.wrap(prop[2] - pose[2]))
            lim_m = float(self.reseed_cfg.get('max_fix_m', 0.25))
            lim_r = float(self.reseed_cfg.get('max_fix_rad', 0.20))
            if fix > lim_m or fyaw > lim_r:
                return None, ('fix %.3f m / %.4f rad is past the %.2f m / %.2f rad bound'
                              % (fix, fyaw, lim_m, lim_r)), None
        cost = None if prop is None else self.scan_match_cost(prop)[0]
        if prop is None or cost is None or cost > self.match_max:
            if prop is not None:
                why = ('scan matches the map at %.3f m, over the %.3f m limit'
                       % (cost if cost is not None else float('nan'), self.match_max))
            return None, why, cost
        return prop, why, cost

    def narrow_corner_ahead(self):
        if self.left_b is None or self.right_b is None:
            return None
        kap = getattr(getattr(self, 'planner', None), 'kappa', None)
        if kap is None:
            return None
        ahead = float(self.pre_cfg.get('lookahead_m', 2.0))
        step = max(float(self.path_len) / max(self.n_path, 1), 1e-3)
        for k in range(int(max(1, ahead / step))):
            i = (self.nearest_idx + k) % self.n_path
            width = float(self.left_b[i]) + float(self.right_b[i])
            if width <= self.narrow_width and abs(float(kap[i])) >= self.narrow_kappa:
                return i
        return None

    def pre_corner_fix(self, now):
        if not int(self.pre_cfg.get('enable', 1)) or not self.started or self.estop:
            return
        ci = self.narrow_corner_ahead()
        if ci is None:
            self._pre_corner_idx = None
            self._pre_tries = 0
            self._pre_pending = False
            return
        if self._pre_corner_idx is None or \
                (ci - self._pre_corner_idx) % self.n_path > self.n_path // 2:
            self._pre_corner_idx = ci
            self._pre_tries = 0
        self._pre_pending = self._pre_tries < int(self.pre_cfg.get('max_tries', 2))
        if not self._pre_pending:
            return
        if abs(self.v_meas) > float(self.pre_cfg.get('speed_mps', 0.3)) + 0.05:
            return
        if now - self._pre_last < float(self.pre_cfg.get('min_interval_s', 1.0)):
            return
        pose, _ = self.map_pose()
        if pose is None:
            return
        self._pre_last = now
        self._pre_tries += 1
        prop, why, cost = self.verified_reseed_pose(pose, prefer_refine=True)
        if prop is None:
            self.pre_fix_refused += 1
            self.log('pre-corner fix refused at path %d (%s), entering as is'
                     % (ci, why))
            return
        self._pre_tries = int(self.pre_cfg.get('max_tries', 2))
        self.pre_fix_events += 1
        self.reseed_pose(prop)
        self.log('pre-corner fix %d at path %d: %s, scan matches at %.3f m (limit %.3f), '
                 're-seeded at (%.2f, %.2f, %.3f)'
                 % (self.pre_fix_events, ci, why, cost, self.match_max,
                    prop[0], prop[1], prop[2]))

    def recover_localization_if_due(self, now):
        if not self.reseed_cfg.get('enable', True):
            return
        if not reseed_due(now - (self.untrusted_since or now), self.moved_window_m,
                          now - self.reseed_last, self.reseed_events, self.reseed_cfg):
            return
        pose, _ = self.map_pose()
        if pose is None:
            return
        self.reseed_last = now
        tol = float(self.reseed_cfg.get('place_tol_m', 0.5))
        if self._recover_place is None or \
                math.hypot(pose[0] - self._recover_place[0],
                           pose[1] - self._recover_place[1]) > tol:
            self._recover_place = (pose[0], pose[1])
            self._recover_fails = 0
        cap = int(self.reseed_cfg.get('max_fail_at_place', 3))
        if self._recover_fails >= cap:
            if not self._recover_capped:
                self._recover_capped = True
                self.log('localization recovery gave up here after %d failed attempts, '
                         'holding' % self._recover_fails)
            return
        prop, why, cost = self.verified_reseed_pose(pose)
        if prop is None:
            self._recover_fails += 1
            self.recover_failed += 1
            self.log('localization recovery refused (%s), holding; attempt %d of %d here'
                     % (why, self._recover_fails, cap))
            return
        self._recover_fails = 0
        self._recover_capped = False
        self.reseed_events += 1
        self.recover_events += 1
        self.recover_last = {'t': self.run_time(), 'cost': cost, 'fix': why,
                             'untrusted_s': now - (self.untrusted_since or now),
                             'xy': [prop[0], prop[1]]}
        self.recover_seconds += now - (self.untrusted_since or now)
        self.reseed_pose(prop)
        self.log('localization recovery %d: scan matches the map at %.3f m (limit %.3f), '
                 '%s, re-seeded at (%.2f, %.2f, %.3f) after %.1f s untrusted'
                 % (self.recover_events, cost, self.match_max, why,
                    prop[0], prop[1], prop[2], now - (self.untrusted_since or now)))

    def reseed_pose(self, pose):
        amcl = self.cfg.get('race', {}).get('localization', {}).get('amcl', {})
        from geometry_msgs.msg import PoseWithCovarianceStamped
        if getattr(self, 'initialpose_pub', None) is None:
            self.initialpose_pub = self.create_publisher(
                PoseWithCovarianceStamped, '/initialpose', 10)
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.pose.position.x = float(pose[0])
        msg.pose.pose.position.y = float(pose[1])
        _, _, qz, qw = rl.yaw_to_quat(float(pose[2]))
        msg.pose.pose.orientation.z = qz
        msg.pose.pose.orientation.w = qw
        cov = [0.0] * 36
        cov[0] = float(self.reseed_cfg.get('cov_xx', amcl.get('initial_cov_xx', 0.05)))
        cov[7] = float(self.reseed_cfg.get('cov_yy', amcl.get('initial_cov_yy', 0.05)))
        cov[35] = float(self.reseed_cfg.get('cov_aa', amcl.get('initial_cov_aa', 0.03)))
        msg.pose.covariance = cov
        self.initialpose_pub.publish(msg)

    def refresh_localization_while_stopped(self, now):
        # AMCL's motion threshold can otherwise make a covariance stop permanent:
        # no movement -> no measurement update -> covariance never recovers.
        # Request a stationary scan update asynchronously, keeping output at zero.
        if now-self.nomotion_last < 1. or not self.nomotion_client.service_is_ready():
            return
        if self.nomotion_future is not None and not self.nomotion_future.done():
            return
        self.nomotion_last=now
        self.nomotion_future=self.nomotion_client.call_async(Empty.Request())

    def find_nearest(self, pose, globally=False):
        if globally:
            d = np.hypot(self.path_xy[:, 0] - pose[0], self.path_xy[:, 1] - pose[1])
            return int(np.argmin(d))
        lo = self.nearest_idx - self.proj_back
        idxs = (np.arange(lo, lo + self.proj_back + self.proj_fwd) % self.n_path)
        d = np.hypot(self.path_xy[idxs, 0] - pose[0], self.path_xy[idxs, 1] - pose[1])
        return int(idxs[int(np.argmin(d))])

    def target_index(self, start_idx, lookahead):
        target_s = (self.path_s[start_idx] + lookahead) % self.path_len
        return int(np.searchsorted(self.path_s, target_s) % self.n_path)

    def min_speed_over_arc(self, a, b):
        if b >= a:
            return float(self.path_speed[a:b + 1].min())
        return float(np.concatenate([self.path_speed[a:], self.path_speed[:b + 1]]).min())

    def handle_keys(self):
        for line in self.kb.take():
            if line in ('go', 'g', 'start'):
                self.request_go('keyboard')
            elif line in ('e', 'estop', 'stop'):
                self.set_estop(source='keyboard')
            elif line in ('q', 'quit'):
                self.exit_reason = 'operator quit'
                self.finished = True

    def control_step(self):
        _tick = time.time()
        if self.tick_prev is not None:
            self.tick_dt = _tick - self.tick_prev
            self.tick_dt_max = max(self.tick_dt_max, self.tick_dt)
            if self.tick_dt > 2.0 / max(self.rate_hz, 1.0):
                self.tick_late += 1
            self.tick_hist.append(self.tick_dt)
            if len(self.tick_hist) > 20000:
                self.tick_hist.pop(0)
        self.tick_prev = _tick
        self.handle_keys()
        self.ensure_status_subscription(now=_tick)
        self.publish_state(_tick)
        if self.finished:
            self.halt()
            return
        pose, age = self.map_pose()
        self.pose = pose
        now = time.time()
        self.pose_t = None if age is None else (now - age)
        if age is not None:
            self.tf_age_max = max(self.tf_age_max, age)

        if not self.initialized:
            if pose is None:
                self.halt()
                return
            if not self.wait_for_localization(now):
                self.halt()
                return
            fails, notes = self.selfcheck()
            if self.settle_pending(now):
                self.halt()
                return
            self.selfcheck_result = {'fails': fails, 'notes': notes}
            bar = '=' * 72
            print('')
            print(bar)
            print('  SELF CHECK')
            for n in notes:
                print('    %s  %s' % ('WARN' if n.startswith('WARNING') else 'ok  ', n))
            for fl in fails:
                print('    FAIL  %s' % fl)
            print(bar)
            if self.manual_mode:
                self.log('--manual-mode-confirmed: motion_mode is not checked at start or while '
                         'driving; the operator confirmed Ackermann steering with the wheels off '
                         'the ground')
            if fails and not self.args.force:
                print('  REFUSING TO START - fix the above, or pass --force to override')
                print(bar)
                self.exit_reason = 'self check failed: %s' % '; '.join(fails)
                self.finished = True
                return
            if fails:
                self.log('--force: starting with %d failed checks' % len(fails))
            self.nearest_idx = self.find_nearest(pose, globally=True)
            self.start_idx = self.nearest_idx
            self.initialized = True
            self.progress = 0
            self.start_time = now
            self.lap_start = now
            self.last_progress_t = now
            self.lap_lat_abs = []
            print('')
            print('  path %d points, %.2f m, speed %.2f..%.2f m/s, mode %s (v<=%.2f, a_lat<=%.2f)'
                  % (self.n_path, self.path_len, self.path_speed.min(), self.path_speed.max(),
                     self.args.mode, self.speed_max, self.a_lat_mode))
            print('  start index %d, laps to run %s' % (self.start_idx, self.args.laps or 'until stopped'))
            print('  lap plausibility floor %.1f s (%.2f m at %.2f m/s x %.2f); speed cap %s'
                  % (self.lap_min_s, self.path_len, self.speed_max, self.lap_min_fraction,
                     'none' if self.speed_cap is None else '%.2f m/s' % self.speed_cap))
            if self.args.yes:
                self.started = True
                print('  --yes: starting immediately')
            elif self.go_pending and not self.estop:
                self.started = True
                print('  출발 준비 완료 — 먼저 받아 둔 출발 신호로 출발한다')
            else:
                print('  출발 준비 완료 — launch 터미널에 go 를 치고 Enter. '
                      '비상정지 stop, 해제 clear, 위치 재설정 pose')
            print('')
            sys.stdout.flush()
            return

        if not self.started or self.estop:
            self.state = 'estop' if self.estop else 'wait'
            if not self.estop and self.initialized and not self.halted:
                self.restart_pose_fix()
            self.halt()
            self.record(pose, age, 0.0, 0.0, 0.0, 0.0)
            return

        if pose is None or age is None or age > self.tf_stop:
            self.state = 'tf_lost'
            self.halt()
            self.kappa_prev = 0.0
            self.lat_i = 0.0
            if now - getattr(self, '_tf_log', 0.0) > 1.0:
                self._tf_log = now
                self.log('map -> base_link %s, holding stop'
                         % ('missing' if age is None else 'is %.2f s old' % age))
            self.record(pose, age, 0.0, 0.0, 0.0, 0.0)
            self.check_stall(now, 0.0)
            return

        candidate_idx=self.find_nearest(pose)
        self.pre_corner_fix(now)
        self.planning_input=(tuple(pose),self.pose_t,candidate_idx,float(self.v_meas),
                             float(self.kappa_prev),float(self.lat_i))
        quality = ([] if self.session.sim else vehicle_status_issues(
            *self.vehicle_state,now,self.cfg,self.manual_mode))
        if self.scan_usable is False:
            quality.append('scan_invalid')
        cov = self.localization_cov()
        cov_ok, self.cov_along, self.cov_across = cov_gate_ok(
            cov, getattr(self, '_amcl_cov_xy', 0.0), cov_heading(self, pose),
            float(self.sck.get('cov_xy_max', .25)),
            float(self.sck.get('cov_yaw_max', .20)),
            float(self.sck.get('cov_along_max', .60)))
        if cov_ok is False:
            quality.append('localization_untrusted')
        if self.last_odom_t is None or now-self.last_odom_t > .5:
            quality.append('odom_stale')
        if not math.isfinite(self.v_meas):
            quality.append('odom_nonfinite')
        if quality:
            self.remote_estop_if_needed(quality)
            if quality != getattr(self, '_last_quality_stop', None):
                self.log('holding, input quality: %s; covariance=%r, odom_age=%r'
                         % (','.join(quality),cov,None if self.last_odom_t is None
                            else now-self.last_odom_t))
            self._last_quality_stop=quality
            self.state = 'input_lost'
            self.stop_reasons = quality
            self.halt()
            if 'localization_untrusted' in quality:
                if self.untrusted_since is None:
                    self.untrusted_since = now
                self.refresh_localization_while_stopped(now)
                self.recover_localization_if_due(now)
            self.lat_i = 0.
            self.kappa_prev = 0.
            self.record(pose,age,0.,0.,0.,0.)
            self.check_stall(now,0.)
            return
        self._last_quality_stop=None
        self.untrusted_since = None
        self.last_trusted_pose = (float(pose[0]), float(pose[1]), float(pose[2]))

        idx = candidate_idx
        d = (idx - self.nearest_idx) % self.n_path
        if d > self.n_path // 2:
            d -= self.n_path
        self.idx_jump = int(d)
        self.loop_dt = 0.0 if self.last_ctl is None else (now - self.last_ctl)
        if self.loop_dt > 0:
            self.ctl_dt_max = max(self.ctl_dt_max, self.loop_dt)
            if self.loop_dt > 2.0 / max(self.rate_hz, 1.0):
                self.ctl_late_count += 1
        self.progress += d
        self.nearest_idx = idx
        if self.progress >= self.n_path:
            self.progress -= self.n_path
            lap_t = now - self.lap_start
            if lap_t < self.lap_min_s:
                self.laps_rejected.append({'t': self.run_time(), 'time_s': lap_t,
                                           'idx': idx, 'idx_jump': self.idx_jump,
                                           'floor_s': self.lap_min_s})
                self.log('lap rejected: %.2f s is under the %.2f s plausibility floor '
                         '(%.2f m at %.2f m/s x %.2f); the position jumped, not counted'
                         % (lap_t, self.lap_min_s, self.path_len, self.speed_max,
                            self.lap_min_fraction))
            else:
                self.lap_count += 1
                worst = max(self.lap_lat_abs) if self.lap_lat_abs else float('nan')
                self.laps.append({'lap': self.lap_count, 'time_s': lap_t,
                                  'max_abs_lat_err_m': worst,
                                  'mean_abs_lat_err_m': diaglib.mean(self.lap_lat_abs)})
                self.log('lap %d: %.2f s, max |lateral error| %.3f m'
                         % (self.lap_count, lap_t, worst))
                self.lap_start = now
                self.lap_lat_abs = []
                if self.args.laps and self.lap_count >= self.args.laps:
                    self.exit_reason = 'completed %d laps' % self.lap_count
                    self.finished = True
                    self.halt()
                    return

        if self.last_prog_idx is not None:
            step = (idx - self.last_prog_idx) % self.n_path
            if step > self.n_path // 2:
                step -= self.n_path
            self.path_progress_m += step * self.planner.mean_ds
        self.last_prog_idx = idx

        with self.plan_lock:
            snap = self.plan
        self.rejoin_obs_pts = np.empty((0, 2)) if snap is None else snap.obs_pts
        self.rejoin_snap_off = None if snap is None else snap.offset
        self.recovery_dynamic = () if snap is None else snap.dynamic_obstacles
        self.recovery_dynamic_age = (0. if snap is None or snap.scan_t is None
                                     else max(0., now - snap.scan_t))
        self.plan_age_now = plan_age_of(snap, now)
        scan_age = None if self.last_scan_t is None else now - self.last_scan_t

        nrm = self.path_normals[idx]
        lat_err = float((pose[0] - self.path_xy[idx, 0]) * nrm[0] +
                        (pose[1] - self.path_xy[idx, 1]) * nrm[1])
        head_err = rl.wrap(pose[2] - float(self.path_heading[idx]))
        try:
            _fp = ob.footprint(pose[0], pose[1], pose[2], self.body_len, self.body_wid,
                               n_side=3)
            self.body_wall_clr = float(self.field.clearance_pts(_fp).min())
        except Exception:
            self.body_wall_clr = -1.0
        try:
            self.body_obs_clr = ob.solid_body_obstacle_distance(
                pose, self.body_len, self.body_wid, self.rejoin_obs_pts)
        except Exception:
            self.body_obs_clr = -1.0
        tracking_err = lat_err - (0.0 if snap is None else float(snap.offset[idx]))
        nominal_blocked = bool(
            snap is not None and float(snap.cap[idx]) <= 1e-6
            and any(not item.get('feasible', False) for item in snap.info)
            and self.plan_age_now is not None and self.plan_age_now <= self.plan_stop_after
            and scan_age is not None and scan_age <= self.scan_stop_after
            and age <= self.tf_stop)
        # The tangent of the offset route includes its entry/exit ramps.
        behind, ahead = (idx - 1) % self.n_path, (idx + 1) % self.n_path
        tangent = self.path_xy[ahead] - self.path_xy[behind]
        if snap is not None:
            tangent = tangent + self.path_normals[ahead] * snap.offset[ahead] \
                              - self.path_normals[behind] * snap.offset[behind]
        route_heading = math.atan2(float(tangent[1]), float(tangent[0]))
        rejoin_heading_error = (rl.wrap(pose[2] - route_heading)
                                 if math.hypot(*tangent) > 1e-6 else float('inf'))
        rejoin = self.rejoin_tick(now, pose, tracking_err, nominal_blocked,
                                  rejoin_heading_error)
        self.rejoin_rejects_total += self.rejoin_rejects
        self.lat_abs.append(abs(lat_err))
        self.lap_lat_abs.append(abs(lat_err))

        dt = min(.2,max(1e-3,self.tick_dt if self.tick_dt > 0. else 1.0/self.rate_hz))
        self.last_ctl = now

        snap_off = self.offset_full if snap is None else snap.offset
        snap_cap = self.speed_cap_full if snap is None else snap.cap
        dyn = self.dyn if snap is None else snap.dyn
        rejoining = self.rejoin_state != 'off'
        avoid_now = bool(snap is not None and snap.avoiding) or dyn.get('action', 'none') != 'none'
        ld_base = self.av_ld_base if avoid_now else self.ld_base
        ld_gain = self.av_ld_gain if avoid_now else self.ld_gain
        ld_min = self.av_ld_min if avoid_now else self.ld_min
        v_ref = max(float(self.path_speed[idx]), self.v_min)
        if avoid_now:
            v_ref = min(v_ref, float(snap_cap[idx]))
        dyn_cap_pre = dyn.get('speed_cap')
        if dyn_cap_pre is not None:
            v_ref = min(v_ref, max(float(dyn_cap_pre), self.v_min))
        v_ref = max(min(v_ref, self.speed_max), max(abs(self.v_meas), self.v_min))
        lookahead = max(ld_min, ld_base + ld_gain * v_ref)
        if rejoining:
            lookahead = self.rejoin_ld
        if self.ld_floor_enable:
            lookahead = max(lookahead, self.ld_floor)
        self.lookahead_now = lookahead
        tgt = self.target_index(idx, lookahead)
        if rejoining and rejoin and rejoin.get('reachable'):
            tgt = int(rejoin['idx'])
        off_tgt = float(snap_off[tgt])
        tx = self.path_xy[tgt, 0] + self.path_normals[tgt, 0] * off_tgt
        ty = self.path_xy[tgt, 1] + self.path_normals[tgt, 1] * off_tgt
        if self.field.clearance_at(tx, ty) < 0.5 * self.body_half:
            tx = float(self.path_xy[tgt, 0])
            ty = float(self.path_xy[tgt, 1])
            if now - getattr(self, '_tgt_log', 0.0) > 1.0:
                self._tgt_log = now
                self.log('lookahead target at idx %d sits in a wall cell, falling back to '
                         'the global path point' % tgt)
        dx, dy = tx - pose[0], ty - pose[1]
        local_x = math.cos(-pose[2]) * dx - math.sin(-pose[2]) * dy
        local_y = math.sin(-pose[2]) * dx + math.cos(-pose[2]) * dy
        ld2 = local_x * local_x + local_y * local_y
        kappa_pp = 0.0 if ld2 < 1e-6 else 2.0 * local_y / ld2

        dyn_action = dyn.get('action', 'none')
        if dyn_action == 'stop':
            if self.dyn_stop_since is None:
                self.dyn_stop_since = now
            dyn_held = now - self.dyn_stop_since
        else:
            self.dyn_stop_since = None
            dyn_held = 0.0
        self.plan_age_now = plan_age_of(snap, now)
        if self.plan_age_now is not None:
            self.plan_age_max = max(self.plan_age_max, self.plan_age_now)
        if not self.avoid_enable and self.plan_age_now is None:
            self.plan_age_now = 0.0
        scan_age = None if self.last_scan_t is None else (now - self.last_scan_t)
        dyn_cap = dyn.get('speed_cap')
        st = {'v_arc': min(self.min_speed_over_arc(idx, tgt), self.speed_max),
              'speed_max': (min(self.speed_max,
                                float(self.pre_cfg.get('speed_mps', 0.3)))
                            if self._pre_pending else self.speed_max),
              'plan_cap': float(snap_cap[idx]),
              'dyn_cap': None if dyn_cap is None else float(dyn_cap),
              'dyn_action': dyn_action, 'dyn_verified': dyn.get('motion_verified', False),
              'dyn_min_clear': float(dyn.get('min_clear', 9.9)),
              'dyn_held_s': dyn_held,
              'dyn_stop_hold_s': self.dynguard.stop_hold_s,
              'dyn_creep': self.dynguard.creep_speed,
              'tf_age': age, 'tf_slow': self.tf_slow, 'tf_stop': self.tf_stop,
              'tf_slow_factor': self.tf_slow_factor,
              'plan_age': self.plan_age_now,
              'plan_stop_after': self.plan_stop_after,
              'plan_slow_after': self.plan_slow_after,
              'plan_slow_factor': self.plan_slow_factor,
              'scan_age': scan_age, 'scan_stop_after': self.scan_stop_after,
              'rejoining': rejoining,
              'rejoin_speed': (min(self.rejoin_speed, self.wall_creep_speed)
                               if self.rejoin_creep else self.rejoin_speed),
              'rejoin_reachable': (rejoin is None or bool(rejoin.get('reachable'))),
              'v_min': self.v_min, 'v_gain': self.v_gain,
              'estop': bool(self.estop), 'halted': bool(self.halted)}
        if (rejoining and rejoin is not None and rejoin.get('reachable')
                and snap is not None and snap.dynamic_obstacles):
            # The global-path speed verdict describes another trajectory. The
            # fixed-target rejoin was checked above and its FINAL speed is
            # checked again below against both acceleration models.
            st['dyn_action']='none'
            st['dyn_cap']=None
        v_cmd, stop_reasons = decide_speed(st)
        v_cmd, stop_reasons = self.blocked_creep_tick(now, pose, snap, v_cmd, stop_reasons)
        self.blocked_reset_tick(now, stop_reasons)
        self.stop_reasons = stop_reasons
        plan_stale = 'plan_stale' in stop_reasons or 'no_plan' in stop_reasons
        slowed = age > self.tf_slow
        if stop_reasons and now - getattr(self, '_stop_log', 0.0) > 1.0:
            self._stop_log = now
            self.log('holding, stop reasons: %s' % ', '.join(stop_reasons))

        if avoid_now != getattr(self, '_was_avoiding', False):
            self.lat_i = 0.0
            self._was_avoiding = avoid_now
        i_gain = self.av_lat_i_gain if avoid_now else self.lat_i_gain
        i_clamp = self.av_lat_i_clamp if avoid_now else self.lat_i_clamp
        if abs(v_cmd) > 1e-3 and not self.estop and not rejoining:
            target_off = snap_off[idx]
            self.lat_i += -i_gain * (lat_err - target_off) * dt
            self.lat_i -= self.lat_i * (dt / max(self.lat_i_leak, 1e-3))
            self.lat_i = max(-i_clamp, min(i_clamp, self.lat_i))
        else:
            self.lat_i = 0.0

        kappa = kappa_pp + self.lat_i
        if self.bcreep_active:
            # The permission was "the corridor straight ahead is free", measured
            # from the raw scan. Steering at the path would curve into whatever
            # the plan could not get around, and the guard would refuse it.
            kappa = 0.
        kappa = max(-self.kappa_max, min(self.kappa_max, kappa))
        max_step = self.kappa_rate * dt
        kappa = max(self.kappa_prev - max_step, min(self.kappa_prev + max_step, kappa))
        if abs(v_cmd) < 1e-6:
            kappa = 0.
        self.kappa_prev = kappa

        mapped_near = np.empty((0, 2))
        if v_cmd > 1e-6 and snap is not None and len(snap.mapped_pts):
            reach = (max(v_cmd, abs(self.v_meas)) * self.dynguard.horizon_s
                     + math.hypot(self.body_len, self.body_wid) / 2 + self.rejoin_obs_margin)
            distance = np.linalg.norm(snap.mapped_pts - pose[:2], axis=1)
            mapped_near = snap.mapped_pts[distance <= reach]
        if v_cmd > 1e-6 and snap is not None and (rejoining or self.bcreep_active
                or snap.dynamic_obstacles or len(mapped_near)):
            deadline=time.monotonic()+self.guard_budget_s
            horizon=self.dynguard.horizon_s
            accel=float(self.cfg['limits']['a_long_max'])
            def actual_rollout(initial_speed, acceleration_limited):
                if rejoining:
                    return target_trajectory(self.checker,pose,(tx,ty),initial_speed,kappa,horizon,
                        require_reach=False,v_target=v_cmd if acceleration_limited else None,
                        accel=accel,deadline=deadline)
                return self.checker.rollout_fast(pose,initial_speed,kappa,snap_off,horizon=horizon,
                    start_idx=idx,deadline=deadline,v_target=v_cmd if acceleration_limited else None,
                    accel=accel,initial_lat_i=self.lat_i,lookahead_speed=v_ref,avoiding=avoid_now)
            trajectories=[actual_rollout(v_cmd,False),actual_rollout(abs(self.v_meas),True)]
            motion_age=max(0.,time.time()-snap.scan_t)
            moving_safe=all(ob.moving_trajectory_safety(t,snap.dynamic_obstacles,self.body_len,
                        self.body_wid,self.dynguard.clear_min,motion_age,
                        predict=self.dynguard.predictor)[0] for t in trajectories)
            static_safe=True
            if rejoining:
                # A car wedged against a wall is already inside the wall margin, so
                # demanding it here only refuses the creep the search just approved.
                # The obstacle margin stays: creeping may touch a wall, never a box.
                wall_need = 0. if getattr(self,'rejoin_creep',False) else self.rejoin_margin
                for trajectory in trajectories:
                    oc,wc=trajectory_clearances(self.checker,trajectory,snap.obs_pts)
                    if not rejoin_is_safe(oc,wc,self.rejoin_obs_margin,wall_need,
                                          cur_obs_clear=self.body_obs_clr):
                        static_safe=False
                        break
            elif self.bcreep_active:
                # The map may be the thing that is wrong, so the wall margin is
                # dropped here. Every obstacle the laser sees keeps its margin.
                pts = snap.obs_pts if len(snap.obs_pts) else mapped_near
                for trajectory in trajectories:
                    oc, wc = trajectory_clearances(self.checker, trajectory, pts)
                    self.bcreep_min_obs_clear = min(self.bcreep_min_obs_clear, oc)
                    if oc < self.rejoin_obs_margin:
                        static_safe = False
                        break
            elif len(mapped_near):
                for trajectory in trajectories:
                    oc, wc = trajectory_clearances(self.checker, trajectory, mapped_near)
                    if oc < self.rejoin_obs_margin or wc < self.wall_margin:
                        static_safe = False
                        break
            timed_out=any(t is None for t in trajectories) or time.monotonic()>=deadline
            if timed_out or not moving_safe or not static_safe:
                prefix = ('rejoin' if rejoining else
                          'blocked_creep' if self.bcreep_active else
                          'mapped_obstacle' if len(mapped_near)
                          and (not static_safe or not snap.dynamic_obstacles) else 'dynamic')
                stop_reasons.append(prefix+'_guard_timeout' if timed_out
                                    else prefix+'_actual_blocked')
                v_cmd=kappa=0.
                self.kappa_prev=self.lat_i=0.
                if now-getattr(self,'_actual_guard_log',0.)>1.:
                    self._actual_guard_log=now
                    self.log('holding: final command trajectory %s (%s)'
                             % ('timed out' if timed_out else 'is unsafe', prefix))

        v_cmd = self.publish_cmd(float(v_cmd), float(kappa))
        if abs(v_cmd) < 1e-6:
            self.kappa_prev = 0.
        if rejoining:
            self.state = 'rejoin'
        elif self.bcreep_active:
            self.state = 'blocked_creep'
        elif plan_stale:
            self.state = 'plan_stale'
        else:
            self.state = 'slow_tf' if slowed else 'run'
        self.record(pose, age, lat_err, head_err, kappa, v_cmd, kappa_pp)
        self.check_stall(now, v_cmd)

    def rejoin_pick_target(self, pose, lat_err, obs_pts=None, snap_off=None,
                           budget_s=None):
        if self.checker is None:
            return None
        n_ahead = max(4, int(round(self.rejoin_search_m / self.planner.mean_ds)))
        if obs_pts is None:
            obs_pts = np.empty((0, 2))
        best = None
        self.rejoin_rejects = 0
        deadline = time.monotonic() + (getattr(self, 'rejoin_budget_s', 0.02)
                                       if budget_s is None else budget_s)
        span = max(1, n_ahead - 1)
        order = rejoin_candidate_order(getattr(self, 'rejoin_cursor', 1), span)
        creep = None
        blocked_s = (0.0 if getattr(self, 'rejoin_blocked_since', None) is None
                     else max(0.0, time.time() - self.rejoin_blocked_since))
        creep_allowed = bool(
            getattr(self, 'wall_creep_after_s', 0.0) > 0.0
            and blocked_s >= self.wall_creep_after_s
            and math.isfinite(self.body_wall_clr) and 0.0 <= self.body_wall_clr
            and self.body_wall_clr < self.rejoin_margin + 0.03)
        self.rejoin_creep = False
        steep = None
        arrive_max = float(getattr(self, 'rejoin_arrive_max', 0.0) or 0.0)
        for pos, k in enumerate(order):
            # Always try one candidate per call, or a starved budget would set
            # the cursor back to where it already was and never advance.
            if pos and time.monotonic() >= deadline:
                # The pose does not change while the car is held, so starting
                # from the first candidate again would retry the same few for
                # ever. Resume from here on the next tick instead.
                self.rejoin_cursor = order[pos]
                self.rejoin_cursor_resumes = getattr(self, 'rejoin_cursor_resumes', 0) + 1
                rejoin_why_add(self, 'budget')
                if steep is not None:
                    # Out of time: a steep but safe target beats holding still.
                    best = steep[1]
                    self.rejoin_cursor = 1
                break
            i = (self.nearest_idx + k) % self.n_path
            offset = 0.0 if snap_off is None else float(snap_off[i])
            x = float(self.path_xy[i, 0] + self.path_normals[i, 0] * offset)
            y = float(self.path_xy[i, 1] + self.path_normals[i, 1] * offset)
            yaw = float(self.path_heading[i])
            fp = ob.footprint(x, y, yaw, self.body_len, self.body_wid, n_side=3)
            if float(self.field.clearance_pts(fp).min()) < self.rejoin_margin:
                rejoin_why_add(self, 'wall_cell')
                continue
            dx, dy = x - pose[0], y - pose[1]
            along = dx * math.cos(pose[2]) + dy * math.sin(pose[2])
            if along <= 0.05:
                rejoin_why_add(self, 'behind')
                continue
            d = math.hypot(dx, dy)
            kappa_need = 0.0
            ly = -dx * math.sin(pose[2]) + dy * math.cos(pose[2])
            if d > 1e-6:
                kappa_need = abs(2.0 * ly / (d * d))
            if kappa_need > self.kappa_max:
                rejoin_why_add(self, 'kappa')
                continue
            if self.checker is not None:
                try:
                    oc, wc = rejoin_path_clear(
                        self.checker, pose, (x, y), obs_pts,
                        v=max(self.rejoin_speed, abs(self.v_meas)),
                        kappa0=self.kappa_prev, horizon=self.rejoin_horizon,
                        dt=getattr(self, 'rejoin_dt', 0.05),
                        dynamic_obstacles=self.recovery_dynamic,
                        age=getattr(self, 'recovery_dynamic_age',
                                    max(self.plan_age_now or 0.0, 0.0)), deadline=deadline)
                except Exception as exc:
                    # A silent reject here disables the whole recovery, so say
                    # it once instead of holding for ever without a reason.
                    oc, wc = -1.0, -1.0
                    log = getattr(self, 'log', None)
                    if callable(log) and not getattr(self, '_rejoin_clear_warned', False):
                        self._rejoin_clear_warned = True
                        log('rejoin clearance check raised %s: %s'
                            % (type(exc).__name__, exc))
                if not rejoin_is_safe(oc, wc, self.rejoin_obs_margin,
                                      self.rejoin_margin,
                                      cur_obs_clear=self.body_obs_clr):
                    # A car wedged against a wall cannot keep the wall margin on
                    # any forward arc. The rules allow touching a wall and keep
                    # driving; standing still for 5 s fails Fully Autonomous. So
                    # remember this candidate as a creep fallback and go on.
                    if (creep_allowed and creep is None
                            and rejoin_is_safe(oc, wc, self.rejoin_obs_margin, 0.0,
                                               cur_obs_clear=self.body_obs_clr)):
                        creep = (i, d, kappa_need)
                    self.rejoin_rejects += 1
                    rejoin_why_add(self, 'path_clear')
                    continue
            # A close first target can be reachable while the commanded speed
            # carries the car into an obstacle beyond it. Reject it here so a
            # later candidate is tried, instead of repeatedly selecting a target
            # which the final command guard must stop on every tick.
            guard = getattr(self, 'dynguard', None)
            cfg = getattr(self, 'cfg', {})
            if not rejoin_future_is_safe(
                    self.checker, pose, (x, y), obs_pts, self.rejoin_speed,
                    self.v_meas, self.kappa_prev,
                    getattr(guard, 'horizon_s', 2.), self.rejoin_obs_margin,
                    self.rejoin_margin, self.body_obs_clr,
                    dynamic_obstacles=self.recovery_dynamic,
                    dynamic_margin=getattr(guard, 'clear_min', .18),
                    age=getattr(self, 'recovery_dynamic_age',
                                max(self.plan_age_now or 0.0, 0.0)),
                    accel=float(cfg.get('limits', {}).get('a_long_max', .6)),
                    deadline=deadline, dt=getattr(self, 'rejoin_dt', 0.05)):
                if (creep_allowed and creep is None and rejoin_future_is_safe(
                        self.checker, pose, (x, y), obs_pts, self.wall_creep_speed,
                        self.v_meas, self.kappa_prev,
                        getattr(guard, 'horizon_s', 2.), self.rejoin_obs_margin, 0.0,
                        self.body_obs_clr,
                        dynamic_obstacles=self.recovery_dynamic,
                        dynamic_margin=getattr(guard, 'clear_min', .18),
                        age=getattr(self, 'recovery_dynamic_age',
                                    max(self.plan_age_now or 0.0, 0.0)),
                        accel=float(cfg.get('limits', {}).get('a_long_max', .6)),
                        deadline=deadline, dt=getattr(self, 'rejoin_dt', 0.05))):
                    creep = (i, d, kappa_need)
                self.rejoin_rejects += 1
                rejoin_why_add(self, 'future_clear')
                continue
            if arrive_max > 0.0:
                # A pure-pursuit arc to the target turns the heading by twice
                # the bearing of the target, so this is the arrival heading.
                arrive = pose[2] + 2.0 * math.atan2(ly, along)
                err = abs(math.atan2(math.sin(arrive - yaw), math.cos(arrive - yaw)))
                if err > arrive_max:
                    if steep is None or err < steep[0]:
                        steep = (err, (i, d, kappa_need))
                    rejoin_why_add(self, 'arrive_heading')
                    continue
            best = (i, d, kappa_need)
            self.rejoin_cursor = 1
            break
        else:
            self.rejoin_cursor = 1
            if steep is not None:
                # Nothing ahead lines up within the limit: take the gentlest.
                best = steep[1]
        if best is None and creep is not None:
            self.rejoin_creep = True
            self.wall_creep_events += 1
            self.rejoin_cursor = 1
            if time.time() - getattr(self, '_creep_log', 0.0) > 2.0:
                self._creep_log = time.time()
                self.log('rejoin wedged at %.3f m from the wall for %.1f s: creeping to the '
                         'path at %.2f m/s with no wall margin'
                         % (self.body_wall_clr, blocked_s, self.wall_creep_speed))
            return creep
        return best

    def blocked_creep_tick(self, now, pose, snap, v_cmd, stop_reasons):
        """Only a plan that found nothing may be overridden, and only forward."""
        self.bcreep_active = False
        self.bcreep_scan_clear_now = None
        only_plan = bool(stop_reasons) and not (set(stop_reasons) - {'blocked', 'no_plan'})
        if not only_plan or not self.bcreep_enable or self.estop or self.halted:
            self.bcreep_blocked_since = None
            self.bcreep_since = None
            self.bcreep_from = None
            self.bcreep_gave_up = False
            return v_cmd, stop_reasons
        if self.bcreep_blocked_since is None:
            self.bcreep_blocked_since = now
        if now - self.bcreep_blocked_since < self.bcreep_after_s:
            return v_cmd, stop_reasons
        if self.bcreep_gave_up:
            return v_cmd, stop_reasons + ['creep_given_up']
        if self.bcreep_vehicle_skip and vehicle_ahead(
                pose, getattr(snap, 'vehicles', ()), self.body_half + 0.05,
                self.bcreep_vehicle_range, self.bcreep_vehicle_moved_s,
                self.bcreep_vehicle_size):
            self.bcreep_refuse('vehicle_ahead')
            if now - self.bcreep_last_log > 2.0:
                self.bcreep_last_log = now
                self.log('앞에 최근 움직인 차가 있다: 서서히 전진하지 않고 동적 가드의 '
                         '추종 간격에 맡긴다 (%.1f s 이상 멈춰 있으면 정물로 본다)'
                         % self.bcreep_vehicle_moved_s)
            return v_cmd, stop_reasons + ['creep_vehicle_ahead']
        clear = forward_scan_clear(pose, None if snap is None else snap.scan_pts,
                                   self.body_half + 0.05, 0.5 * self.body_len)
        self.bcreep_scan_clear_now = clear
        if clear is None:
            self.bcreep_refuse('no_scan')
            return v_cmd, stop_reasons + ['creep_no_scan']
        if clear < self.bcreep_scan_clear - 1e-9:
            self.bcreep_refuse('scan_clear')
            return v_cmd, stop_reasons + ['creep_scan_blocked']
        if self.bcreep_since is None:
            self.bcreep_since = now
            self.bcreep_from = (float(pose[0]), float(pose[1]))
            self.bcreep_events += 1
        moved = (0.0 if self.bcreep_from is None
                 else math.hypot(pose[0] - self.bcreep_from[0], pose[1] - self.bcreep_from[1]))
        if now - self.bcreep_since > self.bcreep_max_s:
            if moved < self.bcreep_progress_m:
                self.bcreep_gave_up = True
                self.log('앞이 막혀 %.0f s 동안 서서히 전진했지만 %.2f m 밖에 못 갔다: 정지 유지'
                         % (now - self.bcreep_since, moved))
                return v_cmd, stop_reasons + ['creep_given_up']
            # It is moving, so measure the next window from here instead of
            # letting one early metre excuse an hour of standing still.
            self.bcreep_since = now
            self.bcreep_from = (float(pose[0]), float(pose[1]))
        self.bcreep_min_scan_clear = min(self.bcreep_min_scan_clear, clear)
        self.bcreep_seconds += max(0.0, min(float(getattr(self, 'tick_dt', 0.0)), 0.2))
        self.bcreep_active = True
        if now - self.bcreep_last_log > 2.0:
            self.bcreep_last_log = now
            self.log('계획이 %.1f s 막혔다 (%s): 앞 %.2f m 가 비어 있어 %.2f m/s 로 전진한다'
                     % (now - self.bcreep_blocked_since, ','.join(stop_reasons), clear,
                        self.bcreep_speed))
        return min(self.bcreep_speed, self.speed_max), []

    def blocked_reset_tick(self, now, stop_reasons):
        """Ask the scan thread to forget the runtime static tracks once."""
        only_plan = bool(stop_reasons) and not (
            set(stop_reasons) - {'blocked', 'no_plan', 'creep_scan_blocked',
                                 'creep_no_scan', 'creep_given_up', 'creep_vehicle_ahead',
                                 'blocked_creep_actual_blocked'})
        since = getattr(self, 'bcreep_blocked_since', None)
        if not only_plan or since is None:
            self.treset_events = 0
            return False
        if self.treset_after_s <= 0.0 or self.treset_events >= self.treset_max:
            return False
        if now - since < self.treset_after_s:
            return False
        if self.treset_events and now - self.treset_last < self.treset_grace_s:
            return False
        self.treset_last = now
        self.treset_events += 1
        self.treset_requests = getattr(self, 'treset_requests', 0) + 1
        self.treset_requested = True
        self.log('계획이 %.1f s 막혔다: 런타임 정적 트랙을 비우고 다시 계획한다 '
                 '(%d/%d, 맵에 있는 장애물은 그대로)'
                 % (now - since, self.treset_events, self.treset_max))
        return True

    def apply_track_reset(self):
        """Runs on the scan thread, which owns the tracker."""
        if not getattr(self, 'treset_requested', False):
            return False
        self.treset_requested = False
        tracker = getattr(self, 'tracker', None)
        if tracker is not None:
            disp = float(getattr(self, 'bcreep_vehicle_disp', 0.30))
            keep = [t for t in tracker.tracks
                    if not (getattr(t, 'confirmed', False) and getattr(t, 'static', False))
                    or track_has_moved(t, disp)]
            self.treset_dropped = (getattr(self, 'treset_dropped', 0)
                                   + len(tracker.tracks) - len(keep))
            tracker.tracks = keep
        planner = getattr(self, 'planner', None)
        if planner is not None and hasattr(planner, 'sweeps'):
            planner.sweeps = []
        self.treset_applied = getattr(self, 'treset_applied', 0) + 1
        return True

    def bcreep_refuse(self, key):
        self.bcreep_refused[key] = self.bcreep_refused.get(key, 0) + 1

    def rejoin_tick(self, now, pose, lat_err, nominal_blocked=False, heading_error=0.):
        mag = abs(lat_err)
        self.max_lat_err_seen = max(self.max_lat_err_seen, mag)
        self.rejoin_armed = True
        if self.rejoin_state == 'off':
            if mag < self.rejoin_trigger and not nominal_blocked:
                self._rejoin_hi_since = None
                return None

            if not nominal_blocked:
                # Plain path following pulls a lateral error in at full speed.
                # Taking over at the recovery speed is slower, so the recovery
                # waits to see whether the error survives a second of driving.
                # A car held at zero by something else never had that second.
                last = getattr(self, 'last_cmd', None)
                driving = bool(last is not None and abs(float(last[0])) > 1e-3)
                since = getattr(self, '_rejoin_hi_since', None)
                if since is None or not driving:
                    since = self._rejoin_hi_since = now
                if now - since < getattr(self, 'rejoin_trigger_hold_s', 1.0):
                    return None
            self._rejoin_hi_since = None
            if now < getattr(self, 'rejoin_suppressed_until', 0.0):
                return None
            self.rejoin_state = 'forward'
            self.rejoin_since = now
            self.lat_i = 0.0
            self.depart_events.append({'t': self.run_time(), 'lat_err': lat_err,
                                       'idx': self.nearest_idx})
            cause = 'blocked_plan' if nominal_blocked else 'tracking_error'
            self.log('REJOIN: %s, lateral error %.3f m, forward recovery at %.2f m/s'
                     % (cause, lat_err, self.rejoin_speed))
            self.rejoin_events.append({'t': self.run_time(), 'event': 'forward_start',
                                       'lat_err': lat_err, 'cause': cause})
        # Small tracking error cannot hand control back to a zero-speed plan.
        if (mag < self.rejoin_clear and not nominal_blocked
                and math.isfinite(heading_error)
                and abs(heading_error) <= getattr(self, 'rejoin_clear_heading', .25)):
            self.log('REJOIN: back on the path at %.3f m after %.1f s'
                     % (lat_err, now - self.rejoin_since))
            self.rejoin_events.append({'t': self.run_time(), 'event': 'cleared',
                                       'lat_err': lat_err,
                                       'heading_err': heading_error,
                                       'held_s': now - self.rejoin_since})
            self.rejoin_state = 'off'
            self.rejoin_target = None
            self.lat_i = 0.0
            return None
        tgt = self.rejoin_pick_target(pose, lat_err, self.rejoin_obs_pts,
                                      self.rejoin_snap_off)
        self.rejoin_target = None if tgt is None else tgt[0]
        moved = self.moved_window_m
        last = getattr(self, 'last_cmd', None)
        asked_to_move = bool(last is not None and abs(float(last[0])) > 1e-3)
        blocked = (tgt is None) or (asked_to_move and 0.0 <= moved <= self.motion_eps)
        if blocked:
            if self.rejoin_blocked_since is None:
                self.rejoin_blocked_since = now
        else:
            self.rejoin_blocked_since = None
        if self.rejoin_blocked_since is not None:
            self.rejoin_blocked_s_max = max(getattr(self, 'rejoin_blocked_s_max', 0.0),
                                            now - self.rejoin_blocked_since)
        if self.rejoin_blocked_since is not None and \
                now - self.rejoin_blocked_since > self.rejoin_block_s:
            if (tgt is None and now - self.rejoin_blocked_since
                    > getattr(self, 'rejoin_handover_s', 0.5)):
                self.log('rejoin found no target for %.1f s (lateral error %.3f m, plan %s): '
                         'handing back to the frenet plan from here'
                         % (now - self.rejoin_blocked_since, lat_err,
                            'blocked' if nominal_blocked else 'clear'))
                self.rejoin_events.append({'t': self.run_time(), 'event': 'handover_to_plan',
                                           'lat_err': lat_err})
                self.rejoin_state = 'off'
                self.rejoin_target = None
                self.rejoin_blocked_since = None
                self.rejoin_suppressed_until = now + getattr(self, 'rejoin_suppress_s', 2.0)
                self.rejoin_giveups = getattr(self, 'rejoin_giveups', 0) + 1
                self.lat_i = 0.0
                return None
            if now - getattr(self, '_norev_warn', 0.0) > 5.0:
                self._norev_warn = now
                self.log('REJOIN: forward recovery blocked for %.1f s, holding'
                         % (now - self.rejoin_blocked_since))
        if tgt is None:
            return {'reachable': False}
        i, d, kn = tgt
        return {'reachable': True, 'idx': i, 'dist': d, 'kappa': kn}

    def settle_pending(self, now):
        if not hasattr(self, '_settle_t0'):
            self._settle_t0 = now
        return (now - self._settle_t0) < float(self.sck.get('settle_s', 3.0))

    def measured_motion(self, now):
        p = self.pose
        if p is None:
            return 0.0
        self.motion_hist.append((now, p[0], p[1]))
        while len(self.motion_hist) > 2 and self.motion_hist[0][0] < now - self.motion_window:
            self.motion_hist.pop(0)
        if len(self.motion_hist) < 2 or (now - self.motion_hist[0][0]) < 0.3:
            return None
        o = self.motion_hist[0]
        return math.hypot(p[0] - o[1], p[1] - o[2])

    def check_stall(self, now, v_cmd):
        moved = self.measured_motion(now)
        odom_moving = abs(self.v_meas) > self.motion_speed_eps
        if moved is None:
            moving = odom_moving
        else:
            moving = (moved > self.motion_eps) and odom_moving
        self.moved_window_m = -1.0 if moved is None else moved
        if moving:
            if self.stop_run_start is not None:
                self.max_stop_s = max(self.max_stop_s, now - self.stop_run_start)
                self.stop_run_start = None
        else:
            if self.stop_run_start is None:
                self.stop_run_start = now
            self.max_stop_s = max(self.max_stop_s, now - self.stop_run_start)
            if (now - self.stop_run_start) > self.standstill_log_s and \
                    now - getattr(self, '_hard_log', 0.0) > 5.0:
                self._hard_log = now
                self.log('standstill has lasted %.1f s, past the %.1f s supervisor limit'
                         % (now - self.stop_run_start, self.standstill_log_s))
        if moving:
            self.stopped_since = None
        elif self.stopped_since is None:
            self.stopped_since = now
        elif now - self.stopped_since > 5.0 and not getattr(self, '_warned_5s', False):
            self._warned_5s = True
            self.log('WARNING: standing still for more than 5 s - a real run would be '
                     'judged as not fully autonomous')
        if self.args.stall_timeout and self.last_progress_t is not None:
            if abs(self.v_meas) > 0.03:
                self.last_progress_t = now
            elif now - self.last_progress_t > self.args.stall_timeout:
                self.exit_reason = ('stalled: no movement for %.0f s'
                                    % self.args.stall_timeout)
                self.log(self.exit_reason)
                self.finished = True
        if self.args.duration and self.start_time and now - self.start_time > self.args.duration:
            self.exit_reason = 'duration %.0f s reached' % self.args.duration
            self.finished = True

    def rejoin_row(self):
        if self.rejoin_state == 'off':
            return 'off' if self.rejoin_armed else 'unarmed'
        if getattr(self, 'rejoin_creep', False):
            return 'creep'
        return 'forward' if self.rejoin_target is not None else 'no_target'

    def record(self, pose, age, lat_err, head_err, kappa, v_cmd, kappa_pp=0.0):
        self.banner_once()
        if self.exam_log:
            key = (self.state, ';'.join(self.stop_reasons), self.lap_count,
                   int(self.avoiding), int(self.estop), int(self.started))
            now = self.run_time()
            if key == self._slim_key and now - self._slim_t < SLIM_PERIOD_S:
                return
            self._slim_key = key
            self._slim_t = now
        gx = gy = gyaw = err = eyaw = None
        if self.gt is not None and self.T_map_gt is not None and pose is not None:
            g = rl.se2_compose(self.T_map_gt, self.gt)
            gx, gy, gyaw = g
            err = math.hypot(pose[0] - gx, pose[1] - gy)
            eyaw = rl.wrap(pose[2] - gyaw)
            self.loc_err.append((err, abs(eyaw)))
        cov = self.localization_cov()
        if cov is not None and not all(math.isfinite(v) for v in cov):
            cov = None
        cxy = getattr(self, '_amcl_cov_xy', None)
        if cxy is not None and not math.isfinite(cxy):
            cxy = None
        self.rows.append({
            't': round(self.run_time(), 4), 'lap': self.lap_count, 'mode': self.args.mode,
            'state': self.state, 'stop_reasons': ';'.join(self.stop_reasons),
            'map_x': None if pose is None else round(pose[0], 4),
            'map_y': None if pose is None else round(pose[1], 4),
            'map_yaw': None if pose is None else round(pose[2], 5),
            'tf_age': None if age is None else round(age, 4),
            'idx': self.nearest_idx, 'lat_err': round(lat_err, 5),
            'head_err': round(head_err, 5), 'kappa_cmd': round(kappa, 5),
            'kappa_pp': round(kappa_pp, 5), 'lat_i': round(self.lat_i, 5),
            'v_cmd': round(v_cmd, 4), 'v_meas': round(self.v_meas, 4),
            'avoiding': int(self.avoiding), 'obs_cells': self.obs_count,
            'obs_offset': round(float(self.offset_full[self.nearest_idx]), 4),
            'speed_cap': round(float(self.speed_cap_full[self.nearest_idx]), 4),
            'gt_x': None if gx is None else round(gx, 4),
            'gt_y': None if gy is None else round(gy, 4),
            'gt_yaw': None if gyaw is None else round(gyaw, 5),
            'loc_err_m': None if err is None else round(err, 5),
            'loc_err_yaw': None if eyaw is None else round(eyaw, 5),
            'align_dx': round(float(self.last_align.get('dx', 0.0)), 4),
            'align_dy': round(float(self.last_align.get('dy', 0.0)), 4),
            'align_dyaw': round(float(self.last_align.get('dyaw', 0.0)), 5),
            'align_q': round(float(self.last_align.get('quality', 0.0)), 4),
            'yaw_sigma': round(float(self.yaw_sigma), 5),
            'cov_xx': None if cov is None else round(cov[0], 5),
            'cov_yy': None if cov is None else round(cov[1], 5),
            'cov_aa': None if cov is None else round(cov[2], 5),
            'cov_xy': None if cov is None or cxy is None else round(cxy, 5),
            'cov_along': (None if getattr(self, 'cov_along', None) is None
                          else round(float(self.cov_along), 5)),
            'cov_across': (None if getattr(self, 'cov_across', None) is None
                           else round(float(self.cov_across), 5)),
            'detect_range': round(float(self.cur_detect_range), 3),
            'n_tracks': self.n_tracks, 'n_static': self.n_static,
            'n_dynamic': self.n_dynamic,
            'obs_clear': None if not math.isfinite(self.obs_clear_now)
            else round(self.obs_clear_now, 4),
            'wall_clear': None if not math.isfinite(self.wall_clear_now)
            else round(self.wall_clear_now, 4),
            'dyn_action': self.dyn.get('action', 'none'),
            'dyn_clear': None if not math.isfinite(self.dyn.get('min_clear', float('inf')))
            else round(float(self.dyn['min_clear']), 4),
            'progress_m': round(float(self.path_progress_m), 3),
            'plan_age': None if self.plan_age_now is None
            else round(float(self.plan_age_now), 4),
            'rtf': round(float(self.rtf), 3),
            'amcl_ms': round(float(self.amcl_ms), 1),
            'scan_valid_frac': round(float(self.scan_valid_frac), 4),
            'scan_below_min': self.scan_below_min,
            'scan_near_m': round(float(self.scan_near_m), 4),
            'body_wall_clr': round(float(self.body_wall_clr), 4),
            'relax_stage': self.relax_stage_now,
            'rejoin': self.rejoin_row(),
            'scan_ms': round(float(self.scan_ms), 2),
            'plan_ms': round(float(self.plan_ms), 2),
            'plan_age': None if self.plan_age_now is None
            else round(float(self.plan_age_now), 4),
            'rtf': round(float(self.rtf), 3),
            'amcl_ms': round(float(self.amcl_ms), 1),
            'loop_dt': round(float(self.loop_dt), 4),
            'idx_jump': self.idx_jump,
        })


def load_bundle(session, args):
    cfg = session.cfg
    map_dir = os.path.join(MAPS_DIR, args.map_name)
    official_start = None
    if not session.sim:
        try:
            official_start = map_session.require_ready(map_dir).get('official_start')
        except (OSError, ValueError, RuntimeError) as exc:
            print('REFUSING TO START: %s' % exc)
            raise SystemExit(2)
    npz = args.path_npz or os.path.join(map_dir, 'global_path.npz')
    map_yaml = args.map_yaml or os.path.join(map_dir, 'map.yaml')
    if not session.sim and (
            os.path.realpath(npz) != os.path.realpath(os.path.join(map_dir, 'global_path.npz'))
            or os.path.realpath(map_yaml) != os.path.realpath(os.path.join(map_dir, 'map.yaml'))):
        print('REFUSING TO START: use this mapping session\'s map and global_path.npz')
        raise SystemExit(2)
    if not os.path.isfile(npz):
        print('no global path at %s - run precompute_real.py first' % npz)
        return None
    if not os.path.isfile(map_yaml):
        print('no map at %s' % map_yaml)
        return None
    data, meta = rl.load_global_path(npz)
    print('global path %s' % npz)
    print('  built %s from map %s' % (meta.get('created'), meta.get('map_name')))
    print('  verdict %s, seed %s, points %s, kappa cap %s'
          % (meta.get('verdict'), meta.get('seed'), meta.get('points'), meta.get('kappa_cap')))
    if meta.get('warnings'):
        print('  WARNINGS from the path build: %s' % meta['warnings'])
    blockers = []
    verdict = str(meta.get('verdict') or '').upper()
    if verdict != 'PASS':
        blockers.append('the global path build verdict is %s, not PASS' % verdict)
    if meta.get('geometry_version') != 'cell-centres-v1':
        blockers.append('path geometry convention missing or obsolete; rebuild the path')
    for axis,default in (('length',.322),('width',.220)):
        actual=float(cfg.get('body',{}).get(('sim_' if session.sim else '')+axis+'_m',default))
        try:
            planned=float(meta.get('body_'+axis+'_m',float('nan')))
        except (TypeError,ValueError):
            planned=float('nan')
        if not math.isfinite(planned) or planned+1e-6<actual:
            blockers.append('path body %s is missing or smaller than current %.3f m; rebuild the path'
                            % (axis,actual))
    for key in ('map_sha256', 'map_yaml_sha256'):
        if not meta.get(key):
            blockers.append('path is missing %s; rebuild the path' % key)
    free, occ, res, origin, image_path = rl.load_map(map_yaml)
    try:
        now_hash = rl.file_sha256(image_path)
        if meta.get('map_sha256') and now_hash != meta['map_sha256']:
            blockers.append('the map image changed since the path was built '
                            '(path %s, disk %s)'
                            % (meta['map_sha256'][:16], now_hash[:16]))
    except OSError:
        pass
    try:
        yaml_hash = rl.file_sha256(map_yaml)
        if meta.get('map_yaml_sha256') and yaml_hash != meta['map_yaml_sha256']:
            blockers.append('the map metadata changed since the path was built '
                            '(path %s, disk %s); resolution or origin may differ'
                            % (meta['map_yaml_sha256'][:16], yaml_hash[:16]))
    except OSError:
        pass
    if blockers:
        print('')
        for b in blockers:
            print('  REFUSING TO START: %s' % b)
        print('  rebuild with precompute_real.py, or pass --force to override')
        if not args.force:
            raise SystemExit(2)
        print('  --force given, continuing anyway')
    start_hint = None if official_start is None else official_start[:2]
    hole_fill = (float(cfg.get('race', {}).get('map', {}).get('hole_fill_max_m2', 1.2))
                 if official_start is None else 0.0)
    drivable = rl.drivable_mask(free, occ, res, origin, start_hint, hole_fill_max_m2=hole_fill)
    field = rl.WallField(drivable, res, origin, max_dist=4.0)
    out = {k: np.asarray(v, dtype=np.float64) for k, v in data.items()}
    out['meta'] = meta
    out['field'] = field
    if official_start is not None:
        body = cfg.get('body', {})
        try:
            fixed, mapped_obstacles = official_map.local_obstacle_map(
                field, occ, float(body.get('length_m', .322)) * float(body.get('width_m', .220)))
        except ValueError as exc:
            print('REFUSING TO START: %s' % exc)
            raise SystemExit(2) from exc
        if mapped_obstacles:
            if getattr(args, 'no_avoid', False) or not cfg.get('race', {}).get('obstacles', {}).get('enable', True):
                print('REFUSING TO START: the official map requires local obstacle avoidance')
                raise SystemExit(2)
            out['fixed_field'] = fixed
            out['mapped_obstacles'] = mapped_obstacles
            out['left_b'], out['right_b'] = rl.track_bounds(
                out['path_xy'], out['path_normals'], fixed.free, res, origin, max_width=2.0, step=0.02)
    T_map_gt = None
    sp = os.path.join(map_dir, 'start_pose.yaml')
    if args.sim and os.path.isfile(sp):
        with open(sp) as fh:
            d = yaml.safe_load(fh) or {}
        st = (d.get('mapping_start') or {})
        mp, od = st.get('map'), st.get('odom')
        if mp and od:
            T_map_gt = rl.se2_compose([float(mp[0]), float(mp[1]), float(mp[2])],
                                      rl.se2_inverse([float(od[0]), float(od[1]), float(od[2])]))
            print('  sim: ground-truth frame -> map transform (%.3f, %.3f, %.3f rad) '
                  'from start_pose.yaml' % tuple(T_map_gt))
        else:
            print('  sim: start_pose.yaml has no mapping_start pair, localization error '
                  'cannot be computed')
    out['T_map_gt'] = T_map_gt
    return out


def main():
    ap = diaglib.base_parser('race on the map with lidar localization, no world file')
    ap.add_argument('--mode', choices=['unified'], default='unified')
    ap.add_argument('--map-name', default='track')
    ap.add_argument('--map-yaml', default=None)
    ap.add_argument('--path-npz', default=None)
    ap.add_argument('--laps', type=int, default=0, help='stop after this many laps (0 = never)')
    ap.add_argument('--duration', type=float, default=None, help='stop after this many seconds')
    ap.add_argument('--stall-timeout', type=float, default=0.0,
                    help='end the run when the robot has not moved for this long')
    ap.add_argument('--force', action='store_true', help='start even when the self check fails')
    ap.add_argument('--manual-mode-confirmed', action='store_true',
                    help='skip only the /limo_status motion_mode check, with a warning; use after '
                         'the wheels-off-the-ground steering check when /limo_status is not '
                         'published. Every other self check and runtime watchdog stays on')
    ap.add_argument('--no-avoid', action='store_true', help='disable obstacle avoidance')
    ap.add_argument('--speed-cap', type=float, default=None,
                    help='lower the mode speed limit to this value in m/s for a staged '
                         'real-car speed-up; a value above the mode limit is refused')
    ap.add_argument('--odom-topic', default=None, help='odometry topic for the measured speed')
    ap.add_argument('--gt-topic', default='/odom',
                    help='sim only: ground-truth pose topic for the localization error log')
    ap.add_argument('--plan-slowdown', type=int, default=1,
                    help='multiply the planner cost by N to imitate a slower CPU')
    ap.add_argument('--exam-log', action='store_true',
                    help='exam log level: write the core columns at %.1f Hz instead of every '
                         'control tick, for a CPU-starved robot'
                         % (1.0 / SLIM_PERIOD_S))
    ap.add_argument('--debug-plans', action='store_true',
                    help='save a bounded set of infeasible planning inputs for offline diagnosis')
    ap.add_argument('--threads', type=int, default=4,
                    help='executor threads (control, sensors and planning run separately)')
    args = ap.parse_args()
    if args.timeout is None:
        args.timeout = 900.0
    session = diaglib.Session(args, 'race_node_real --mode %s' % args.mode, drives=True)
    resolve_mode_speed(session.cfg.get('race', {}).get('modes', {}).get(args.mode, {}),
                       session.cfg.get('limits', {}), args.speed_cap)

    rclpy.init(signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
    _stop_box = {}

    def _on_term(signum, frame):
        # A Python signal can interrupt this very thread while it owns out_lock.
        # Only set flags here; the normal finally path handles ROS and locks.
        _stop_box['signal'] = signum
        nd = _stop_box.get('node')
        if nd is not None:
            nd.finished = True
            nd.halted = True

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    probe = rclpy.create_node('race_node_real_probe')
    if session.sim:
        probe.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
    t_end = time.time() + 4.0
    while time.time() < t_end and not _stop_box.get('signal'):
        rclpy.spin_once(probe, timeout_sec=0.2)
    topics = session.cfg.get('topics', {})
    odom_topic = args.odom_topic
    if odom_topic is None:
        odom_topic, wanted = diaglib.pick_odom_topic(probe, topics)
        if odom_topic in wanted:
            print('measured speed comes from %s' % odom_topic)
        else:
            print('none of %s is published, measured speed comes from %s'
                  % (', '.join(wanted), odom_topic))
    probe.destroy_node()
    if _stop_box.get('signal'):
        rclpy.shutdown()
        return 128 + _stop_box['signal']

    bundle = load_bundle(session, args)
    if bundle is None:
        rclpy.shutdown()
        return 2
    bundle['odom_topic'] = odom_topic

    node = RaceNodeReal(session, args, bundle)
    _stop_box['node'] = node
    if _stop_box.get('signal'):
        node.finished = True
        node.halted = True
    print('executor: %d threads, control timer %.0f Hz on its own callback group, '
          'scan and planner on another; plan slowdown x%d'
          % (max(2, args.threads), node.rate_hz, node.plan_slowdown))
    executor = MultiThreadedExecutor(num_threads=max(2, args.threads))
    executor.add_node(node)
    def spin_executor():
        try:
            executor.spin()
        except Exception as exc:
            node.exit_reason = 'callback error: %s: %s' % (type(exc).__name__,exc)
            node.finished = True
            try:
                node.request_stop(node.exit_reason)
            except Exception:
                pass
            traceback.print_exc()
    spinner = threading.Thread(target=spin_executor, daemon=True)
    spinner.start()
    try:
        while spinner.is_alive() and not node.finished:
            time.sleep(0.05)
            if session.expired():
                node.exit_reason = 'overall timeout %.0f s' % session.timeout
                node.log(node.exit_reason)
                break
    except KeyboardInterrupt:
        node.exit_reason = 'Ctrl+C'
    except Exception as exc:
        node.exit_reason = '%s: %s' % (type(exc).__name__, exc)
        print('ERROR: %s' % node.exit_reason)
    finally:
        if _stop_box.get('signal'):
            node.exit_reason = 'signal %d' % _stop_box['signal']
        try:
            node.finished = True
            node.kb.stop()
            node.kb.join(timeout=1.)
            with node.out_lock:
                node.halted = True
            try:
                node.timer.cancel()
                node.scan_timer.cancel()
            except Exception:
                pass
            for _ in range(10):
                node.halt()
                time.sleep(0.01)
        except Exception:
            pass
        try:
            executor.shutdown(timeout_sec=2.0)
        except Exception:
            pass
        try:
            node.halt(3)
            print('last published command: %s' % (node.last_cmd,))
        except Exception:
            pass
        report = summarize(session, args, node)
        try:
            node.destroy_node()
        finally:
            if rclpy.ok():
                rclpy.shutdown()
    print('')
    print('run ended: %s' % (report.get('exit_reason') or 'unknown'))
    print('laps %d, wrote %s' % (report['lap_count'], session.logdir))
    if _stop_box.get('signal'):
        return 128 + _stop_box['signal']
    if (report.get('exit_reason') or '').startswith(('callback error:', 'planner error:')):
        return 2
    if args.laps:
        return 0 if report['lap_count'] >= args.laps else 1
    return 0 if report.get('selfcheck_ok') else 1


def summarize(session, args, node):
    loc_err = [e for e, _ in node.loc_err]
    loc_yaw = [y for _, y in node.loc_err]
    sc = getattr(node, 'selfcheck_result', {'fails': ['never reached the self check'], 'notes': []})
    report = {
        'model': session.model, 'hostname': session.host, 'config': session.cfg_path,
        'date': time.strftime('%Y-%m-%dT%H:%M:%S'), 'sim': session.sim, 'mode': args.mode,
        'map_name': args.map_name, 'path_meta': node.meta,
        'exit_reason': node.exit_reason, 'run_time_s': node.run_time(),
        'last_command': node.last_cmd,
        'started_wall_time': node.start_time, 'ended_wall_time': time.time(),
        'lap_count': node.lap_count, 'laps': node.laps,
        'laps_requested': args.laps,
        'laps_rejected': node.laps_rejected, 'lap_min_s': node.lap_min_s,
        'speed_cap': node.speed_cap,
        'selfcheck': sc, 'selfcheck_ok': not sc['fails'], 'forced': bool(args.force),
        'manual_mode_confirmed': bool(getattr(args, 'manual_mode_confirmed', False)),
        'speed_max': node.speed_max, 'a_lat_max': node.a_lat_mode,
        'avoid_enable': node.avoid_enable,
        'obs_untrusted_at_end': node.obs_untrusted,
        'obs_max_cells': node.obs_max_cells,
        'body_footprint': {'length': node.body_len, 'width': node.body_wid,
                           'source': 'simulator model' if session.sim else 'real vehicle'},
        'max_stop_s': node.max_stop_s,
        'detect_first_m': node.detect_first,
        'detect_confirm_m': node.detect_confirm,
        'detect_pairs': node.detect_pairs,
        'scan_map_match_m': node.match_cost,
        'scan_map_match_max_m': node.match_max,
        'kappa_gate_rejects': getattr(node.planner, 'kappa_reject', 0),
        'kappa_gate_enabled': bool(getattr(node.planner, 'kappa_gate', False)),
        'lookahead_gain': node.ld_gain,
        'lookahead_floor_enabled': bool(node.ld_floor_enable),
        'lookahead_floor_m': node.ld_floor,
        'rejoin_events': node.rejoin_events,
        'rejoin_rejected_targets': node.rejoin_rejects_total,
        'rejoin_count': sum(1 for e in node.rejoin_events
                            if e['event'] == 'forward_start'),
        'rejoin_cleared': sum(1 for e in node.rejoin_events if e['event'] == 'cleared'),
        'rejoin_handovers': node.rejoin_handovers,
        'depart_events': node.depart_events,
        'depart_over_0_6_m': sum(1 for e in node.depart_events
                                 if abs(e['lat_err']) > 0.6),
        'max_lat_err_seen': node.max_lat_err_seen,
        'ghost_avoid_events': node.ghost_avoid_events,
        'plan_vs_rollout_gap': {
            'n': len(node.plan_clear_gap),
            'mean': diaglib.mean(node.plan_clear_gap) if node.plan_clear_gap else None,
            'max': max(node.plan_clear_gap) if node.plan_clear_gap else None,
        },
        'rollout_enabled': node.rollout_enable,
        'relax_stats': dict(node.planner.relax_stats),
        'planner': getattr(node, 'planner_kind', 'offset'),
        'rejoin_rejects_total': getattr(node, 'rejoin_rejects_total', 0),
        'align_backend': getattr(node.aligner, 'cpp_backend', 'python'),
        'reseed_events': getattr(node, 'reseed_events', 0),
        'repose_ok': getattr(node, 'repose_ok', 0),
        'repose_refused': getattr(node, 'repose_refused', 0),
        'lead_pass_events': getattr(node.planner, 'lead_pass_events', 0),
        'vehicle_hold_events': getattr(node, 'vehicle_hold_events', 0),
        'wall_creep_events': getattr(node, 'wall_creep_events', 0),
        'rejoin_giveups': getattr(node, 'rejoin_giveups', 0),
        'viz_skipped': getattr(node, 'viz_skipped', 0),
        'rejoin_cursor_resumes': getattr(node, 'rejoin_cursor_resumes', 0),
        'degraded_match': getattr(node, 'degraded_match', None),
        'start_match_refusal_m': getattr(node, 'match_hard', None),
        'track_reset': {
            'requests': getattr(node, 'treset_requests', 0),
            'applied': getattr(node, 'treset_applied', 0),
            'tracks_dropped': getattr(node, 'treset_dropped', 0),
        },
        'blocked_creep': {
            'events': getattr(node, 'bcreep_events', 0),
            'seconds': round(float(getattr(node, 'bcreep_seconds', 0.0)), 2),
            'gave_up': bool(getattr(node, 'bcreep_gave_up', False)),
            'refused': dict(getattr(node, 'bcreep_refused', {})),
            'min_obs_clear': (None if not math.isfinite(getattr(node, 'bcreep_min_obs_clear',
                                                                float('inf')))
                              else round(float(node.bcreep_min_obs_clear), 4)),
            'min_scan_clear': (None if not math.isfinite(getattr(node, 'bcreep_min_scan_clear',
                                                                 float('inf')))
                               else round(float(node.bcreep_min_scan_clear), 4)),
        },
        'rejoin': {
            'state': getattr(node, 'rejoin_state', 'off'),
            'armed': bool(getattr(node, 'rejoin_armed', False)),
            'events': len(getattr(node, 'rejoin_events', [])),
            'giveups': getattr(node, 'rejoin_giveups', 0),
            'rejects': getattr(node, 'rejoin_rejects_total', 0),
            'blocked_s_max': round(float(getattr(node, 'rejoin_blocked_s_max', 0.0)), 2),
            'why': dict(getattr(node, 'rejoin_why', {})),
            'max_lat_err_seen': round(float(getattr(node, 'max_lat_err_seen', 0.0)), 3),
        },
        'plan_ms_last_internal': getattr(node.planner, 'last_plan_ms', None),
        'relax_min_obs_clear': node.relax_min_obs_clear,
        'plan_slowdown': node.plan_slowdown,
        'threads': max(2, args.threads),
        'ctl_dt_max': node.ctl_dt_max,
        'ctl_late_count': node.ctl_late_count,
        'tick_dt_max': node.tick_dt_max,
        'tick_late': node.tick_late,
        'tick_dt_p99': (sorted(node.tick_hist)[int(0.99 * (len(node.tick_hist) - 1))]
                        if node.tick_hist else None),
        'tick_count': len(node.tick_hist),
        'plan_age_max': node.plan_age_max,
        'tf_age_max': node.tf_age_max,
        'scan_cb_overruns': node.scan_cb_overruns,
        'rtf_min': None if node.rtf_min > 9.0 else node.rtf_min,
        'amcl_interval_ms_max': node.amcl_ms_max,
        'scan_ms_max': node.scan_ms_max,
        'plan_ms_max': node.plan_ms_max,
        'align': {
            'frames': len(node.align_log),
            'applied_frac': (sum(1 for a in node.align_log if a['applied'])
                             / max(len(node.align_log), 1)),
            'quality_mean': diaglib.mean([a['q'] for a in node.align_log]),
            'abs_dx_mean': diaglib.mean([abs(a['dx']) for a in node.align_log]),
            'abs_dy_mean': diaglib.mean([abs(a['dy']) for a in node.align_log]),
            'abs_dyaw_mean': diaglib.mean([abs(a['dyaw']) for a in node.align_log]),
            'abs_dx_max': max([abs(a['dx']) for a in node.align_log], default=0.0),
            'abs_dyaw_max': max([abs(a['dyaw']) for a in node.align_log], default=0.0),
            'yaw_sigma_mean': diaglib.mean([a['yaw_sigma'] for a in node.align_log]),
        },
        'amcl_cov_max': [max([r['cov_xx'] for r in node.rows if r.get('cov_xx') is not None],
                             default=None),
                         max([r['cov_yy'] for r in node.rows if r.get('cov_yy') is not None],
                             default=None),
                         max([r['cov_aa'] for r in node.rows if r.get('cov_aa') is not None],
                             default=None)],
        'pre_fix_events': node.pre_fix_events,
        'pre_fix_refused': node.pre_fix_refused,
        'recover_events': node.recover_events,
        'recover_refused': node.recover_failed,
        'recover_seconds': round(float(node.recover_seconds), 3),
        'recover_last': node.recover_last,
        'tracks_seen': ob.Track._next_id - 1,
        'lat_err_max_m': max(node.lat_abs) if node.lat_abs else None,
        'lat_err_mean_m': diaglib.mean(node.lat_abs) if node.lat_abs else None,
        'loc_err_samples': len(loc_err),
        'loc_err_mean_m': diaglib.mean(loc_err) if loc_err else None,
        'loc_err_max_m': max(loc_err) if loc_err else None,
        'loc_err_yaw_mean_rad': diaglib.mean(loc_yaw) if loc_yaw else None,
        'loc_err_yaw_max_rad': max(loc_yaw) if loc_yaw else None,
        'tf_watch': {'%s -> %s' % k: v for k, v in node.tf_watch.items()},
        'scan_hz': node.scan_hz(), 'scan_count': node.scan_count,
        'odom_count': node.odom_count, 'odom_topic': node.odom_topic,
        'limo_status_count': node.status_count,
        'gt_count': node.gt_count, 'gt_topic': args.gt_topic if session.sim else None,
        'scan_tf_missing': node.scan_tf_missing,
        'lidar_mount': {'x': node.lidar_x, 'y': node.lidar_y,
                        'yaw': node.lidar_yaw, 'from_tf': node.lidar_from_tf},
        'events': node.events,
        'samples': len(node.rows),
    }
    with open(session.path('race_raw.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=SLIM_COLS if node.exam_log else CSV_COLS,
                           extrasaction='ignore')
        w.writeheader()
        for r in node.rows:
            w.writerow(r)
    with open(session.path('race_node_real.json'), 'w') as fh:
        json.dump(report, fh, indent=2, default=str)
    write_md(session, report)
    return report


def write_md(session, r):
    f = diaglib.fmt
    L = ['# race_node_real - %s @ %s, mode %s' % (r['model'], r['hostname'], r['mode']), '',
         '- date: %s' % r['date'],
         '- config: `%s`' % r['config'],
         '- sim: %s, map `%s`' % (r['sim'], r['map_name']),
         '- mode limits: v <= %s m/s, a_lat <= %s m/s2%s'
         % (f(r['speed_max'], 2), f(r['a_lat_max'], 2),
            '' if r.get('speed_cap') is None else ' (--speed-cap %s)' % f(r['speed_cap'], 2)),
         '- obstacle avoidance: %s' % ('on' if r['avoid_enable'] else 'off'),
         '- run time %s s, laps **%d** of %s requested'
         % (f(r['run_time_s'], 2), r['lap_count'], r['laps_requested'] or 'unlimited'),
         '- ended because: **%s**' % r['exit_reason'],
         '']
    L.append('## self check')
    L.append('')
    sc = r['selfcheck']
    for n in sc.get('notes', []):
        L.append('- ok: %s' % n)
    for fl in sc.get('fails', []):
        L.append('- **FAIL**: %s' % fl)
    if r['forced']:
        L.append('- started with `--force`')
    if r.get('manual_mode_confirmed'):
        L.append('- started with `--manual-mode-confirmed` (motion_mode check skipped)')
    L.append('')
    L.append('## laps')
    L.append('')
    if r['laps']:
        L.append('| lap | time s | max abs lateral error m | mean abs lateral error m |')
        L.append('|---|---|---|---|')
        for lp in r['laps']:
            L.append('| %d | %s | %s | %s |'
                     % (lp['lap'], f(lp['time_s'], 2), f(lp['max_abs_lat_err_m'], 4),
                        f(lp['mean_abs_lat_err_m'], 4)))
    else:
        L.append('- no lap completed')
    if r.get('laps_rejected'):
        L.append('- **%d lap crossing(s) rejected** as implausible (floor %s s): %s'
                 % (len(r['laps_rejected']), f(r.get('lap_min_s'), 1),
                    ', '.join('%.2f s' % e['time_s'] for e in r['laps_rejected'])))
    L.append('')
    L.append('- whole run: max |lateral error| %s m, mean %s m'
             % (f(r['lat_err_max_m'], 4), f(r['lat_err_mean_m'], 4)))
    L.append('')
    L.append('## localization error against ground truth')
    L.append('')
    if r['loc_err_samples']:
        L.append('- %d samples from `%s`' % (r['loc_err_samples'], r['gt_topic']))
        L.append('- position error mean **%s m**, max **%s m**'
                 % (f(r['loc_err_mean_m'], 4), f(r['loc_err_max_m'], 4)))
        L.append('- heading error mean %s rad (%s deg), max %s rad (%s deg)'
                 % (f(r['loc_err_yaw_mean_rad'], 4),
                    f(math.degrees(r['loc_err_yaw_mean_rad'] or 0.0), 2),
                    f(r['loc_err_yaw_max_rad'], 4),
                    f(math.degrees(r['loc_err_yaw_max_rad'] or 0.0), 2)))
    else:
        L.append('- not measured (real robot, or no ground-truth topic)')
    L.append('')
    L.append('## inputs')
    L.append('')
    bf = r.get('body_footprint') or {}
    L.append('- body footprint %s x %s m (%s)'
             % (f(bf.get('length'), 3), f(bf.get('width'), 3), bf.get('source')))
    al = r.get('align') or {}
    L.append('- scan-map alignment: %s frames, applied %s of them, mean quality %s'
             % (al.get('frames'), f(100.0 * (al.get('applied_frac') or 0.0), 0) + '%',
                f(al.get('quality_mean'))))
    L.append('  - correction magnitude: mean |dx| %s m, |dy| %s m, |dyaw| %s rad; '
             'max |dx| %s m, |dyaw| %s rad'
             % (f(al.get('abs_dx_mean'), 4), f(al.get('abs_dy_mean'), 4),
                f(al.get('abs_dyaw_mean'), 5), f(al.get('abs_dx_max'), 4),
                f(al.get('abs_dyaw_max'), 5)))
    L.append('  - mean yaw uncertainty used for the wall threshold: %s rad (%s deg)'
             % (f(al.get('yaw_sigma_mean'), 5),
                f(math.degrees(al.get('yaw_sigma_mean') or 0.0), 2)))
    L.append('- tracks created: %s; ghost-driven avoidance events: %s'
             % (r.get('tracks_seen'), r.get('ghost_avoid_events')))
    L.append('- longest standstill %s s' % f(r.get('max_stop_s'), 2))
    L.append('- rejoin recoveries: %s triggered, %s cleared; '
             'departures past 0.6 m: %s'
             % (r.get('rejoin_count'), r.get('rejoin_cleared'),
                r.get('depart_over_0_6_m')))
    rs = r.get('relax_stats') or {}
    if rs:
        L.append('- margin relaxation used: %s'
                 % ', '.join('%s x%d' % (k, v) for k, v in sorted(rs.items())))
        mc = r.get('relax_min_obs_clear') or {}
        if mc:
            L.append('  - closest obstacle clearance while relaxed: %s'
                     % ', '.join('%s %s m' % (k, f(v, 4)) for k, v in sorted(mc.items())))
    else:
        L.append('- margin relaxation never needed (every segment solved at stage 0)')
    L.append('- scan callback max %s ms, plan() max %s ms, plan slowdown x%s'
             % (f(r.get('scan_ms_max'), 1), f(r.get('plan_ms_max'), 1),
                r.get('plan_slowdown')))
    L.append('- control timer: max period %s s, p99 %s s, %s of %s ticks late; '
             'plan age max %s s; tf age max %s s'
             % (f(r.get('tick_dt_max'), 3), f(r.get('tick_dt_p99'), 3),
                r.get('tick_late'), r.get('tick_count'),
                f(r.get('plan_age_max'), 3), f(r.get('tf_age_max'), 3)))
    L.append('- simulator: worst real-time factor %s, slowest /amcl_pose interval %s ms, '
             'scan callback overruns %s'
             % (f(r.get('rtf_min'), 3), f(r.get('amcl_interval_ms_max'), 0),
                r.get('scan_cb_overruns')))
    L.append('- /scan %s Hz, %s messages' % (f(r['scan_hz'], 1), r['scan_count']))
    L.append('- `%s` %s messages' % (r['odom_topic'], r['odom_count']))
    L.append('- /limo_status %s messages' % r['limo_status_count'])
    for name, rec in sorted((r.get('tf_watch') or {}).items()):
        L.append('- `%s`: %s messages, %s stamp regressions'
                 % (name, rec.get('count'), rec.get('bad')))
    lm = r['lidar_mount']
    L.append('- lidar mount x %s m, y %s m, %s'
             % (f(lm['x'], 4), f(lm['y'], 4),
                'from /tf_static' if lm['from_tf'] else 'from the config fallback'))
    L.append('')
    pm = r['path_meta'] or {}
    L.append('## global path')
    L.append('')
    for k in ('created', 'map_name', 'seed', 'points', 'kappa_cap', 'verdict', 'warnings',
              'map_sha256', 'build_seconds', 'fast'):
        if pm.get(k):
            L.append('- %s: `%s`' % (k, pm[k]))
    L.append('')
    if r['events']:
        L.append('## events')
        L.append('')
        for e in r['events'][:120]:
            L.append('- %7.2f s  %s' % (e['t'], e['msg']))
        if len(r['events']) > 120:
            L.append('- ... %d more' % (len(r['events']) - 120))
        L.append('')
    L.append('Raw samples: `race_raw.csv` (%d rows).' % r['samples'])
    L.append('')
    with open(session.path('race_node_real.md'), 'w') as fh:
        fh.write('\n'.join(L))


if __name__ == '__main__':
    sys.exit(main())
