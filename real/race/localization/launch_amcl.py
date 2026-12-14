#!/usr/bin/env python3
import json
import math
import os
import signal
import subprocess
import sys
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
RACE = os.path.dirname(HERE)
sys.path.insert(0, RACE)
sys.path.insert(0, os.path.join(os.path.dirname(RACE), 'diag'))
import diaglib
import racelib as rl
import relocalize as rz

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSHistoryPolicy, QoSReliabilityPolicy
from geometry_msgs.msg import PoseWithCovarianceStamped
from sensor_msgs.msg import LaserScan
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformListener, LookupException, ConnectivityException, ExtrapolationException

MAPS_DIR = os.path.join(RACE, 'maps')
LATCHED = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE,
                     durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                     history=QoSHistoryPolicy.KEEP_LAST, depth=1)
SENSOR = QoSProfile(reliability=QoSReliabilityPolicy.BEST_EFFORT,
                    durability=QoSDurabilityPolicy.VOLATILE,
                    history=QoSHistoryPolicy.KEEP_LAST, depth=20)


def spawn(args, log_path):
    fh = open(log_path, 'ab')
    return subprocess.Popen(args, stdout=fh, stderr=subprocess.STDOUT,
                            preexec_fn=os.setsid), fh


def stop(pf):
    proc, fh = pf
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
            proc.wait(timeout=8)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                proc.wait(timeout=5)
            except Exception:
                pass
    try:
        fh.close()
    except Exception:
        pass


def stop_localization(procs):
    previous = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for pf in reversed(procs):
            stop(pf)
        if rclpy.ok():
            rclpy.shutdown()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


class LocCheck(Node):
    def __init__(self, use_sim_time):
        super().__init__('amcl_bringup_check')
        if use_sim_time:
            self.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.buf = Buffer()
        self.listener = TransformListener(self.buf, self)
        self.init_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', LATCHED)
        self.pose = None
        self.pose_count = 0
        self.scan = None
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.on_pose, LATCHED)
        self.odom_tf_last = None
        self.odom_tf_anomalies = 0
        self.odom_tf_count = 0
        self.map_tf_last = None
        self.map_tf_anomalies = 0
        self.map_tf_count = 0
        self.create_subscription(TFMessage, '/tf', self.on_tf, SENSOR)

    def on_pose(self, msg):
        self.pose = msg
        self.pose_count += 1

    def on_tf(self, msg):
        for tr in msg.transforms:
            parent = tr.header.frame_id.lstrip('/')
            child = tr.child_frame_id.lstrip('/')
            stamp = tr.header.stamp.sec + tr.header.stamp.nanosec * 1e-9
            if parent == 'odom' and child == 'base_link':
                self.odom_tf_count += 1
                if self.odom_tf_last is not None and stamp <= self.odom_tf_last - 1e-9:
                    self.odom_tf_anomalies += 1
                self.odom_tf_last = stamp
            elif parent == 'map' and child == 'odom':
                self.map_tf_count += 1
                if self.map_tf_last is not None and stamp <= self.map_tf_last - 1e-9:
                    self.map_tf_anomalies += 1
                self.map_tf_last = stamp

    def send_initial(self, pose, cov):
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.pose.position.x = float(pose[0])
        msg.pose.pose.position.y = float(pose[1])
        qx, qy, qz, qw = rl.yaw_to_quat(float(pose[2]))
        msg.pose.pose.orientation.z = qz
        msg.pose.pose.orientation.w = qw
        c = [0.0] * 36
        c[0] = float(cov[0])
        c[7] = float(cov[1])
        c[35] = float(cov[2])
        msg.pose.covariance = c
        self.init_pub.publish(msg)

    def map_tf_age(self):
        try:
            tr = self.buf.lookup_transform('map', 'base_link', rclpy.time.Time())
        except (LookupException, ConnectivityException, ExtrapolationException):
            return None, None
        t = tr.transform.translation
        pose = [float(t.x), float(t.y), float(rl.yaw_from_quat(tr.transform.rotation))]
        stamp = tr.header.stamp.sec + tr.header.stamp.nanosec * 1e-9
        now = self.get_clock().now().nanoseconds * 1e-9
        return pose, max(0.0, now - stamp)


def search_start_pose(session, node, map_dir, map_yaml, scan_topic, cfg, wait_s):
    out = {'ran': True, 'ok': False, 'why': '', 'pose': None}
    npz = os.path.join(map_dir, 'global_path.npz')
    if not os.path.isfile(npz):
        out['why'] = 'no global_path.npz in %s' % map_dir
        return out
    sub = node.create_subscription(LaserScan, scan_topic,
                                   lambda m: setattr(node, 'scan', m), SENSOR)
    t0 = time.time()
    while time.time() - t0 < wait_s and node.scan is None:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_subscription(sub)
    if node.scan is None:
        out['why'] = 'no %s in %.0f s' % (scan_topic, wait_s)
        return out
    msg = node.scan
    data = np.load(npz)
    free, occ, res, origin, _ = rl.load_map(map_yaml)
    hole = float(session.cfg.get('race', {}).get('map', {}).get('hole_fill_max_m2', 1.2))
    field = rl.WallField(rl.drivable_mask(free, occ, res, origin, None,
                                          hole_fill_max_m2=hole), res, origin, max_dist=4.0)
    lidar_x = float(session.cfg.get('body', {}).get('lidar_x_m', 0.124))
    r = np.asarray(msg.ranges, dtype=np.float64)
    ang = msg.angle_min + np.arange(len(r)) * msg.angle_increment
    use = dict(cfg)
    use['range_max_m'] = min(float(use['range_max_m']), float(msg.range_max))
    res_out = rz.search(field, data['path_xy'], data['path_heading'], r, ang,
                        (lidar_x, 0.0, 0.0), use)
    out.update({k: res_out[k] for k in ('ok', 'why', 'pose', 'cost', 'margin', 'idx',
                                        'runner_idx', 'beams', 'candidates')})
    return out


def read_start_pose(map_dir, override):
    if override:
        v = [float(x) for x in override.split(',')]
        return v[:3], 'command line'
    sp = os.path.join(map_dir, 'start_pose.yaml')
    if os.path.isfile(sp):
        with open(sp) as fh:
            d = yaml.safe_load(fh) or {}
        p = d.get('race_initial')
        if p and len(p) >= 3:
            return [float(p[0]), float(p[1]), float(p[2])], sp
    return [0.0, 0.0, 0.0], 'default (map origin)'


def main():
    ap = diaglib.base_parser('bring up map_server + nav2_amcl + lifecycle_manager for racing')
    ap.add_argument('--map-name', default='track', help='map directory under real/race/maps')
    ap.add_argument('--map-yaml', default=None, help='map yaml instead of the --map-name default')
    ap.add_argument('--initial-pose', default=None, help='x,y,yaw in the map frame')
    ap.add_argument('--search-first', action='store_true',
                    help='try the laser search even with --initial-pose; that pose is the fallback')
    ap.add_argument('--search-wait', type=float, default=5.0,
                    help='seconds to wait for a scan before matching it against the map')
    ap.add_argument('--hold', action='store_true',
                    help='keep the nodes running until Ctrl+C instead of only checking')
    ap.add_argument('--odom-frame', default='odom',
                    help='odometry frame AMCL corrects against')
    ap.add_argument('--settle', type=float, default=20.0,
                    help='seconds to wait for map -> base_link to appear (default 20)')
    args = ap.parse_args()

    if args.timeout is None:
        args.timeout = 600.0
    session = diaglib.Session(args, 'launch_amcl')
    diaglib.interrupt_on_signals()
    cfg = session.cfg
    lcfg = cfg.get('race', {}).get('localization', {})
    acfg = lcfg.get('amcl', {})
    scan_topic = cfg.get('topics', {}).get('scan', '/scan')
    map_dir = os.path.join(MAPS_DIR, args.map_name)
    map_yaml = args.map_yaml or os.path.join(map_dir, 'map.yaml')
    if not os.path.isfile(map_yaml):
        print('no map at %s - run mapping_real.py first' % map_yaml)
        return 2
    pose, pose_src = read_start_pose(map_dir, args.initial_pose)
    print('map %s' % map_yaml)

    rclpy.init(signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
    node = LocCheck(session.sim)
    scfg = rz.config((lcfg or {}).get('search', {}))
    search = {'ran': False}
    if bool(scfg.get('enable', True)) and (not args.initial_pose or args.search_first):
        search = search_start_pose(session, node, map_dir, map_yaml, scan_topic,
                                   scfg, float(args.search_wait))
        if search.get('ok'):
            pose = search['pose']
            pose_src = 'laser matched the map at path index %d' % search['idx']
            print('laser match: the car is at (%.3f, %.3f, %.3f rad), path index %d, '
                  'cost %.3f m, margin %.3f m over %d beams'
                  % (pose[0], pose[1], pose[2], search['idx'], search['cost'],
                     search['margin'], search['beams']))
        else:
            print('laser match did not place the car: %s' % search.get('why', ''))
            print('  seeding the saved start pose instead - if the car is not on that mark,')
            print('  the race node will refuse to start and say so.')
    print('initial pose (%.3f, %.3f, %.3f rad) from %s' % (pose[0], pose[1], pose[2], pose_src))

    sim = ['-p', 'use_sim_time:=true'] if session.sim else []
    log = session.path('amcl.log')

    def p(k, v):
        if isinstance(v, bool):
            v = 'true' if v else 'false'
        return ['-p', '%s:=%s' % (k, v)]

    amcl_params = []
    for k, v in acfg.items():
        if k.startswith('initial_cov'):
            continue
        amcl_params += p(k, v)
    amcl_params += p('odom_frame_id', args.odom_frame) + p('base_frame_id', 'base_link')
    amcl_params += p('global_frame_id', 'map') + p('scan_topic', scan_topic)
    amcl_params += p('tf_broadcast', True) + p('set_initial_pose', True)
    amcl_params += p('initial_pose.x', pose[0]) + p('initial_pose.y', pose[1])
    amcl_params += p('initial_pose.z', 0.0) + p('initial_pose.yaw', pose[2])

    procs = []
    try:
        procs.append(spawn(['ros2', 'run', 'nav2_map_server', 'map_server',
                            '--ros-args', '-r', '__node:=map_server',
                            '-p', 'yaml_filename:=%s' % map_yaml,
                            '-p', 'topic_name:=map', '-p', 'frame_id:=map'] + sim, log))
        procs.append(spawn(['ros2', 'run', 'nav2_amcl', 'amcl',
                            '--ros-args', '-r', '__node:=amcl'] + amcl_params + sim, log))
        time.sleep(2.0)
        procs.append(spawn(['ros2', 'run', 'nav2_lifecycle_manager', 'lifecycle_manager',
                            '--ros-args', '-r', '__node:=lifecycle_manager_localization',
                            '-p', 'autostart:=true',
                            '-p', "node_names:=['map_server','amcl']",
                            '-p', 'bond_timeout:=0.0'] + sim, log))

        cov = [float(acfg.get('initial_cov_xx', 0.05)), float(acfg.get('initial_cov_yy', 0.05)),
               float(acfg.get('initial_cov_aa', 0.03))]
        got = None
        age = None
        t0 = time.time()
        next_init = 0.0
        while time.time() - t0 < args.settle:
            rclpy.spin_once(node, timeout_sec=0.1)
            if time.time() > next_init:
                next_init = time.time() + 2.0
                node.send_initial(pose, cov)
            got, age = node.map_tf_age()
            if got is not None:
                break
            if session.expired():
                break
        report = {
            'model': session.model, 'hostname': session.host, 'config': session.cfg_path,
            'date': time.strftime('%Y-%m-%dT%H:%M:%S'), 'sim': session.sim,
            'loc': 'amcl', 'map_yaml': map_yaml, 'map_name': args.map_name,
            'initial_pose': pose, 'initial_pose_source': pose_src,
            'search': search,
            'scan_topic': scan_topic, 'params': {k: acfg[k] for k in sorted(acfg)},
            'settle_s': time.time() - t0,
        }
        if got is None:
            print('FAILED: map -> base_link never appeared within %.0f s' % args.settle)
            print('  check %s' % log)
            report['ok'] = False
            report['why'] = 'no map -> base_link transform'
        else:
            print('map -> base_link available: (%.3f, %.3f, %.3f rad), transform age %.3f s'
                  % (got[0], got[1], got[2], age))
            err = math.hypot(got[0] - pose[0], got[1] - pose[1])
            print('  %.3f m from the requested initial pose, /amcl_pose messages %d'
                  % (err, node.pose_count))
            report['ok'] = True
            report['pose'] = got
            report['tf_age_s'] = age
            report['initial_pose_error_m'] = err
            report['amcl_pose_count'] = node.pose_count

        t1 = time.time()
        while time.time() - t1 < 3.0:
            rclpy.spin_once(node, timeout_sec=0.1)
        report['odom_tf_count'] = node.odom_tf_count
        report['odom_tf_stamp_regressions'] = node.odom_tf_anomalies
        report['map_tf_count'] = node.map_tf_count
        report['map_tf_stamp_regressions'] = node.map_tf_anomalies
        if node.map_tf_anomalies:
            print('WARNING: map -> odom showed %d stamp regressions in 3 s - another AMCL or '
                  'Cartographer instance is already publishing it. Stop it before racing.'
                  % node.map_tf_anomalies)
            report['ok'] = False
            report['why'] = 'more than one map -> odom publisher'
        if node.odom_tf_anomalies:
            print('WARNING: odom -> base_link showed %d stamp regressions in 3 s, which is what '
                  'two nodes publishing the same transform looks like' % node.odom_tf_anomalies)
        elif node.odom_tf_count == 0:
            print('WARNING: nothing published odom -> base_link in 3 s')
        else:
            print('odom -> base_link: %d messages, no stamp regression, single publisher'
                  % node.odom_tf_count)
        if node.pose is not None:
            c = node.pose.pose.covariance
            report['cov_xx'] = float(c[0])
            report['cov_yy'] = float(c[7])
            report['cov_aa'] = float(c[35])
            print('/amcl_pose covariance xx=%.4f yy=%.4f aa=%.4f'
                  % (c[0], c[7], c[35]))

        with open(session.path('launch_amcl.json'), 'w') as fh:
            json.dump(report, fh, indent=2, default=str)
        write_md(session, report)
        node.destroy_node()
        rclpy.shutdown()

        if not args.hold:
            print('')
            print('checked and shutting the localization nodes down again.')
            print('run with --hold to keep them up, then in another shell:')
            print('  python3 real/race/race_node_real.py --mode q1 --map-name %s' % args.map_name)
            return 0 if report.get('ok') else 1

        print('')
        print('localization is up - leave this running. Ctrl+C or SIGTERM to stop.')
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print('')
        return 0 if report.get('ok') else 1
    except KeyboardInterrupt as exc:
        print('interrupted (%s), stopping the localization nodes' % (exc or 'Ctrl+C'))
        return 130
    finally:
        stop_localization(procs)


def write_md(session, r):
    f = diaglib.fmt
    L = ['# launch_amcl - %s @ %s' % (r['model'], r['hostname']), '',
         '- date: %s' % r['date'],
         '- config: `%s`' % r['config'],
         '- sim: %s, map `%s`, scan `%s`' % (r['sim'], r['map_yaml'], r['scan_topic']),
         '- initial pose (%s, %s, %s rad) from %s'
         % (f(r['initial_pose'][0]), f(r['initial_pose'][1]), f(r['initial_pose'][2]),
            r['initial_pose_source']),
         '- bring-up: **%s**' % ('ok' if r.get('ok') else 'FAILED - ' + str(r.get('why'))),
         '']
    if r.get('ok'):
        L.append('- map -> base_link at (%s, %s, %s rad), transform age %s s'
                 % (f(r['pose'][0]), f(r['pose'][1]), f(r['pose'][2]), f(r.get('tf_age_s'))))
        L.append('- %s m from the requested initial pose, %s /amcl_pose messages'
                 % (f(r.get('initial_pose_error_m')), r.get('amcl_pose_count')))
        if 'cov_xx' in r:
            L.append('- /amcl_pose covariance xx %s, yy %s, aa %s'
                     % (f(r['cov_xx'], 4), f(r['cov_yy'], 4), f(r['cov_aa'], 4)))
    L.append('- odom -> base_link: %s messages in 3 s, %s stamp regressions'
             % (r.get('odom_tf_count'), r.get('odom_tf_stamp_regressions')))
    L.append('- map -> odom: %s messages in 3 s, %s stamp regressions'
             % (r.get('map_tf_count'), r.get('map_tf_stamp_regressions')))
    L.append('')
    L.append('## amcl parameters')
    L.append('')
    for k in sorted(r['params']):
        L.append('- `%s` = %s' % (k, r['params'][k]))
    L.append('')
    with open(session.path('launch_amcl.md'), 'w') as fh:
        fh.write('\n'.join(L))


if __name__ == '__main__':
    sys.exit(main())
