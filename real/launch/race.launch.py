import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import console as rc
import limo_ops as lo

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, LogInfo,
                            OpaqueFunction, RegisterEventHandler, SetLaunchConfiguration)
from launch.event_handlers import OnProcessExit, OnProcessIO
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration


def setup(context, *a, **k):
    repo = lo.find_repo()
    cfg = lo.config_path(repo)
    map_name = LaunchConfiguration('map_name').perform(context)
    speed_cap = LaunchConfiguration('speed_cap').perform(context).strip()
    timeout = LaunchConfiguration('timeout').perform(context).strip()
    sim = lo.truthy(LaunchConfiguration('sim').perform(context))
    exam_log = lo.truthy(LaunchConfiguration('exam_log').perform(context))

    mdir = lo.map_dir(repo, map_name)
    official_start = None
    if not sim:
        try:
            official_start = lo.map_session(repo).require_ready(mdir).get('official_start')
        except (OSError, ValueError, RuntimeError) as exc:
            raise RuntimeError('출발 거부: %s\n다음 행동: RUNBOOK.md의 맵 준비 절차를 확인한다.' % exc)
    for need, what in (('map.yaml', '맵이'), ('global_path.npz', '전역 경로가')):
        if not os.path.isfile(os.path.join(mdir, need)):
            raise RuntimeError(
                '%s 없다: %s\n  다음 행동: 로봇 화면에서 매핑을 먼저 한다 — '
                'ros2 launch real/launch/mapping.launch.py' % (what, os.path.join(mdir, need)))

    run_cfg = cfg
    logdir = lo.logdir(repo)
    amcl_json = os.path.join(logdir, 'launch_amcl.json')

    base = lo.common_args(run_cfg, map_name, sim) + ['--logdir', logdir]
    amcl_cmd = [sys.executable, '-u', lo.script(repo, 'real', 'race', 'localization',
                                                'launch_amcl.py'), '--hold'] + base
    if official_start is not None:
        # The saved official start is where the path was prepared - with a path made
        # in advance (offline_path.py) not where the car stands now.  Let the laser
        # search place the car first and keep the saved start only as the fallback.
        amcl_cmd += ['--initial-pose=' + ','.join(map(str, official_start)), '--search-first']
    race_cmd = [sys.executable, '-u', lo.script(repo, 'real', 'race', 'race_node_real.py'),
                '--laps', '0', '--stall-timeout', '0', '--timeout', timeout] + base
    if speed_cap:
        race_cmd += ['--speed-cap', speed_cap]
    if exam_log:
        race_cmd += ['--exam-log']
    ops_cmd = [sys.executable, '-u', lo.script(repo, 'real', 'race', 'tools', 'race_ops.py'),
               '--config', run_cfg, '--map-name', map_name]
    if sim:
        ops_cmd += ['--sim', '--yes']

    amcl = ExecuteProcess(cmd=amcl_cmd, cwd=repo, output='screen', name='localization')
    race = ExecuteProcess(cmd=race_cmd, cwd=repo, output='screen', name='race')
    ops = ExecuteProcess(cmd=ops_cmd, cwd=repo, output='screen', name='ops')
    state = {'started': False}

    def on_amcl_io(event):
        if state['started']:
            return None
        text = event.text.decode(errors='replace')
        if 'localization is up' not in text:
            return None
        state['started'] = True
        ok = False
        why = 'launch_amcl.json 이 없다'
        try:
            with open(amcl_json) as fh:
                report = json.load(fh)
            ok = bool(report.get('ok'))
            why = str(report.get('why', '사유 없음'))
        except (OSError, ValueError) as exc:
            why = '%s' % exc
        if not ok:
            return [LogInfo(msg=lo.banner([
                '위치추정 실패: %s' % why,
                '다음 행동: 이전 AMCL·cartographer 가 남아 있는지 보고(ps -eo pid,args | grep amcl)',
                '          PID 로 종료한 뒤 같은 launch 명령을 다시 실행한다.',
                '          맵이 바뀌었으면 매핑 launch 를 다시 한다.'])),
                EmitEvent(event=Shutdown(reason='localization failed'))]
        return [LogInfo(msg=lo.banner([
            '위치추정 OK — 주행 노드와 상태 출력을 시작한다.',
            '로그: %s' % logdir,
            '설정: %s%s' % (run_cfg, ', 시험용 로그' if exam_log else ''),
            '속도 상한: %s' % (speed_cap + ' m/s' if speed_cap else '설정값 1.0 m/s')])),
            race, ops]

    def on_amcl_exit(event, context):
        if state['started']:
            return None
        return [LogInfo(msg=lo.banner([
            '위치추정 노드가 먼저 끝났다 (exit %s).' % event.returncode,
            '다음 행동: 맵(%s)과 /scan, odom -> base_link 를 확인하고 같은 명령을 다시 실행한다.'
            % mdir])),
            EmitEvent(event=Shutdown(reason='localization exited'))]

    def on_race_exit(event, context):
        if event.returncode == 0:
            msg = ['주행 노드가 정상 종료했다. 마지막 명령은 0 이다.',
                   '보고서: %s/race_node_real.md' % logdir]
        else:
            msg = ['주행 노드가 exit %s 로 끝났다.' % event.returncode,
                   '다음 행동: 위 REFUSING TO START 또는 stop reasons 줄을 읽는다.',
                   '  vehicle_status_missing  -> 수업 bringup 이 떠 있는지',
                   '  localization_untrusted  -> 위치 재설정 명령을 한 번 보낸다',
                   '  no global path / no map -> 매핑 launch 를 다시 한다']
        return [LogInfo(msg=lo.banner(msg)),
                EmitEvent(event=Shutdown(reason='race node exited'))]

    rc.start()
    return [LogInfo(msg=lo.banner([
        '주행 launch — 맵 %s, 설정 %s' % (map_name, os.path.basename(run_cfg)),
        rc.HELP,
        '준비 완료 전에 친 go 는 기억해 두고 준비되면 출발한다.',
        '비상정지를 걸었으면 clear 로 해제한 뒤 go 를 다시 친다.',
        '다른 탭 예비: ros2 topic pub --once /race/go std_msgs/msg/Bool "{data: true}"',
        '              (estop 은 /race/estop true·false, 위치 재설정은 /race/repose true)'])),
        amcl,
        RegisterEventHandler(OnProcessIO(target_action=amcl, on_stdout=on_amcl_io)),
        RegisterEventHandler(OnProcessExit(target_action=amcl, on_exit=on_amcl_exit)),
        RegisterEventHandler(OnProcessExit(target_action=race, on_exit=on_race_exit))]


def generate_launch_description():
    return LaunchDescription([
        SetLaunchConfiguration('sigterm_timeout', '20'),
        SetLaunchConfiguration('sigkill_timeout', '40'),
        DeclareLaunchArgument('map_name', default_value='track',
                              description='map directory under real/race/maps'),
        DeclareLaunchArgument('speed_cap', default_value='1.0',
                              description='lower the 1.0 m/s limit, e.g. 0.5'),
        DeclareLaunchArgument('timeout', default_value='5400',
                              description='overall wall-clock limit in seconds'),
        DeclareLaunchArgument('exam_log', default_value='false',
                              description='exam log level: core columns at 2 Hz'),
        DeclareLaunchArgument('sim', default_value='false',
                              description='Gazebo instead of the robot'),
        OpaqueFunction(function=setup)])
