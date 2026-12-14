#!/usr/bin/env bash
set -uo pipefail

DRIVE_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
DRIVE_STAGE=init
DRIVE_MODEL="${LIMO_MODEL:-PRO}"
DRIVE_MAP=track
DRIVE_WAIT=120
DRIVE_LOGS="$DRIVE_REPO/logs/exam_drive_$$"
DRIVE_BRINGUP=0
DRIVE_RVIZ=0
DRIVE_BRINGUP_PID=""
DRIVE_RVIZ_PID=""

die() {
  printf 'rr 실패: [%s] %s\n' "$DRIVE_STAGE" "$1" >&2
  exit 1
}

say() {
  printf '== rr [%s] %s\n' "$DRIVE_STAGE" "$1"
}

stop_child() {
  local pid="$1" waited=0
  [ -n "$pid" ] || return 0
  kill -INT -"$pid" 2>/dev/null || kill -INT "$pid" 2>/dev/null || true
  while kill -0 "$pid" 2>/dev/null && [ "$waited" -lt 24 ]; do
    sleep 0.5
    waited=$((waited + 1))
  done
  kill -0 "$pid" 2>/dev/null && { kill -KILL -"$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null; } || true
}

cleanup() {
  stop_child "$DRIVE_RVIZ_PID"
  stop_child "$DRIVE_BRINGUP_PID"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --model) DRIVE_MODEL="$2"; shift 2 ;;
    --map) DRIVE_MAP="$2"; shift 2 ;;
    --wait) DRIVE_WAIT="$2"; shift 2 ;;
    --logs) DRIVE_LOGS="$2"; shift 2 ;;
    --bringup) DRIVE_BRINGUP=1; shift ;;
    --rviz) DRIVE_RVIZ=1; shift ;;
    *) die "모르는 옵션: $1" ;;
  esac
done

DRIVE_STAGE=ROS
export LIMO_MODEL="$DRIVE_MODEL"
mkdir -p "$DRIVE_LOGS" || die "로그 폴더를 만들 수 없다: $DRIVE_LOGS"
set +u
if [ -f /opt/ros/humble/setup.bash ]; then
  source /opt/ros/humble/setup.bash
else
  set -u
  die 'ROS 2 Humble 이 이미지 안에 없다'
fi
source "$DRIVE_REPO/real/race/tools/overlay.sh" || {
  set -u
  die "드라이버 워크스페이스를 컨테이너 안에서 못 찾았다 — 위 candidates 줄의 경로를 LIMO_DRIVER_WS 로 준다"
}
set -u
cd "$DRIVE_REPO" || die "저장소로 들어갈 수 없다: $DRIVE_REPO"
trap cleanup EXIT INT TERM

if [ "$DRIVE_BRINGUP" = 1 ]; then
  DRIVE_STAGE=bringup
  setsid ros2 launch real/launch/bringup.launch.py > "$DRIVE_LOGS/bringup.log" 2>&1 &
  DRIVE_BRINGUP_PID=$!
  sleep 3
  kill -0 "$DRIVE_BRINGUP_PID" 2>/dev/null \
    || die "같은 컨테이너의 bringup 이 바로 죽었다 — $DRIVE_LOGS/bringup.log 의 마지막 줄을 본다"
  say "컨테이너 안 bringup PID $DRIVE_BRINGUP_PID, 로그 $DRIVE_LOGS/bringup.log"
fi

DRIVE_STAGE=토픽대기
DRIVE_DEADLINE=$(( $(date +%s) + DRIVE_WAIT ))
DRIVE_READY=0
while [ "$(date +%s)" -lt "$DRIVE_DEADLINE" ]; do
  if timeout 40 python3 real/diag/dds_check.py --seconds 5 > "$DRIVE_LOGS/wait.log" 2>&1; then
    DRIVE_READY=1
    break
  fi
  printf '   %s\n' "$(grep -E '^/(scan|odometry)' "$DRIVE_LOGS/wait.log" | tr '\n' ' ')"
  if [ -n "$DRIVE_BRINGUP_PID" ] && ! kill -0 "$DRIVE_BRINGUP_PID" 2>/dev/null; then
    die "bringup 이 멈췄다 — $DRIVE_LOGS/bringup.log 의 마지막 줄을 본다"
  fi
done
[ "$DRIVE_READY" = 1 ] \
  || die "$DRIVE_WAIT 초 안에 /scan 과 /odometry/filtered 가 안 왔다 — $DRIVE_LOGS/wait.log 를 본다 (bringup 로그, 리모컨, 라이다 USB 순서로 확인)"
say '/scan · /tf · /odometry/filtered 수신'

DRIVE_STAGE=통신점검
DRIVE_MAP_YAML="$DRIVE_REPO/real/race/maps/$DRIVE_MAP/map.yaml"
[ -f "$DRIVE_MAP_YAML" ] \
  || die "맵이 없다: $DRIVE_MAP_YAML — 와이파이를 켜고 sp <받은맵폴더> 를 먼저 실행한다"
timeout 120 python3 real/diag/dds_check.py --seconds 8 --map-server "$DRIVE_MAP_YAML" \
  2>&1 | tee "$DRIVE_LOGS/dds_check.log"
grep -q '^PASS' "$DRIVE_LOGS/dds_check.log" \
  || die "통신 점검 실패 — 위 MISSING 줄이 원인이다 (map_server/get_state 가 MISSING 이면 RUNBOOK 3-A 폴백으로 바꾼다)"
say '토픽 3개 + map_server/get_state 확인'

DRIVE_PATH_STATE=none
[ "$DRIVE_MAP" = exam ] && DRIVE_PATH_STATE=$(python3 - "$DRIVE_REPO/real/race/maps/exam" <<'PYEOF' 2>/dev/null
import os, sys
sys.path.insert(0, os.path.join(os.getcwd(), 'real', 'race', 'tools'))
import exam_map
r = exam_map.path_ready(sys.argv[1])
if r is True:
    print('ready')
elif r is None:
    print('none')
else:
    moved = exam_map.retire_stale_path(sys.argv[1])
    print('stale %s -> %s' % (r, moved))
PYEOF
)
case "$DRIVE_PATH_STATE" in
  ready) say '미리 만든 PASS 경로를 쓴다 — 경로 단계를 건너뛴다' ;;
  stale*) say "쓸 수 없는 옛 경로를 치웠다 (${DRIVE_PATH_STATE#stale }) — 경로를 다시 만든다" ;;
esac
DRIVE_DIR_FILE="$DRIVE_REPO/real/race/maps/exam/.direction"
if [ "$DRIVE_MAP" = exam ] && [ ! -f "$DRIVE_REPO/real/race/maps/exam/global_path.npz" ] \
   && [ -f "$DRIVE_DIR_FILE" ]; then
  # rr ccw / rr cw: build the path with no RViz click (2026-12-14).  The start is
  # picked on the track automatically; it only orients the loop - the laser search
  # places the car wherever it stands.
  DRIVE_DIR="$(tr -d '[:space:]' < "$DRIVE_DIR_FILE")"
  case "$DRIVE_DIR" in ccw|cw) ;; *) die "$DRIVE_DIR_FILE 에 ccw 또는 cw 가 아니라 '$DRIVE_DIR' 이 있다 — rr ccw 또는 rr cw 로 다시" ;; esac
  DRIVE_STAGE=경로자동
  DRIVE_FAST=""
  [ "$DRIVE_MODEL" = LIMO1 ] && DRIVE_FAST="--fast"
  say "경로 자동 생성 — 방향 $DRIVE_DIR, RViz 없이 (몇 분 걸릴 수 있다)"
  timeout 1800 python3 real/race/tools/offline_path.py real/race/maps/exam/map.yaml \
    --dir "$DRIVE_DIR" --model "$DRIVE_MODEL" $DRIVE_FAST 2>&1 | tee "$DRIVE_LOGS/precompute.log"
  grep -q '^PASS ·' "$DRIVE_LOGS/precompute.log" \
    || die "경로 자동 생성이 PASS 가 아니다 — 위 FAIL 줄을 본다. RViz 로 찍으려면 rr click"
  say "경로 PASS · 방향 $DRIVE_DIR — 그대로 주행 준비로 넘어간다"
fi
if [ "$DRIVE_MAP" = exam ] && [ ! -f "$DRIVE_REPO/real/race/maps/exam/global_path.npz" ]; then
  if [ "$DRIVE_RVIZ" = 1 ]; then
    DRIVE_STAGE=RViz
    if command -v rviz2 >/dev/null 2>&1; then
      setsid rviz2 -d real/launch/real.rviz > "$DRIVE_LOGS/rviz.log" 2>&1 &
      DRIVE_RVIZ_PID=$!
      say "RViz PID $DRIVE_RVIZ_PID — 2D Pose Estimate 로 출발점을 찍는다"
    else
      say 'rviz2 가 이미지에 없다 — 출발점을 숫자로 주려면 ep --official-start X Y YAW 를 쓴다'
    fi
  fi
  DRIVE_STAGE=경로계산
  say 'RViz 에서 출발 표시를 찍고 주행 방향으로 드래그한다'
  timeout 1800 python3 real/race/precompute_real.py --map-name exam --rviz-start \
    2>&1 | tee "$DRIVE_LOGS/precompute.log"
  grep -qE '^ +PASS +-' "$DRIVE_LOGS/precompute.log" \
    || die "경로 계산이 PASS 가 아니다 — 위 거부 사유와 $DRIVE_LOGS/precompute.log 를 본다"
  stop_child "$DRIVE_RVIZ_PID"
  DRIVE_RVIZ_PID=""
  say '경로 PASS'
fi

DRIVE_STAGE=주행
say "ros2 launch real/launch/race.launch.py map_name:=$DRIVE_MAP"
ros2 launch real/launch/race.launch.py map_name:="$DRIVE_MAP"
exit $?
