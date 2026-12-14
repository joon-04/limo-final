#!/usr/bin/env bash
# Pure/unit verification only. Launches no driver, simulator, or real-car motion.
set -euo pipefail
TASK_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
TASK_PYTHON="${PYTHON:-/usr/bin/python3}"
TASK_CHECK_LOG="${1:-$TASK_REPO/logs/tmp/checks_$(date +%Y%m%d_%H%M%S)_$$}"
mkdir -p "$TASK_CHECK_LOG"
set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=219 ROS_LOCALHOST_ONLY=1
export PYTHONPYCACHEPREFIX="$TASK_CHECK_LOG/pycache"
cd "$TASK_REPO"
for suite in test_safety test_obstacles test_review_regressions test_tracking_collision test_preflight_tools test_real_v2 test_planner_v1 test_dyn_v1 test_simple_ops test_cpp_autobuild test_cpp_align test_console_v34 test_relocalize_v35 test_ack_bridge test_real_final3 test_real_lidar_sim test_limo1 test_mapping_launch test_map_session test_kappa_precheck test_track_report test_recover test_dds_lo test_ghost_static test_exam_rules test_shortcuts test_exam_map test_lead_pass test_lidar_params test_pose_owner test_rejoin_diag test_no_hold_deadlock test_creep_persists test_blocked_creep test_creep_vehicle test_cov_path_frame test_blocked_reset test_degraded_start test_relocalize_v2 test_official_gaps test_ignore_behind test_offline_path; do
  "$TASK_PYTHON" "real/race/tests/$suite.py" > "$TASK_CHECK_LOG/$suite.log" 2>&1 || {
    cat "$TASK_CHECK_LOG/$suite.log"; exit 1;
  }
  echo "$suite: PASS"
done
"$TASK_PYTHON" -m compileall -q real/race real/diag real/launch
for script in sc.sh i docker/run_robot.sh docker/pro.sh real/race/tools/run_sim.sh real/race/tools/simctl.sh real/race/tools/run_checks.sh real/race/tools/overlay.sh real/race/tools/sim_lock.sh real/race/cpp/build.sh real/race/tools/exam_host.sh real/race/tools/exam_drive.sh; do
  bash -n "$script"
done
git diff --check
echo "checks passed; logs $TASK_CHECK_LOG"
