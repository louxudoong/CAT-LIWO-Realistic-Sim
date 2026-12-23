#!/usr/bin/env bash
# Interactive RViz replay of the realistic 150m Mid-360 powerline simulation with CAT-LIWO.
# Usage:
#   # If your CAT-LIWO catkin_ws is already sourced in this shell:
#   bash sim_pipeline/eval_and_video/replay_in_rviz.sh 1.0
#   # Or specify CATKIN_WS explicitly:
#   CATKIN_WS=/path/to/your/catkin_ws bash sim_pipeline/eval_and_video/replay_in_rviz.sh 1.0
set -e
RATE="${1:-1.0}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [ -f /opt/ros/noetic/setup.bash ]; then
  # shellcheck disable=SC1091
  source /opt/ros/noetic/setup.bash
fi
if [ -n "${CATKIN_WS:-}" ] && [ -f "$CATKIN_WS/devel/setup.bash" ]; then
  # shellcheck disable=SC1091
  source "$CATKIN_WS/devel/setup.bash"
fi

echo "Starting roscore, CAT-LIWO, RViz, and rosbag play (rate=${RATE}x)..."
echo "Press Ctrl+C to stop all nodes cleanly."

trap 'kill 0' EXIT

roscore >/dev/null 2>&1 &
sleep 2
rosparam set /use_sim_time true
rosparam load "$ROOT/sim_pipeline/config/cat_liwo_realistic_mid360.yaml"

rosrun cat_liwo cat_liwo_mapping &
rviz -d "$ROOT/outputs/eval/replay_realistic_sim.rviz" >/dev/null 2>&1 &
sleep 2
rosbag play --clock -r "$RATE" "$ROOT/sim_data/realistic_span150m_mid360.bag"
wait
