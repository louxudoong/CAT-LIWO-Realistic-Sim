#!/usr/bin/env bash
# Compile the OpenMP C++17 BVH Mid-360 + IMU + Dual-Wheel ROS1 bag synthesizer.
# Usage:
#   CATKIN_WS=/path/to/your/catkin_ws bash sim_pipeline/sensor_sim/build_sensor_sim.sh
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source /opt/ros/noetic/setup.bash
if [ -n "${CATKIN_WS:-}" ] && [ -f "$CATKIN_WS/devel/setup.bash" ]; then
  source "$CATKIN_WS/devel/setup.bash"
fi
INC_CATKIN=""
if [ -n "${CATKIN_WS:-}" ] && [ -d "$CATKIN_WS/devel/include" ]; then
  INC_CATKIN="-I$CATKIN_WS/devel/include"
elif [ -n "${CMAKE_PREFIX_PATH:-}" ]; then
  FIRST_WS="$(echo "$CMAKE_PREFIX_PATH" | cut -d: -f1)"
  if [ -d "$FIRST_WS/include" ]; then
    INC_CATKIN="-I$FIRST_WS/include"
  fi
fi

g++ -O3 -std=c++17 -fopenmp -march=native   "$ROOT/sim_pipeline/sensor_sim/generate_bag_cpp.cpp"   $INC_CATKIN   -I/opt/ros/noetic/include -I/usr/include/eigen3   -L/opt/ros/noetic/lib -Wl,-rpath,/opt/ros/noetic/lib   -lrosbag -lrosbag_storage -lroscpp_serialization -lrostime -lroscpp -lconsole_bridge   -o "$ROOT/sim_pipeline/sensor_sim/generate_bag_cpp"

echo "Built: $ROOT/sim_pipeline/sensor_sim/generate_bag_cpp"
echo "Run with: $ROOT/sim_pipeline/sensor_sim/generate_bag_cpp"
