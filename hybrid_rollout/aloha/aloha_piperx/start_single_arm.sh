#!/usr/bin/env bash
set -euo pipefail

mode=${1:-}
side=${2:-}
case "$side" in
  left) usb_address='1-13:1.0' ;;
  right) usb_address='1-12:1.0' ;;
  *) echo '需要指定 left 或 right' >&2; exit 2 ;;
esac
source "$(dirname -- "${BASH_SOURCE[0]}")/../data_collection/can_current_name.sh"
port=$(can_name_at "$usb_address")
can_ready() { can_is_ready "$port" 1000000; }
case "$mode" in
  check) can_ready ;;
  configure) prepare_current_can "$port" 1000000 ;;
  run|run-move-p)
    can_ready || { echo "$port 未就绪，请检查 CAN 配置。" >&2; exit 1; }
    if [[ "$mode" == run-move-p ]]; then
      driver=(/usr/bin/python3 -m aloha_piperx.fixed_cartesian_driver)
    else
      driver=(ros2 run piper piper_single_ctrl)
    fi
    exec "${driver[@]}" --ros-args \
      -r "__node:=piper_${side}_ctrl_node" \
      -p "can_port:=$port" -p "piper_name:=$side" \
      -p auto_enable:=true -p rviz_ctrl_flag:=false -p girpper_exist:=true \
      -r "pos_cmd:=/pos_${side}_cmd" -r "joint_ctrl_single:=/joint_${side}_states" \
      -r "enable_srv:=/piper_${side}_ctrl_node/enable_srv" \
      -r "enable_flag:=/piper_${side}_ctrl_node/enable_flag"
    ;;
  *) echo '用法：start_single_arm.sh check|configure|run|run-move-p left|right' >&2; exit 2 ;;
esac
