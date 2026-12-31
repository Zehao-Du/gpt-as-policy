#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./can_current_name.sh
case "${1:-right}" in
  right) ;;
  both) left=$(can_name_at '1-13:1.0') ;;
  *) echo 'Usage: prepare_can.sh [right|both]' >&2; exit 2 ;;
esac
right=$(can_name_at '1-12:1.0')
if [[ ${1:-right} == both ]]; then
  prepare_current_can "$left" 1000000
  printf 'Left Piper CAN ready: %s at 1000000 bps\n' "$left"
fi
prepare_current_can "$right" 1000000
printf 'Right Piper CAN ready: %s at 1000000 bps\n' "$right"
