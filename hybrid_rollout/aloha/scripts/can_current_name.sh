# Match each adapter by its USB serial number, which survives a port change.
# The argument is the original port used by the existing launch scripts.
can_name_at() {
  local address=$1 serial candidate device actual_serial
  case "$address" in
    '1-13:1.0') serial='004700364548570120353731' ;;
    '1-12:1.0') serial='004400424648571220363032' ;;
    '1-4:1.0') serial='0040002E4648571520303731' ;;
    *) echo "未知的 CAN 适配器映射：$address" >&2; return 1 ;;
  esac
  for candidate in /sys/class/net/*; do
    device=$(readlink -e "$candidate/device") || continue
    [[ $(cat "$candidate/type") == 280 ]] || continue
    actual_serial=$(cat "${device%/*}/serial" 2>/dev/null) || continue
    if [[ "$actual_serial" == "$serial" ]]; then
      basename "$candidate"
      return 0
    fi
  done
  echo "找不到序列号 $serial 对应的 CAN 接口（原端口 $address）" >&2
  return 1
}

can_is_ready() {
  local details
  details=$(ip -details link show dev "$1") || return 1
  [[ "$details" =~ \<([^,\>]+,)*UP([,\>]) ]] &&
    [[ "$details" =~ bitrate[[:space:]]+$2([[:space:]]|$) ]]
}

prepare_current_can() {
  local name=$1 bitrate=$2
  if ! can_is_ready "$name" "$bitrate"; then
    sudo ip link set dev "$name" down || return 1
    sudo ip link set dev "$name" up type can bitrate "$bitrate" || return 1
  fi
  can_is_ready "$name" "$bitrate" || { echo "$name 未达到 $bitrate bps" >&2; return 1; }
}
