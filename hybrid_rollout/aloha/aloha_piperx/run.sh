#!/usr/bin/env bash
set -e
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$project_dir${PYTHONPATH:+:$PYTHONPATH}"
mode="${1:-replay}"
if [[ $# -gt 0 ]]; then shift; fi
config="$project_dir/config.json"
demo=false
args=("$@")
for ((i=0;i<${#args[@]};i++)); do
  [[ "${args[i]}" == "--demo" ]] && demo=true
  if [[ "${args[i]}" == "--config" ]]; then config="${args[i+1]}"; fi
done
if ! $demo; then
  setup_paths=$(/usr/bin/python3 -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["setups"]))' "$config")
  while IFS= read -r setup_file; do
    [[ -f "$setup_file" ]] || { echo "环境文件缺失：$setup_file" >&2; exit 1; }
    source "$setup_file"
  done <<< "$setup_paths"
fi
if [[ "$mode" == "replay" ]]; then
  exec /usr/bin/python3 -m aloha_piperx.gui --config "$config" "$@"
else
  exec /usr/bin/python3 -m aloha_piperx.examples "$mode" --config "$config" "$@"
fi
