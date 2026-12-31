"""Export RGB keyframes and matching raw depth/calibration from a demonstration."""

import argparse
import bisect
import json
import math
from pathlib import Path
import shutil
import sys

import cv2

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "hybrid_rollout.aloha.scripts"

from .record_demo import CAMERAS, write_json


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def select_keyframes(frames, markers, *, times=None, every=None):
    if not frames:
        raise ValueError("Episode has no recorded frames")
    stamps = [frame["t_s"] for frame in frames]
    if any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError("Frame timestamps must be strictly increasing")
    by_index = {frame["frame_index"]: frame for frame in frames}
    selected = {}
    if times is None and every is None:
        for marker in markers:
            index = marker["frame_index"]
            if index not in by_index:
                raise ValueError(f"Marker points to a missing frame: {index}")
            selected.setdefault(index, []).append({"label": marker["label"],
                "marked_t_s": marker["marked_t_s"], "marker_lag_s": marker["marker_lag_s"]})
        if not selected:
            raise ValueError("No markers. Select times with --times or use --every")
    else:
        if every is not None:
            if not math.isfinite(every) or every <= 0:
                raise ValueError("Sampling interval must be finite and positive")
            count = int((stamps[-1] - stamps[0]) / every) + 1
            if count > len(frames):
                raise ValueError("Interval is smaller than the recorded frame spacing")
            times = [stamps[0] + step * every for step in range(count)]
        for target in times:
            if not math.isfinite(target) or not stamps[0] <= target <= stamps[-1]:
                raise ValueError(f"Time {target} outside recorded range {stamps[0]:.3f}..{stamps[-1]:.3f}s")
            position = bisect.bisect_left(stamps, target)
            index = min((min(position, len(stamps) - 1), max(0, position - 1)),
                        key=lambda value: abs(stamps[value] - target))
            selected.setdefault(frames[index]["frame_index"], []).append({"requested_t_s": target})
    return [(by_index[index], selected[index]) for index in sorted(selected)]


def export_episode(episode, output, *, views=CAMERAS, times=None, every=None):
    episode = episode.resolve()
    metadata = json.loads((episode / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("format") != "aloha_demo_v1":
        raise ValueError("Unsupported demonstration format")
    if metadata.get("capture_status") == "recording":
        raise ValueError("Stop the recorder before exporting keyframes")
    frames = read_lines(episode / "frames.jsonl")
    markers = read_lines(episode / "markers.jsonl")
    selected = select_keyframes(frames, markers, times=times, every=every)
    if not views or len(set(views)) != len(views) or any(view not in CAMERAS for view in views):
        raise ValueError("Choose unique views from front, left, right")
    output.mkdir(parents=True, exist_ok=False)
    captures = {}
    entries = []
    try:
        for name in views:
            video = (episode / metadata["videos"][name]).resolve()
            if not video.is_relative_to(episode):
                raise ValueError("Video path escapes the episode directory")
            capture = cv2.VideoCapture(str(video))
            captures[name] = capture
            if not capture.isOpened():
                raise ValueError(f"Cannot open {video}")
        for frame, labels in selected:
            index = frame["frame_index"]
            images = {}
            depth = {}
            for name, capture in captures.items():
                # AVI playback time can differ from wall time after skipped samples.
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                success, image = capture.read()
                if not success:
                    raise ValueError(f"Cannot read {name} video frame {index}")
                filename = f"{index:06d}_{name}.jpg"
                if not cv2.imwrite(str(output / filename), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError(f"Cannot write {filename}")
                images[name] = filename
                if name in frame.get("depth", {}):
                    info = frame["depth"][name]
                    source = (episode / info["path"]).resolve()
                    if not source.is_relative_to(episode):
                        raise ValueError("Depth path escapes the episode directory")
                    depth_filename = f"{index:06d}_{name}_depth.png"
                    shutil.copyfile(source, output / depth_filename)
                    depth[name] = {**info, "path": depth_filename}
            entries.append({**frame, "labels": labels, "images": images, "depth": depth,
                "action_to_next": "", "observed_result": ""})
        calibration_file = None
        if metadata.get("use_depth"):
            shutil.copyfile(episode / "calibration.json", output / "calibration.json")
            calibration_file = "calibration.json"
        manifest = {"format": "aloha_demo_keyframes_v1", "source_episode": str(episode),
            "task_type": metadata["task_type"], "episode_outcome": metadata["outcome"],
            "note": metadata["note"], "images_per_keyframe": list(views), "keyframes": entries,
            "calibration_file": calibration_file, "depth_scale_m": metadata.get("depth_scale_m"),
            "usage": "Reference demonstration; not current observations. Review action/result annotations before use."}
        write_json(output / "demonstration.json", manifest)
        return manifest
    finally:
        for capture in captures.values():
            capture.release()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--views", nargs="+", choices=CAMERAS, default=list(CAMERAS))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--times", type=float, nargs="+", help="Session t_s from frames.jsonl, not AVI playback time")
    selection.add_argument("--every", type=float, help="Sample interval in seconds; default exports manual markers")
    args = parser.parse_args(argv)
    output = args.output or args.episode / "keyframes"
    manifest = export_episode(args.episode, output, views=args.views, times=args.times, every=args.every)
    print(f"已导出 {len(manifest['keyframes'])} 个时刻 × {len(args.views)} 路 RGB：{output.resolve()}")
    if manifest["calibration_file"]:
        print("已同时复制对应的原始16位深度PNG和 calibration.json。")
    print("请填写 action_to_next 和 observed_result；通过 --demonstration-path 选择标注后的 JSON 文件。")


if __name__ == "__main__":
    main()
