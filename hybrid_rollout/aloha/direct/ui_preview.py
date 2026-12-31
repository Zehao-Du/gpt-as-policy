"""Deterministic, synthetic traces for the local UI preview."""

import base64
from datetime import datetime, timedelta, timezone
import json
import struct
import zlib


def _png(frame, view):
    """Draw a small synthetic tabletop scene using only the standard library."""
    width, height = 320, 240
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # PNG filter: none.
        for x in range(width):
            if view.endswith("depth"):
                shade = 95 if y < 145 else 174
                color = (shade, shade, shade)
                object_x = 114 + frame * 24
                if (x - object_x) ** 2 + (y - 153) ** 2 < 24 ** 2:
                    color = (235, 235, 235)
                if 180 < x < 278 and 145 < y < 216:
                    color = (130, 130, 130)
                if 142 + frame * 9 < x < 155 + frame * 9 and 50 < y < 125:
                    color = (255, 0, 255)
                if 182 + frame * 9 < x < 195 + frame * 9 and 50 < y < 125:
                    color = (255, 0, 255)
            elif view in ("left_rgb", "right_rgb"):
                color = (210, 216, 203) if y < 145 else (166, 177, 158)
                object_x = 114 + frame * 24
                if (x - object_x) ** 2 + (y - 153) ** 2 < 24 ** 2:
                    color = (189, 58, 43)
                if 180 < x < 278 and 145 < y < 216:
                    color = (95, 137, 79)
                if 142 + frame * 9 < x < 155 + frame * 9 and 50 < y < 125:
                    color = (44, 49, 48)
                if 182 + frame * 9 < x < 195 + frame * 9 and 50 < y < 125:
                    color = (44, 49, 48)
            else:
                color = (224, 230, 221) if y < 42 else (191, 200, 184)
                if 210 < x < 300 and 104 < y < 205:
                    color = (90, 134, 78)
                object_x = 80 + frame * 45
                if (x - object_x) ** 2 + (y - 150) ** 2 < 19 ** 2:
                    color = (188, 52, 40)
                if 122 + frame * 14 < x < 136 + frame * 14 and 56 < y < 112:
                    color = (43, 51, 52)
                if 153 + frame * 14 < x < 167 + frame * 14 and 56 < y < 112:
                    color = (43, 51, 52)
            rows.extend(color)

    def chunk(kind, payload):
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload) & 0xffffffff))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(rows), 6))
           + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def preview_events(summarize_event):
    """Return sample calls in the same shape as the real trace API."""
    now = datetime.now(timezone.utc)
    feedback = [0.02, -0.18, 0.31, -0.02, 0.25, 0.04, 0.06]
    pose = [0.28, -0.08, 0.19, 0.0, 0.03, 0.0, 0.06]
    camera_names = ["front_rgb", "left_rgb", "right_rgb",
                    "front_depth", "left_depth", "right_depth"]
    images = [tuple(_png(index, view) for view in camera_names)
              for index in range(3)]

    def call(index, mode, targets, duration, cost):
        history = []
        content = []
        for group in images[:index + 2]:
            history.append({"right_feedback": feedback, "right_eef_feedback": pose})
        request = {
            "task": "将红色物体放入绿色目标区域（预览示例）",
            "output_mode": mode,
            "right_feedback": feedback,
            "right_eef_feedback": pose,
            "observations_oldest_to_newest": history,
            "images_per_observation": camera_names,
            "depth_clearance_estimate": {
                "status": "candidate_only", "estimated_clearance_m": 0.034,
                "uncertainty_m": 0.025,
                "calibration_status": "candidate_requires_independent_board_reposition_check",
            },
        }
        content.append({"type": "input_text", "text": json.dumps(request, ensure_ascii=False)})
        for group in images[:index + 2]:
            content.extend({"type": "input_image", "image_url": view} for view in group)
        return summarize_event({
            "id": f"preview-{index}",
            "started_at": (now - timedelta(seconds=(1 - index) * 28)).isoformat(),
            "status": "completed",
            "duration_s": duration,
            "input": {"model": "preview/gpt-6-astra", "input": [{"role": "user", "content": content}]},
            "output": {"usage": {"input_tokens": 1520 + index * 240,
                                 "output_tokens": 185 + index * 52, "cost": cost},
                       "output": [{"content": [{"type": "output_text",
                                                "text": json.dumps({
                                                    "done": False,
                                                    "stop_reason": "none",
                                                    "fingertip_table_relation": "near_table",
                                                    "action_reason": "Move the right gripper toward the red cube while keeping the wooden frame still.",
                                                    "right_targets": targets})}]}]},
        })

    joint_targets = [[0.025, -0.175, 0.31, -0.02, 0.25, 0.04, 0.06],
                     [0.03, -0.17, 0.315, -0.02, 0.25, 0.04, 0.06],
                     [0.035, -0.165, 0.32, -0.02, 0.25, 0.04, 0.055]]
    relative_targets = [[0.002, 0.0, 0.0, 0.0, 0.0, 0.0, 0.06],
                        [0.004, 0.0, -0.002, 0.0, 0.0, 0.0, 0.06],
                        [0.005, 0.001, -0.004, 0.0, 0.0, 0.0, 0.055],
                        [0.005, 0.001, -0.005, 0.0, 0.0, 0.0, 0.045]]
    return [call(1, "rel_eef", relative_targets, 18.56, "0.02410"),
            call(0, "abs_joint", joint_targets, 12.34, "0.01720")]
