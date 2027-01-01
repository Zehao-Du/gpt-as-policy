"""Decode ROS camera frames for ALOHA observations."""

import numpy as np


class StaleCameraInputs(RuntimeError):
    """Required camera streams exceeded the freshness limit."""


def ros_rgb_image(message):
    """Decode padded rgb8/bgr8 ROS images without cv_bridge."""
    if message.encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"Unsupported camera encoding: {message.encoding}")
    if message.height < 1 or message.width < 1 or message.step < message.width * 3:
        raise ValueError("Invalid image dimensions")
    raw = np.frombuffer(message.data, dtype=np.uint8)
    if raw.size != message.height * message.step:
        raise ValueError("Image byte count does not match row stride")
    image = raw.reshape(message.height, message.step)[:, :message.width * 3]
    image = image.reshape(message.height, message.width, 3)
    return np.ascontiguousarray(image[:, :, ::-1] if message.encoding == "bgr8" else image)


def ros_depth_image(message, *, scale_m=0.001, near_m=0.15, far_m=1.0):
    """Render 16UC1 depth: white=near, black=far, magenta=invalid."""
    if message.encoding != "16UC1":
        raise ValueError(f"Unsupported depth encoding: {message.encoding}")
    if not np.isfinite(scale_m) or scale_m <= 0:
        raise ValueError("Depth scale must be positive")
    if not np.isfinite(near_m) or not np.isfinite(far_m) or near_m < 0 or far_m <= near_m:
        raise ValueError("Invalid depth display range")
    if message.height < 1 or message.width < 1 or message.step < message.width * 2:
        raise ValueError("Invalid depth image dimensions")
    raw = np.frombuffer(message.data, dtype=np.uint8)
    if raw.size != message.height * message.step:
        raise ValueError("Depth byte count does not match row stride")
    dtype = ">u2" if message.is_bigendian else "<u2"
    depth = np.frombuffer(raw.reshape(message.height, message.step)[:, :message.width * 2].tobytes(),
                          dtype=dtype).reshape(message.height, message.width)
    metres = depth.astype(np.float32) * scale_m
    brightness = np.rint(255 * (1 - np.clip((metres - near_m) / (far_m - near_m), 0, 1))).astype(np.uint8)
    image = np.repeat(brightness[:, :, None], 3, axis=2)
    image[depth == 0] = (255, 0, 255)
    return image
