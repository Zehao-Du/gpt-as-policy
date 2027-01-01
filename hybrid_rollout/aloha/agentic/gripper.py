"""Task-independent gripper reports and explicitly model-based RGB overlays."""

import cv2
import numpy as np

from hexashell.vision.cameras import Camera
from hexashell.vision.overlay import View

from ..tools.dual import transform_pose
from ..tools.gripper_geometry import BOX_EDGES, finger_geometry


def describe_arm(client, side, state):
    base = client.left_base if side == "left" else None
    position, rotation = transform_pose(base, *client.pose(state[:6]))
    return dict(
        frame="left_base_link" if side == "left" and base is None else "right_base_link",
        joints_rad=state[:6].tolist(), opening_measured_m=float(state[6]),
        opening_model_m=float(np.clip(state[6], 0, .1)),
        tcp_xyz_m=position.tolist(),
        approach_direction_xyz=rotation.apply([0, 0, 1]).tolist(),
        closing_axis_xyz=rotation.apply([1, 0, 0]).tolist(),
        fingers=finger_geometry(state[:6], state[6], base=base),
    )


def _projector(view):
    camera = view.camera
    if not isinstance(camera, Camera):
        raise ValueError("Camera pose or matching RGB intrinsics are unavailable")
    distortion = getattr(view, "rgb_distortion", {})
    coefficients = np.asarray(distortion.get("coefficients", []), dtype=float)
    model = distortion.get("model", "")
    if coefficients.ndim != 1 or not np.isfinite(coefficients).all():
        raise ValueError("Invalid RGB distortion coefficients")
    distorted = bool(np.any(coefficients))
    if distorted and not (model in ("plumb_bob", "rational_polynomial") and
                          len(coefficients) in (4, 5, 8, 12, 14)):
        raise ValueError(f"Unsupported nonzero RGB distortion: {model!r}; no overlay projected")

    def project(points):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        pixels, depths = camera.project(points)
        front = depths > 1e-6
        if distorted and front.any():
            # Camera uses X right, Y up, -Z forward; OpenCV expects Y down, Z forward.
            local = camera.to_camera(points[front]) * [1, -1, -1]
            pixels[front] = cv2.projectPoints(local, np.zeros(3), np.zeros(3),
                                             camera.matrix(), coefficients)[0].reshape(-1, 2)
        inside = (front & np.isfinite(pixels).all(axis=1) &
                  (pixels[:, 0] >= 0) & (pixels[:, 0] <= camera.width - 1) &
                  (pixels[:, 1] >= 0) & (pixels[:, 1] <= camera.height - 1))
        return [p.tolist() if valid else None for p, valid in zip(pixels, inside)]

    return project, model if distorted else "pinhole"


def project_grippers(view, arms):
    """Project into this exact RGB view; None pixels are behind/outside the image."""
    result = dict(status="unavailable", frame_id=view.frame_id,
                  image_size_wh=[view.image.shape[1], view.image.shape[0]], arms={}, warnings=[])
    try:
        project, model = _projector(view)
        result.update(status="available", projection_model=model)
        for side, arm in arms.items():
            if arm["frame"] != "right_base_link":
                result["warnings"].append(f"{side}: no base transform into camera world; projection skipped")
                continue
            tcp = np.asarray(arm["tcp_xyz_m"])
            projected = dict(tcp_uv=project([tcp])[0],
                             approach_arrow_uv=project([tcp, tcp + .02 * np.array(
                                 arm["approach_direction_xyz"])]), fingers={})
            for name, finger in arm["fingers"].items():
                tip = np.array(finger["tip_center_xyz_m"])
                projected["fingers"][name] = dict(
                    tip_center_uv=project([tip])[0],
                    tip_outline_uv=project(finger["tip_outline_xyz_m"]),
                    bounds_corners_uv=project(finger["bounds_corners_xyz_m"]),
                    lowest_surface_uv=project([finger["lowest_surface_xyz_m"]])[0],
                    highest_surface_uv=project([finger["highest_surface_xyz_m"]])[0],
                    closing_arrow_uv=project([tip, tip + .015 * np.array(finger["closing_direction_xyz"])]),
                )
            result["arms"][side] = projected
        if not result["arms"]:
            result["status"] = "unavailable"
    except (ValueError, cv2.error) as exc:
        result.update(status="unavailable", arms={})
        result["warnings"].append(str(exc))
    return result


def _dashed_line(image, start, end, color, thickness=1):
    """A model edge; clip before drawing so crops cannot create huge coordinates."""
    height, width = image.shape[:2]
    visible, a, b = cv2.clipLine((0, 0, width, height), start, end)
    if not visible:
        return
    a, b = np.array(a, float), np.array(b, float)
    length = float(np.linalg.norm(b - a))
    if length < 1:
        return
    for distance in np.arange(0, length, 9):
        p = np.rint(a + (b - a) * distance / length).astype(int)
        q = np.rint(a + (b - a) * min(distance + 5, length) / length).astype(int)
        cv2.line(image, tuple(p), tuple(q), color, thickness, cv2.LINE_AA)


def render_grippers(view, projection, *, crop=None, zoom=None):
    """Draw compact model bounds, distal outlines and direction arrows on RGB."""
    canvas = View(view.image, crop=crop, zoom=zoom)
    for side, arm in projection["arms"].items():
        label = "L" if side == "left" else "R"
        if arm["tcp_uv"] is not None:
            canvas.mark(*arm["tcp_uv"], f"{label} TCP", (255, 255, 0))
        colors = ((40, 220, 220), (255, 170, 0)) if side == "right" else ((80, 230, 80), (230, 80, 230))
        for index, (name, finger) in enumerate(arm["fingers"].items()):
            color = colors[index]
            for points, edges, thickness in (
                    (finger["bounds_corners_uv"], BOX_EDGES, 1),
                    (finger["tip_outline_uv"], tuple((i, (i + 1) % len(finger["tip_outline_uv"]))
                                                   for i in range(len(finger["tip_outline_uv"]))), 2)):
                for a, b in edges:
                    if points[a] is not None and points[b] is not None:
                        _dashed_line(canvas.image, canvas.to_view(*points[a]),
                                     canvas.to_view(*points[b]), color, thickness)
            if finger["tip_center_uv"] is not None:
                canvas.mark(*finger["tip_center_uv"], f"{label} F{index + 1}", color)
            arrow = finger["closing_arrow_uv"]
            if all(p is not None for p in arrow):
                cv2.arrowedLine(canvas.image, canvas.to_view(*arrow[0]), canvas.to_view(*arrow[1]),
                                color, 1, cv2.LINE_AA, tipLength=.3)
        arrow = arm["approach_arrow_uv"]
        if all(p is not None for p in arrow):
            cv2.arrowedLine(canvas.image, canvas.to_view(*arrow[0]), canvas.to_view(*arrow[1]),
                            (255, 255, 0), 1, cv2.LINE_AA, tipLength=.3)
    # A model point can project through an occluder; never label it as visible/contacting.
    for index, text in enumerate(("MODEL PROJECTION", "Visibility/contact: unknown",
                                  "Dashed: bounds / distal outline")):
        y = 17 + 17 * index
        cv2.putText(canvas.image, text, (5, y), cv2.FONT_HERSHEY_SIMPLEX, .42,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas.image, text, (5, y), cv2.FONT_HERSHEY_SIMPLEX, .42,
                    (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas.image, view.cam, (5, max(12, canvas.image.shape[0] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 0), 1, cv2.LINE_AA)
    return canvas.image
