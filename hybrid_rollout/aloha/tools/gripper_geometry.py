"""Piper-X two-finger geometry from the packaged gripper Xacro and collision meshes."""

from functools import lru_cache
from itertools import product
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .kinematics import forward


XACRO = (Path(__file__).resolve().parents[1] / "aloha_piperx" / "agx_arm_urdf" /
         "piper_x" / "urdf" / "piper_x_with_gripper_description.xacro")
MESH_DIRECTORY = XACRO.parents[2] / "agx_gripper" / "meshes"
# Corner order is product((min_x,max_x), (min_y,max_y), (min_z,max_z)).
BOX_EDGES = tuple((a, a ^ bit) for a in range(8) for bit in (1, 2, 4) if a < a ^ bit)


def _numbers(value, count):
    result = np.fromstring(value, sep=" ", dtype=np.float64)
    if result.shape != (count,) or not np.isfinite(result).all():
        raise ValueError("Invalid Piper-X gripper transform")
    return result


def _origin(joint):
    origin = joint.find("origin")
    if origin is None:
        raise ValueError("Piper-X gripper joint lacks an origin")
    return (_numbers(origin.get("xyz", "0 0 0"), 3),
            Rotation.from_euler("xyz", _numbers(origin.get("rpy", "0 0 0"), 3)))


def _stl_vertices(path):
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"Invalid finger collision mesh: {path}")
    count = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + 50 * count or count == 0:
        raise ValueError(f"Expected binary finger collision mesh: {path}")
    triangles = np.frombuffer(data, dtype=np.dtype([
        ("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]),
        offset=84, count=count)
    vertices = np.asarray(triangles["vertices"].reshape(-1, 3), dtype=np.float64)
    if not np.isfinite(vertices).all():
        raise ValueError(f"Nonfinite finger collision mesh: {path}")
    return vertices


@lru_cache(maxsize=1)
def _model():
    root = ET.parse(XACRO).getroot()
    joints = {joint.get("name"): joint for joint in root.findall("joint")}
    flange_joint = joints["flange_joint"]
    if (flange_joint.get("type") != "fixed" or
            flange_joint.find("parent").get("link") != "link6" or
            flange_joint.find("child").get("link") != "flange_link"):
        raise ValueError("Unexpected Piper-X flange chain")
    flange_origin = _origin(flange_joint)
    base_joint = joints["gripper_base_joint"]
    if (base_joint.get("type") != "fixed" or
            base_joint.find("parent").get("link") != "flange_link" or
            base_joint.find("child").get("link") != "gripper_base"):
        raise ValueError("Unexpected Piper-X gripper base chain")
    base_origin = _origin(base_joint)
    fingers = {}
    for index in (1, 2):
        name = f"gripper_link{index}"
        joint = joints[f"gripper_joint{index}"]
        link = root.find(f"./link[@name='{name}']")
        mesh = link.find("./collision/geometry/mesh") if link is not None else None
        mimic = joint.find("mimic")
        axis = joint.find("axis")
        if (joint.get("type") != "prismatic" or
                joint.find("parent").get("link") != "gripper_base" or
                joint.find("child").get("link") != name or
                mimic is None or mimic.get("joint") != "gripper" or
                mesh is None or axis is None):
            raise ValueError(f"Unexpected Piper-X finger chain: {name}")
        filename = Path(mesh.get("filename", "")).name
        if filename != f"{name}.stl":
            raise ValueError(f"Unexpected Piper-X finger mesh: {filename}")
        vertices = _stl_vertices(MESH_DIRECTORY / filename)
        # Both Piper-X finger joints map local +Y to the link6 +Z approach direction.
        distal = vertices[vertices[:, 1] >= vertices[:, 1].max() - 0.001]
        coordinates, indices = np.unique(distal[:, [0, 2]], axis=0, return_index=True)
        outline = distal[indices[ConvexHull(coordinates).vertices]]
        fingers[name] = {
            "origin": _origin(joint), "axis": _numbers(axis.get("xyz", ""), 3),
            "mimic": float(mimic.get("multiplier")),
            "vertices": vertices, "distal_vertices": distal,
            "distal_outline": outline,
            "mesh_bounds_m": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
        }
    return flange_origin, base_origin, fingers


def gripper_description():
    """Concise model details to accompany the current fingertip coordinates."""
    flange_origin, base_origin, fingers = _model()
    return {
        "source": XACRO.name, "frame": "link6", "opening_joint": "gripper",
        "opening_range_m": [0.0, 0.1],
        "flange_origin_xyz_m": flange_origin[0].tolist(),
        "flange_origin_rpy_rad": flange_origin[1].as_euler("xyz").tolist(),
        "gripper_base_origin_xyz_m": base_origin[0].tolist(),
        "gripper_base_origin_rpy_rad": base_origin[1].as_euler("xyz").tolist(),
        "fingers": {name: {
            "joint_origin_xyz_m": finger["origin"][0].tolist(),
            "joint_origin_rpy_rad": finger["origin"][1].as_euler("xyz").tolist(),
            "joint_axis_xyz": finger["axis"].tolist(),
            "opening_multiplier": finger["mimic"],
            "collision_mesh_bounds_local_m": finger["mesh_bounds_m"],
        } for name, finger in fingers.items()},
    }


def _finger_transforms(joints, opening_m):
    """Yield each mesh and its pose, using the same model as fingertip_feedback."""
    if not np.isfinite(opening_m) or not -0.01 <= opening_m <= 0.11:
        raise ValueError("Invalid gripper opening")
    opening_m = float(np.clip(opening_m, 0.0, 0.1))
    base_position, base_rotation = forward(joints)
    flange_origin, base_origin, fingers = _model()
    base_position = base_position + base_rotation.apply(flange_origin[0])
    base_rotation = base_rotation * flange_origin[1]
    base_position = base_position + base_rotation.apply(base_origin[0])
    base_rotation = base_rotation * base_origin[1]
    for name, finger in fingers.items():
        origin_xyz, origin_rotation = finger["origin"]
        position = base_position + base_rotation.apply(origin_xyz)
        rotation = base_rotation * origin_rotation
        position = position + rotation.apply(finger["axis"] * finger["mimic"] * opening_m)
        yield name, finger, position, rotation


def fingertip_feedback(joints, opening_m):
    """Compute distal finger positions and minimum finger surface Z in base_link."""
    result = {}
    for name, finger, position, rotation in _finger_transforms(joints, opening_m):
        distal_world = position + rotation.apply(finger["distal_vertices"])
        surface_world = position + rotation.apply(finger["vertices"])
        result[name] = {
            "tip_center_base_xyz_m": distal_world.mean(axis=0).tolist(),
            "lowest_surface_base_z_m": float(surface_world[:, 2].min()),
        }
    return result


def finger_geometry(joints, opening_m, *, base=None):
    """Return compact mesh geometry in the arm base, or transformed by base.

    Bounding boxes enclose the whole finger mesh; distal outlines bound the
    1 mm slice at maximum local Y. Neither defines calibrated contact pads.
    Extremal points are computed from transformed mesh vertices, not box corners.
    """
    result = {}
    for name, finger, position, rotation in _finger_transforms(joints, opening_m):
        if base is not None:
            position = base[:3, :3] @ position + base[:3, 3]
            rotation = Rotation.from_matrix(base[:3, :3]) * rotation
        surface = position + rotation.apply(finger["vertices"])
        distal = position + rotation.apply(finger["distal_vertices"])
        bounds = np.asarray(finger["mesh_bounds_m"])
        corners = np.array(list(product(*zip(bounds[0], bounds[1]))))
        closing = -rotation.apply(finger["axis"] * finger["mimic"])
        closing /= np.linalg.norm(closing)
        result[name] = dict(
            tip_center_xyz_m=distal.mean(axis=0).tolist(),
            tip_outline_xyz_m=(position + rotation.apply(finger["distal_outline"])).tolist(),
            bounds_corners_xyz_m=(position + rotation.apply(corners)).tolist(),
            lowest_surface_xyz_m=surface[np.argmin(surface[:, 2])].tolist(),
            highest_surface_xyz_m=surface[np.argmax(surface[:, 2])].tolist(),
            closing_direction_xyz=closing.tolist(),
        )
    return result
