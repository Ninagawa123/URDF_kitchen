#!/usr/bin/env python3
"""
urdf_kitchen MCP Server - inspect, edit, render, export and verify project files

Usage:
  1. pip install mcp trimesh        (and "pip install mujoco" for check_mjcf / simulate_mjcf)
  2. claude mcp add urdf-kitchen -- python3 urdf_kitchen_mcp.py  （in urdf_kitchen directory.）
  3. boot claude and talk.

Reading and simple edits work directly on the project XML. Everything that needs the
Assembler (import, export, Build r_ from l_, pictures) runs it without a window, see
urdf_kitchen_headless.py.
"""

import copy
import csv
import datetime
import functools
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import xml.etree.ElementTree as ET

try:
    from mcp.server.mcpserver import MCPServer, Image
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer, Image

URDF_KITCHEN_DIR = os.path.dirname(os.path.abspath(__file__))
HEADLESS_SCRIPT = os.path.join(URDF_KITCHEN_DIR, "urdf_kitchen_headless.py")
HEADLESS_TIMEOUT_S = 600

mcp = MCPServer("urdf-kitchen")


# ── internal helpers ─────────────────────────────────────────────────────────

_tool_lock = threading.Lock()


def tool(function):
    """Register an MCP tool. Expected failures become {"status": "error"}, and tools run one at
    a time so that two edits of the same project cannot overwrite each other."""
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        try:
            with _tool_lock:
                return function(*args, **kwargs)
        except (OSError, ValueError, ET.ParseError) as e:
            if function.__annotations__.get("return") is str:
                return f"Error: {e}"
            return {"status": "error", "detail": str(e)}
    return mcp.tool()(wrapper)


def _abs(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


_AXIS_NAME = {0: "X", 1: "Y", 2: "Z", 3: "Fixed", 4: "Free", 5: "Slide"}
_AXIS_INDEX = {v: k for k, v in _AXIS_NAME.items()}
_INERTIA_KEYS = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
_MOVING_AXES = (0, 1, 2, 5)

# Input ports of the constraint nodes. They are not parts of the robot.
_CONSTRAINT_INPUTS = {"GearNode": ("driver", "follower"), "CoincidentNode": ("in_1", "in_2")}


def _node_type(elem: ET.Element) -> str:
    return (elem.findtext("type") or "").split(".")[-1]


def _is_constraint(elem: ET.Element) -> bool:
    return _node_type(elem) in _CONSTRAINT_INPUTS


def _set_text(parent: ET.Element, tag: str, value: str) -> None:
    """Set or create child element text."""
    elem = parent.find(tag)
    if elem is None:
        elem = ET.SubElement(parent, tag)
    elem.text = value


def _number(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a number, not {value!r}")
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def _boolean(value, label: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text not in ("true", "false", "1", "0"):
        raise ValueError(f"{label} must be true or false, not {value!r}")
    return text in ("true", "1")


def _vector(value, label: str, length: int = 3) -> list[float]:
    """[x, y, z] or "x y z" → list of floats"""
    items = value.replace(",", " ").split() if isinstance(value, str) else value
    if not isinstance(items, (list, tuple)) or len(items) != length:
        raise ValueError(f"{label} needs {length} numbers, not {value!r}")
    return [_number(v, label) for v in items]


def _join(values) -> str:
    return " ".join(str(float(v)) for v in values)


def _read_vector(elem: ET.Element | None, path: str, default=(0.0, 0.0, 0.0)) -> list[float]:
    text = elem.findtext(path) if elem is not None else None
    return [float(v) for v in text.split()] if text and text.strip() else list(default)


def _read_number(elem: ET.Element, tag: str, default: float = 0.0) -> float:
    text = elem.findtext(tag)
    return float(text) if text and text.strip() else default


def _axis_id(elem: ET.Element) -> int:
    return int(_read_number(elem, "rotation_axis"))


class Project:
    """A project XML file"""

    def __init__(self, filepath: str):
        self.path = _abs(filepath)
        self.dir = os.path.dirname(self.path)
        if not os.path.isfile(self.path):
            raise FileNotFoundError(f"File not found: {self.path}")
        self.root = ET.parse(self.path).getroot()
        if self.root.tag != "project":
            raise ValueError(f"Not a URDF Kitchen project (<{self.root.tag}>): {self.path}")

    # ── nodes ──
    @property
    def nodes(self) -> list[ET.Element]:
        return self.root.findall("nodes/node")

    @property
    def parts(self) -> list[ET.Element]:
        """The links: everything except base_link, gears and coincident constraints"""
        return [n for n in self.nodes if _node_type(n) != "BaseLinkNode" and not _is_constraint(n)]

    def find(self, name: str) -> ET.Element | None:
        return next((n for n in self.nodes if n.findtext("name") == name), None)

    def node(self, name: str) -> ET.Element:
        elem = self.find(name)
        if elem is None:
            similar = [n.findtext("name") for n in self.nodes
                       if name.lower() in (n.findtext("name") or "").lower()][:5]
            raise ValueError(f"Node '{name}' not found" + (f". Similar: {similar}" if similar else ""))
        return elem

    def add_node(self, elem: ET.Element) -> None:
        nodes = self.root.find("nodes")
        if nodes is None:
            nodes = ET.SubElement(self.root, "nodes")
        nodes.append(elem)

    def check_new_name(self, name: str) -> None:
        if not name or not name.strip():
            raise ValueError("The node name is empty")
        if self.find(name) is not None:
            raise ValueError(f"Node '{name}' already exists")

    def file(self, reference: str | None) -> str | None:
        """Absolute path of a file reference in the project"""
        return os.path.normpath(os.path.join(self.dir, reference.replace("\\", "/"))) if reference else None

    def reference(self, path: str) -> str:
        """Project reference for an existing file, given absolute or relative to the project"""
        found = os.path.normpath(os.path.join(self.dir, os.path.expanduser(path)))
        if not os.path.isfile(found):
            raise FileNotFoundError(f"File not found: {found}")
        try:
            return os.path.relpath(found, self.dir).replace(os.sep, "/")
        except ValueError:  # Another drive on Windows
            return found.replace(os.sep, "/")

    # ── connections ──
    @property
    def connections(self) -> list[dict]:
        return [{"from": c.findtext("from_node"), "from_port": c.findtext("from_port") or "out",
                 "to": c.findtext("to_node"), "to_port": c.findtext("to_port") or "in"}
                for c in self.root.findall("connections/connection")]

    def connect(self, from_node: str, from_port: str, to_node: str, to_port: str) -> None:
        conns = self.root.find("connections")
        if conns is None:
            conns = ET.SubElement(self.root, "connections")
        conn = ET.SubElement(conns, "connection")
        for tag, value in (("from_node", from_node), ("from_port", from_port),
                           ("to_node", to_node), ("to_port", to_port)):
            ET.SubElement(conn, tag).text = value

    def remove_connections(self, condition) -> list[dict]:
        """Remove the connections for which condition(dict) is true, and return them"""
        conns = self.root.find("connections")
        removed = []
        for c, info in list(zip(conns if conns is not None else [], self.connections)):
            if condition(info):
                conns.remove(c)
                removed.append(info)
        return removed

    def children(self) -> dict[str, list[dict]]:
        """{parent: [connection]} of the kinematic tree, without constraints"""
        constraints = {n.findtext("name") for n in self.nodes if _is_constraint(n)}
        children: dict[str, list[dict]] = {}
        for c in self.connections:
            if c["to"] not in constraints:
                children.setdefault(c["from"], []).append(c)
        return children

    def parent(self, name: str) -> dict | None:
        """The connection to the parent of a part"""
        return next((c for c in self.connections if c["to"] == name and c["to_port"] == "in"), None)

    def descendants(self, name: str) -> set[str]:
        children, found, queue = self.children(), set(), [name]
        while queue:
            for c in children.get(queue.pop(), []):
                if c["to"] not in found:
                    found.add(c["to"])
                    queue.append(c["to"])
        return found

    # ── connection points ──
    def point(self, name: str, port: str) -> ET.Element | None:
        """The <point> of an output port. None for base_link, whose point is always the origin."""
        elem = self.node(name)
        if _node_type(elem) == "BaseLinkNode":
            if port != "out":
                raise ValueError(f"'{name}' has only the port 'out'")
            return None
        points = elem.findall("points/point")
        match = re.fullmatch(r"out_([1-9]\d*)", port)
        if match is None or int(match[1]) > len(points):
            raise ValueError(f"'{name}' has no port '{port}'. Ports: {[f'out_{i + 1}' for i in range(len(points))]}. "
                             "Use set_connection_point without a port to add one")
        return points[int(match[1]) - 1]

    def add_point(self, name: str, xyz=(0, 0, 0), angle=(0, 0, 0), point_name=None) -> str:
        """Add a connection point to a part and return its port name"""
        elem = self.node(name)
        if _node_type(elem) != "FooNode":
            raise ValueError(f"Connection points cannot be added to '{name}'")
        points = elem.find("points")
        if points is None:
            points = ET.SubElement(elem, "points")
        number = len(points.findall("point")) + 1
        point = ET.SubElement(points, "point")
        ET.SubElement(point, "name").text = point_name or f"point_{number}"
        ET.SubElement(point, "type").text = "fixed"
        for tag, value in (("xyz", xyz), ("rpy", (0, 0, 0)), ("angle", angle)):
            ET.SubElement(point, tag).text = _join(value)
        return f"out_{number}"

    # ── joint values ──
    def limits(self, elem: ET.Element) -> tuple[float, float]:
        """Joint limits as shown in the inspector and used by the exporters: radians from the
        joint zero, or meters for Slide. Stored angle limits include body_angle."""
        if _axis_id(elem) == 5:
            return _read_number(elem, "slide_lower", -0.05), _read_number(elem, "slide_upper", 0.05)
        offset = _joint_offset(elem)
        return _read_number(elem, "joint_lower") - offset, _read_number(elem, "joint_upper") - offset

    def set_body_angle(self, elem: ET.Element, angle: list[float]) -> None:
        """Rotate a part in its joint (radians). The connection point of the parent must have the
        same angle, and the limits keep their distance from the joint zero."""
        before = _joint_offset(elem)
        _set_text(elem, "body_angle", _join(angle))
        _shift_limits(elem, _joint_offset(elem) - before)
        parent = self.parent(elem.findtext("name"))
        point = self.point(parent["from"], parent["from_port"]) if parent else None
        if point is not None:
            _set_text(point, "angle", _join(angle))

    # ── geometry ──
    def world_transforms(self) -> dict:
        """{name: 4x4 matrix} of all parts reachable from base_link, at the initial pose"""
        children = self.children()
        bases = [n.findtext("name") for n in self.nodes if _node_type(n) == "BaseLinkNode"]
        import numpy as np
        world = {name: np.eye(4) for name in bases}
        queue = list(bases)
        while queue:
            name = queue.pop()
            for c in children.get(name, []):
                child = self.find(c["to"])
                if child is None or c["to"] in world:
                    continue
                world[c["to"]] = world[name] @ self.local_transform(name, c["from_port"], child)
                queue.append(c["to"])
        return world

    def local_transform(self, parent: str, port: str, child: ET.Element):
        """Pose of a child in the frame of its parent, like the 3D view"""
        point = self.point(parent, port)
        angle, body_angle = _read_vector(point, "angle"), _read_vector(child, "body_angle")
        matrix = _matrix(_read_vector(point, "xyz"), _read_vector(point, "rpy")) @ _matrix((0, 0, 0), angle)
        if any(abs(a - b) > 1e-9 for a, b in zip(angle, body_angle)):
            matrix = matrix @ _matrix((0, 0, 0), body_angle)
        return matrix

    def mesh(self, elem: ET.Element):
        """Visual mesh of a part (trimesh) in the frame of the part"""
        path = self.file(elem.findtext("stl_file"))
        if path is None:
            raise ValueError(f"'{elem.findtext('name')}' has no mesh")
        mesh = _load_mesh(path)
        mesh.apply_scale(_read_vector(elem, "mesh_scale", (1.0, 1.0, 1.0)))
        mesh.apply_transform(_matrix(_read_vector(elem, "visual_origin/xyz"), _read_vector(elem, "visual_origin/rpy")))
        return mesh

    def missing_files(self) -> list[str]:
        return sorted({f"{n.findtext('name')}: {ref}" for n in self.nodes
                       for ref in [n.findtext("stl_file")] + [m.text for m in n.findall("colliders/collider/mesh")]
                       if ref and not os.path.exists(self.file(ref))})

    # ── saving ──
    def commit(self, output_path: str | None = None) -> dict:
        """Write the project. An existing file is backed up first, and replaced only after the new
        one was written completely."""
        target = _abs(output_path) if output_path else self.path
        target_dir = os.path.dirname(target)
        root = self.root
        if target_dir != self.dir:
            root = copy.deepcopy(root)
            for elem in root.iter():
                if elem.tag in ("stl_file", "xml_file", "mesh", "meshes_dir") and elem.text and elem.text.strip():
                    path = self.file(elem.text.strip())
                    try:
                        elem.text = os.path.relpath(path, target_dir).replace(os.sep, "/")
                    except ValueError:  # Another drive on Windows
                        elem.text = path.replace(os.sep, "/")
        ET.indent(root, space="  ")
        os.makedirs(target_dir, exist_ok=True)
        temporary = f"{target}.{os.getpid()}.tmp"
        try:
            ET.ElementTree(root).write(temporary, encoding="utf-8", xml_declaration=True)
            return _replace_project(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)


def _backup(filepath: str) -> str:
    """Create timestamped .bak copy; return backup path."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_path = f"{filepath}.{timestamp}.bak"
    shutil.copy2(filepath, backup_path)
    return backup_path


def _replace_project(temporary: str, target: str) -> dict:
    """Move a finished file to its place, with a backup of the old one"""
    backup_path = _backup(target) if os.path.exists(target) else None
    os.replace(temporary, target)
    return {
        "saved_path": target,
        "backup_path": backup_path,
        "note": "If this project is open in the Assembler, use Load Project to see the change. "
                "Saving from the open window would overwrite it.",
    }


def _joint_offset(elem: ET.Element) -> float:
    """The part of body_angle that the stored joint limits include"""
    axis = _axis_id(elem)
    return _read_vector(elem, "body_angle")[axis] if axis in (0, 1, 2) else 0.0


def _shift_limits(elem: ET.Element, delta: float) -> None:
    if delta:
        for tag in ("joint_lower", "joint_upper"):
            _set_text(elem, tag, str(_read_number(elem, tag) + delta))


def _matrix(xyz, rpy):
    """4x4 matrix of a URDF origin (radians)"""
    import numpy as np
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy), np.sin(rpy)
    matrix = np.eye(4)
    matrix[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                      [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                      [-sp, cp * sr, cp * cr]]
    matrix[:3, 3] = xyz
    return matrix


def _rpy(matrix) -> list[float]:
    """URDF roll, pitch, yaw of a rotation matrix"""
    horizontal = math.hypot(matrix[0][0], matrix[1][0])
    pitch = math.atan2(-matrix[2][0], horizontal)
    if horizontal > 1e-9:
        return [math.atan2(matrix[2][1], matrix[2][2]), pitch, math.atan2(matrix[1][0], matrix[0][0])]
    return [math.atan2(-matrix[1][2], matrix[1][1]), pitch, 0.0]


def _clean(values, digits: int = 9) -> list[float]:
    """Round away floating point noise"""
    return [round(float(v), digits) + 0.0 for v in values]


def _load_mesh(path: str):
    try:
        import trimesh
    except ImportError:
        raise ValueError("trimesh not installed: pip install trimesh")
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    try:
        mesh = trimesh.load(path, force="mesh")
    except Exception as e:  # trimesh raises many types
        raise ValueError(f"Could not read the mesh {path}: {e}")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"The mesh has no faces: {path}")
    return mesh


def _mirror_name(name: str, source_prefix: str, target_prefix: str) -> str | None:
    """'l_arm' → 'r_arm', also 'L_arm' → 'R_arm'. None when the prefix does not match."""
    for change in (str, str.upper, str.lower):
        if name.startswith(change(source_prefix)):
            return change(target_prefix) + name[len(source_prefix):]
    return None


# ── Assembler without a window ───────────────────────────────────────────────

def _run_headless(ops: list[dict]) -> tuple[list[dict], list[str]]:
    """Run operations of urdf_kitchen_headless.py → (results, warnings). Raises ValueError."""
    with tempfile.TemporaryDirectory(prefix="urdf_kitchen_") as work_dir:
        job, result, log = (os.path.join(work_dir, n) for n in ("job.json", "result.json", "log.txt"))
        with open(job, "w", encoding="utf-8") as f:
            json.dump({"ops": ops}, f)
        problem = None
        # stdout of this process belongs to the MCP connection: the child must not use it
        with open(log, "w", encoding="utf-8") as log_file:
            try:
                subprocess.run([sys.executable, HEADLESS_SCRIPT, job, result], stdin=subprocess.DEVNULL,
                               stdout=log_file, stderr=subprocess.STDOUT, timeout=HEADLESS_TIMEOUT_S,
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except subprocess.TimeoutExpired:
                problem = f"The Assembler did not finish within {HEADLESS_TIMEOUT_S} seconds"
        answer = None
        if problem is None:
            try:
                with open(result, encoding="utf-8") as f:
                    answer = json.load(f)
            except (OSError, ValueError):
                problem = "The Assembler stopped unexpectedly"
        if answer is None:
            with open(log, encoding="utf-8", errors="replace") as f:
                raise ValueError(f"{problem}. End of its log:\n{f.read()[-1500:]}")
    warnings = [f"{m['title']}: {m['text']}"[:2000] for m in answer["messages"] if m["level"] != "info"]
    if answer["status"] != "ok":
        raise ValueError("\n".join([f"{answer['failed_op']}: {answer['detail']}"] + warnings))
    return answer["results"], warnings


def _mujoco_source(path: str, work_dir: str) -> list[dict]:
    """Operations that prepare an MJCF file, or a project to be exported to MJCF first"""
    path = _abs(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")
    if ET.parse(path).getroot().tag == "project":
        return [{"op": "load", "path": path}, {"op": "export_mjcf", "output_dir": work_dir}]
    return []


# ── reading ──────────────────────────────────────────────────────────────────

def _collider_info(col: ET.Element, index: int) -> dict:
    data = col.find("data")
    return {
        "index": index,
        "type": col.findtext("type"),
        "enabled": col.findtext("enabled") == "True",
        "shape": data.findtext("type") if data is not None else None,
        "geometry": data.findtext("geometry") if data is not None else None,
        "mesh": col.findtext("mesh"),
        "mesh_scale": _read_vector(col, "mesh_scale", (1.0, 1.0, 1.0)),
        "position": _read_vector(col, "position"),
        "rotation_deg": _read_vector(col, "rotation"),
    }


def _parse_node(elem: ET.Element, project: Project) -> dict:
    """<node> element → structured dict (read-only view)."""

    def txt(tag):
        e = elem.find(tag)
        return e.text.strip() if (e is not None and e.text) else None

    node_type = _node_type(elem)
    if node_type in _CONSTRAINT_INPUTS:
        return {"name": txt("name"), "type": node_type, **_constraint_info(project, elem)}

    def origin_dict(tag):
        e = elem.find(tag)
        return None if e is None else {"xyz": _read_vector(e, "xyz"), "rpy": _read_vector(e, "rpy")}

    axis = _axis_id(elem)
    lower, upper = project.limits(elem)
    result: dict = {
        "name":             txt("name"),
        "type":             node_type,
        "stl_file":         txt("stl_file"),
        "mass_kg":          _read_number(elem, "mass"),
        "volume_m3":        _read_number(elem, "volume"),
        "rotation_axis":    _AXIS_NAME.get(axis, str(axis)),
        "axis_reversed":    txt("axis_reversed") == "True",
        "is_free_joint":    txt("is_free_joint") == "True" or axis == 4,
        "joint_lower_deg":  round(math.degrees(_read_number(elem, "joint_lower") - _joint_offset(elem)), 4) + 0.0,
        "joint_upper_deg":  round(math.degrees(_read_number(elem, "joint_upper") - _joint_offset(elem)), 4) + 0.0,
        "joint_effort_Nm":  _read_number(elem, "joint_effort"),
        "joint_velocity_rads": _read_number(elem, "joint_velocity"),
        "joint_damping":    _read_number(elem, "joint_damping"),
        "joint_stiffness":  _read_number(elem, "joint_stiffness"),
        "joint_kv":         _read_number(elem, "joint_kv"),
        "joint_margin":     _read_number(elem, "joint_margin"),
        "joint_armature":   _read_number(elem, "joint_armature"),
        "joint_frictionloss": _read_number(elem, "joint_frictionloss"),
        "backlash_preset":  int(_read_number(elem, "backlash_preset")),
        "body_angle_deg":   [round(math.degrees(v), 4) + 0.0 for v in _read_vector(elem, "body_angle")],
        "is_imu_site":      txt("is_imu_site") == "True",
        "is_camera_node":   txt("is_camera_node") == "True",
        "massless_decoration": txt("massless_decoration") == "True",
        "hide_mesh":        txt("hide_mesh") == "True",
        "color":            _read_vector(elem, "color", ()),
        "mesh_scale":       _read_vector(elem, "mesh_scale", (1.0, 1.0, 1.0)),
        "inertial_origin":  origin_dict("inertial_origin"),
        "visual_origin":    origin_dict("visual_origin"),
    }
    if axis == 5:
        result["slide_axis"] = _AXIS_NAME[int(_read_number(elem, "slide_axis"))]
        result["slide_lower_m"], result["slide_upper_m"] = lower, upper

    inertia = elem.find("inertia")
    if inertia is not None:
        result["inertia"] = {k: _read_number(inertia, k) for k in _INERTIA_KEYS}
    result["colliders"] = [_collider_info(c, i) for i, c in enumerate(elem.findall("colliders/collider"))]
    result["collider_count"] = len(result["colliders"])
    if result["stl_file"]:
        result["mesh_exists"] = os.path.exists(project.file(result["stl_file"]))
    return result


def _constraint_info(project: Project, elem: ET.Element) -> dict:
    name = elem.findtext("name")
    ends = {c["to_port"]: {"node": c["from"], "port": c["from_port"]}
            for c in project.connections if c["to"] == name}
    info = {port: ends.get(port) for port in _CONSTRAINT_INPUTS[_node_type(elem)]}
    if _node_type(elem) == "GearNode":
        info["gear_ratio"] = _read_number(elem, "gear_ratio", 1.0)
        offset = _read_number(elem, "gear_offset")
        follower = project.find(info["follower"]["node"]) if info["follower"] else None
        if follower is not None and _axis_id(follower) == 5:
            info["gear_offset_m"] = offset
        else:
            info["gear_offset_deg"] = round(math.degrees(offset), 6) + 0.0
    return info


def _constraint_problems(project: Project, elem: ET.Element) -> list[str]:
    """Why a gear or coincident constraint cannot work"""
    info = _constraint_info(project, elem)
    ports = _CONSTRAINT_INPUTS[_node_type(elem)]
    problems = [f"input '{port}' is not connected" for port in ports if info[port] is None]
    names = [info[port]["node"] for port in ports if info[port]]
    if len(names) == 2 and names[0] == names[1]:
        problems.append("both inputs are connected to the same node")
    if _node_type(elem) == "GearNode":
        for name in names:
            node = project.find(name)
            if node is not None and _axis_id(node) not in _MOVING_AXES:
                problems.append(f"'{name}' has no X/Y/Z/Slide joint")
        if info["gear_ratio"] == 0:
            problems.append("gear_ratio is 0")
    return problems


@tool
def list_projects(directory: str | None = None) -> dict:
    """
    指定ディレクトリのプロジェクトファイルを一覧表示する。
    省略時は urdf_kitchen ディレクトリと、その中の save フォルダ。

    Returns: {directories, count, projects: [{filename, filepath, robot_name, node_count, size_kb, modified}]}
    """
    directories = [_abs(directory)] if directory else [URDF_KITCHEN_DIR, os.path.join(URDF_KITCHEN_DIR, "save")]
    if directory and not os.path.isdir(directories[0]):
        raise FileNotFoundError(f"Directory not found: {directories[0]}")
    projects, unreadable, others = [], [], 0
    for path in [f for d in directories for f in sorted(glob.glob(os.path.join(glob.escape(d), "*.xml")))]:
        try:
            project = Project(path)
        except ET.ParseError as e:
            unreadable.append({"filepath": path, "error": str(e)})
            continue
        except ValueError:
            others += 1
            continue
        projects.append({
            "filename":   os.path.basename(path),
            "filepath":   path,
            "robot_name": project.root.findtext("robot_name") or "unknown",
            "node_count": len(project.nodes),
            "size_kb":    round(os.path.getsize(path) / 1024, 1),
            "modified":   datetime.datetime.fromtimestamp(os.path.getmtime(path)).isoformat(" ", "seconds"),
        })
    return {"directories": directories, "count": len(projects), "projects": projects,
            "other_xml_files": others, "unreadable": unreadable}


@tool
def get_robot_summary(filepath: str) -> dict:
    """
    ロボットの概要を返す。
    - リンク数・接続数・総質量・歯車と閉リンクの数
    - 関節タイプ分布（X回転/Y回転/Fixed/Slide 等）
    - IMU・カメラノード数

    Args:
        filepath: XMLプロジェクトファイルのパス
    """
    project = Project(filepath)
    root = project.root
    parts = [_parse_node(n, project) for n in project.parts]
    types = [_node_type(n) for n in project.nodes]
    axes: dict[str, int] = {}
    for n in parts:
        axes[n["rotation_axis"]] = axes.get(n["rotation_axis"], 0) + 1

    def settings(tag):
        elem = root.find(tag)
        return {ch.tag: ch.text for ch in elem} if elem is not None else {}

    return {
        "robot_name":         root.findtext("robot_name"),
        "base_link_height_m": _read_number(root, "base_link_height"),
        "total_links":        len(parts) + types.count("BaseLinkNode"),
        "total_connections":  len(project.connections),
        "total_mass_kg":      round(sum(n["mass_kg"] for n in parts if not n["massless_decoration"]), 4),
        "joint_type_distribution": axes,
        "passive_joints":     sum(1 for n in parts if n["is_free_joint"]),
        "gears":              types.count("GearNode"),
        "coincident_constraints": types.count("CoincidentNode"),
        "imu_sites":          sum(1 for n in parts if n["is_imu_site"]),
        "camera_nodes":       sum(1 for n in parts if n["is_camera_node"]),
        "default_joint_settings": settings("default_joint_settings"),
        "mjcf_defaults":      settings("mjcf_defaults"),
    }


@tool
def get_kinematic_tree(filepath: str) -> str:
    """
    ロボットのキネマティクスツリーをテキスト形式で返す（各リンクの質量と関節の軸付き）。

    Args:
        filepath: XMLプロジェクトファイルのパス
    """
    project = Project(filepath)
    children = project.children()
    names = [n.findtext("name") for n in project.nodes if not _is_constraint(n)]
    has_parent = {c["to"] for conns in children.values() for c in conns}
    lines, visited = [f"Robot: {project.root.findtext('robot_name')}"], set()

    def add(name, depth):
        elem = project.find(name)
        if elem is None or name in visited:
            lines.append("  " * depth + f"└─ {name}  ({'missing node' if elem is None else 'already shown above'})")
            return
        visited.add(name)
        axis = _axis_id(elem)
        joint = f", {_AXIS_NAME.get(axis, axis)}" if axis in _MOVING_AXES and depth else ""
        lines.append("  " * depth + ("└─ " if depth else "") + f"{name}  ({_read_number(elem, 'mass'):.4f} kg{joint})")
        for c in children.get(name, []):
            add(c["to"], depth + 1)

    for name in names:
        if name not in has_parent:
            add(name, 0)
    for name in names:  # Only loops are left
        if name not in visited:
            add(name, 0)
    for elem in project.nodes:
        if _is_constraint(elem):
            info = _constraint_info(project, elem)
            ends = " → ".join(info[p]["node"] if info[p] else "(not connected)"
                              for p in _CONSTRAINT_INPUTS[_node_type(elem)])
            lines.append(f"[{_node_type(elem)[:-4]}] {elem.findtext('name')}: {ends}")
    return "\n".join(lines)


@tool
def list_nodes(filepath: str) -> dict:
    """
    プロジェクト内の全ノード一覧（名前・タイプ・質量・関節タイプ）を返す。

    Args:
        filepath: XMLプロジェクトファイルのパス
    """
    project = Project(filepath)
    nodes = [_parse_node(n, project) for n in project.nodes]
    keys = ("name", "type", "mass_kg", "rotation_axis", "stl_file")
    return {
        "robot_name": project.root.findtext("robot_name"),
        "count": len(nodes),
        "nodes": [{k: n[k] for k in keys if k in n} for n in nodes],
    }


@tool
def get_node_details(filepath: str, node_name: str) -> dict:
    """
    特定ノードの詳細情報（質量・慣性テンソル・関節パラメータ・コライダー・接続点・親子関係）を返す。

    Args:
        filepath:  XMLプロジェクトファイルのパス
        node_name: ノード名（例: "c_arm_upper_r"）
    """
    project = Project(filepath)
    elem = project.node(node_name)
    conns = project.connections
    result = _parse_node(elem, project)
    result["parent_nodes"] = [c["from"] for c in conns if c["to"] == node_name]
    result["child_nodes"] = [c["to"] for c in conns if c["from"] == node_name]
    result["connection_points"] = [{
        "port": f"out_{i}",
        "name": p.findtext("name"),
        "xyz": _read_vector(p, "xyz"),
        "rpy_deg": [round(math.degrees(v), 4) + 0.0 for v in _read_vector(p, "rpy")],
        "angle_deg": [round(math.degrees(v), 4) + 0.0 for v in _read_vector(p, "angle")],
        "connected_to": [f"{c['to']}[{c['to_port']}]" for c in conns
                         if c["from"] == node_name and c["from_port"] == f"out_{i}"],
    } for i, p in enumerate(elem.findall("points/point"), 1)]
    return result


@tool
def list_meshes(filepath: str) -> dict:
    """
    プロジェクトで参照されるメッシュ・XMLファイルを一覧し、存在確認を行う。

    Args:
        filepath: XMLプロジェクトファイルのパス
    """
    project = Project(filepath)
    meshes = []
    for n in project.nodes:
        refs = [(n.findtext("stl_file"), "visual"), (n.findtext("xml_file"), "parts_xml")]
        refs += [(m.text, "collider") for m in n.findall("colliders/collider/mesh")]
        for ref, kind in refs:
            if not ref:
                continue
            path = project.file(ref)
            exists = os.path.exists(path)
            meshes.append({
                "node":          n.findtext("name"),
                "kind":          kind,
                "relative_path": ref,
                "exists":        exists,
                "size_kb": round(os.path.getsize(path) / 1024, 1) if exists else None,
            })
    missing = [m for m in meshes if not m["exists"]]
    return {
        "robot_name":      project.root.findtext("robot_name"),
        "total_refs":      len(meshes),
        "missing_count":   len(missing),
        "missing":         missing,
        "meshes":          meshes,
    }


def _inertia_problem(inertia: dict) -> str | None:
    """Why no real body can have this inertia tensor, or None"""
    import numpy as np
    i = inertia
    a, b, c = np.linalg.eigvalsh([[i["ixx"], i["ixy"], i["ixz"]], [i["ixy"], i["iyy"], i["iyz"]],
                                  [i["ixz"], i["iyz"], i["izz"]]])
    if a <= 0:
        return f"not positive definite (principal moments {a:.3g}, {b:.3g}, {c:.3g})"
    if a + b < c * (1 - 1e-6):
        return f"principal moments {a:.3g} + {b:.3g} < {c:.3g}: no real body has this inertia"
    return None


@tool
def check_project_issues(filepath: str) -> dict:
    """
    プロジェクトの潜在的な問題を検出する。
    - ゼロ質量・ゼロ慣性テンソル・物理的にありえない慣性（非装飾リンク）
    - 存在しないメッシュファイル
    - 未接続ノード・base_link から届かないノード・親が複数あるノード
    - 存在しないポートやノードへの接続、名前の重複
    - 関節限界の反転（lower > upper）
    - 歯車・Coincident の接続不足や、関節のない部品への接続
    質量0の固定部品（見た目だけの部品など）は問題とせず、massless_fixed_parts に名前だけ返す。

    Args:
        filepath: XMLプロジェクトファイルのパス
    """
    project = Project(filepath)
    conns = project.connections
    issues: list[dict] = []
    massless_fixed = []

    def add(node, issue, detail):
        issues.append({"node": node, "issue": issue, "detail": detail})

    names = [n.findtext("name") for n in project.nodes]
    for name in sorted({n for n in names if names.count(n) > 1}):
        add(name, "duplicate_name", f"{names.count(name)} nodes have this name")

    for c in conns:
        label = f"{c['from']}[{c['from_port']}] → {c['to']}[{c['to_port']}]"
        absent = [n for n in (c["from"], c["to"]) if n not in names]
        if absent:
            add(absent[0], "connection_to_missing_node", label)
            continue
        try:
            project.point(c["from"], c["from_port"])
        except ValueError:
            add(c["from"], "invalid_port", label)
        if c["to_port"] not in _CONSTRAINT_INPUTS.get(_node_type(project.find(c["to"])), ("in",)):
            add(c["to"], "invalid_port", label)

    connected = {c["from"] for c in conns} | {c["to"] for c in conns}
    bases = [n.findtext("name") for n in project.nodes if _node_type(n) == "BaseLinkNode"]
    reachable = set(bases).union(*(project.descendants(b) for b in bases))
    for elem in project.nodes:
        name = elem.findtext("name")
        if _is_constraint(elem):
            for problem in _constraint_problems(project, elem):
                add(name, "constraint_not_working", problem)
            continue
        if _node_type(elem) == "BaseLinkNode":
            continue
        n = _parse_node(elem, project)
        if not n["massless_decoration"] and n["rotation_axis"] == "Fixed" and n["mass_kg"] == 0:
            massless_fixed.append(name)  # Harmless, and usual for imported visual parts
        elif not n["massless_decoration"]:
            if n["mass_kg"] == 0:
                add(name, "zero_mass", "mass=0 on active link")
            inertia = n.get("inertia")
            if inertia and all(v == 0 for v in inertia.values()):
                add(name, "zero_inertia", "all inertia components = 0")
            elif inertia and (problem := _inertia_problem(inertia)):
                add(name, "impossible_inertia", problem)
        if n["stl_file"] and not n["mesh_exists"]:
            add(name, "missing_mesh", n["stl_file"])
        for c in n["colliders"]:
            if c["mesh"] and not os.path.exists(project.file(c["mesh"])):
                add(name, "missing_collider_mesh", c["mesh"])
        if name not in connected:
            add(name, "disconnected", "not connected to any other node")
        elif name not in reachable:
            add(name, "unreachable", "no path from base_link, so it is not exported")
        if any(any(_read_vector(p, "rpy")) for p in elem.findall("points/point")):
            add(name, "point_rpy_not_exported", "a connection point has rpy: the exporters use only its angle")
        parents = [c["from"] for c in conns if c["to"] == name]
        if len(parents) > 1:
            add(name, "multiple_parents", f"connected to {parents}")
        lower, upper = project.limits(elem)
        if _axis_id(elem) in _MOVING_AXES and lower > upper:
            unit = "m" if _axis_id(elem) == 5 else "rad"
            add(name, "inverted_joint_limits", f"lower={lower:g} {unit} > upper={upper:g} {unit}")

    return {
        "robot_name":  project.root.findtext("robot_name"),
        "status":      "OK" if not issues else "ISSUES_FOUND",
        "issue_count": len(issues),
        "issues":      issues,
        "massless_fixed_parts": massless_fixed,
    }


@tool
def compare_joint_params(filepath: str) -> dict:
    """
    全ジョイントの主要パラメータを比較しやすい表形式で返す。
    設定ミスや統一されていないパラメータを発見するのに有用。

    Args:
        filepath: XMLプロジェクトファイルのパス
    """
    project = Project(filepath)
    rows = []
    for node in (_parse_node(n, project) for n in project.parts):
        row = {
            "name":          node["name"],
            "axis":          node["rotation_axis"],
            "reversed":      node["axis_reversed"],
            "passive":       node["is_free_joint"],
            "mass_kg":       node["mass_kg"],
            "effort_Nm":     node["joint_effort_Nm"],
            "velocity_rads": node["joint_velocity_rads"],
            "damping":       node["joint_damping"],
            "stiffness":     node["joint_stiffness"],
            "kv":            node["joint_kv"],
            "armature":      node["joint_armature"],
            "frictionloss":  node["joint_frictionloss"],
        }
        if node["rotation_axis"] == "Slide":
            row.update(lower_m=node["slide_lower_m"], upper_m=node["slide_upper_m"])
        else:
            row.update(lower_deg=node["joint_lower_deg"], upper_deg=node["joint_upper_deg"])
        rows.append(row)
    return {"robot_name": project.root.findtext("robot_name"), "count": len(rows), "joints": rows}


@tool
def list_constraints(filepath: str) -> dict:
    """
    歯車（Gear）と閉リンク（Coincident）の一覧を返す。接続先・歯車の比率とオフセット・問題点が分かる。
    比率とオフセットは modify_node の gear_ratio / gear_offset_deg で変更できる。

    Args:
        filepath: XMLプロジェクトファイルのパス
    """
    project = Project(filepath)
    world = project.world_transforms()
    constraints = []
    for elem in project.nodes:
        if not _is_constraint(elem):
            continue
        info = {"name": elem.findtext("name"), "type": _node_type(elem)[:-4], **_constraint_info(project, elem),
                "problems": _constraint_problems(project, elem)}
        if _node_type(elem) == "CoincidentNode" and info["in_1"] and info["in_2"]:
            gap = _coincident_gap(project, world, info["in_1"], info["in_2"])
            info["gap_mm"] = gap
            if gap is not None and gap > 1:
                info["problems"].append(f"the two points are {gap} mm apart at the initial pose")
        constraints.append(info)
    return {"count": len(constraints), "constraints": constraints}


def _coincident_gap(project: Project, world: dict, *ends: dict) -> float | None:
    """Distance of the two points of a coincident constraint at the initial pose, in mm"""
    positions = []
    for end in ends:
        if end["node"] not in world:
            return None
        xyz = _read_vector(project.point(end["node"], end["port"]), "xyz")
        positions.append((world[end["node"]] @ [*xyz, 1.0])[:3])
    return round(math.dist(*positions) * 1000, 4)


# ── editing: nodes ───────────────────────────────────────────────────────────

# Writable fields: user-facing key → (xml tag, type)
_SCALAR_FIELDS: dict[str, tuple[str, type]] = {
    "mass_kg":             ("mass",               float),
    "volume_m3":           ("volume",             float),
    "joint_effort_Nm":     ("joint_effort",       float),
    "joint_velocity_rads": ("joint_velocity",     float),
    "joint_damping":       ("joint_damping",      float),
    "joint_stiffness":     ("joint_stiffness",    float),
    "joint_armature":      ("joint_armature",     float),
    "joint_frictionloss":  ("joint_frictionloss", float),
    "joint_kv":            ("joint_kv",           float),
    "joint_margin":        ("joint_margin",       float),
    "axis_reversed":       ("axis_reversed",      bool),
    "is_free_joint":       ("is_free_joint",      bool),
    "massless_decoration": ("massless_decoration", bool),
    "is_imu_site":         ("is_imu_site",        bool),
    "is_camera_node":      ("is_camera_node",     bool),
    "hide_mesh":           ("hide_mesh",          bool),
}
_LIMIT_FIELDS = ("joint_lower_deg", "joint_upper_deg", "slide_lower_m", "slide_upper_m")
_GEAR_FIELDS = ("gear_ratio", "gear_offset_deg", "gear_offset_m")
_NOT_NEGATIVE = ("mass_kg", "volume_m3", "joint_effort_Nm", "joint_velocity_rads", "joint_damping",
                 "joint_stiffness", "joint_armature", "joint_frictionloss", "joint_kv")


def _scalar_text(key: str, value) -> str:
    """Checked XML text for a field of _SCALAR_FIELDS"""
    if _SCALAR_FIELDS[key][1] is bool:
        return str(_boolean(value, key))
    number = _number(value, key)
    if key in _NOT_NEGATIVE and number < 0:
        raise ValueError(f"{key} must not be negative")
    return str(number)


def _set_axis(elem: ET.Element, axis_name) -> None:
    """Change the joint type. The angle limits keep their distance from the joint zero."""
    axis = _AXIS_INDEX.get(str(axis_name))
    if axis is None:
        raise ValueError(f"rotation_axis must be one of {list(_AXIS_INDEX)}")
    before = _joint_offset(elem)
    if axis == 4:  # The Assembler replaced the old type Free by this
        axis = 3
        _set_text(elem, "is_free_joint", "True")
    _set_text(elem, "rotation_axis", str(axis))
    _shift_limits(elem, _joint_offset(elem) - before)


def _set_limit(elem: ET.Element, key: str, value) -> None:
    number = _number(value, key)
    if key.endswith("_m"):
        _set_text(elem, key[:-2], str(number))
    else:
        _set_text(elem, key[:-4], str(math.radians(number) + _joint_offset(elem)))


def _set_field(project: Project, elem: ET.Element, key: str, value) -> None:
    """Change one parameter of a part. Raises ValueError, KeyError for an unknown key."""
    if key in _SCALAR_FIELDS:
        _set_text(elem, _SCALAR_FIELDS[key][0], _scalar_text(key, value))
    elif key in _LIMIT_FIELDS:
        _set_limit(elem, key, value)
    elif key == "rotation_axis":
        _set_axis(elem, value)
    elif key == "slide_axis":
        if value not in ("X", "Y", "Z"):
            raise ValueError("slide_axis must be X, Y or Z")
        _set_text(elem, "slide_axis", str(_AXIS_INDEX[value]))
    elif key == "body_angle_deg":
        project.set_body_angle(elem, [math.radians(v) for v in _vector(value, key)])
    elif key == "backlash_preset":
        number = _number(value, key)
        if number < 0 or number != int(number):
            raise ValueError("backlash_preset must be 0 (none) or the number of a preset")
        _set_text(elem, key, str(int(number)))
    elif key == "color":
        if isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value.strip()):
            value = [int(value.strip()[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        color = value.replace(",", " ").split() if isinstance(value, str) else value
        color = _vector(color, key, 4 if isinstance(color, (list, tuple)) and len(color) == 4 else 3)
        if any(not 0 <= v <= 1 for v in color):
            raise ValueError("color needs values from 0 to 1, or #rrggbb")
        _set_text(elem, "color", _join(color if len(color) == 4 else [*color, 1.0]))
    elif key == "mesh_scale":
        _set_text(elem, key, _join(_vector(value, key)))
    elif key == "stl_file":
        _set_text(elem, key, project.reference(str(value)))
    elif key == "inertia":
        if not isinstance(value, dict) or set(value) - set(_INERTIA_KEYS):
            raise ValueError(f"inertia must be an object with the keys {list(_INERTIA_KEYS)}")
        inertia = elem.find("inertia")
        if inertia is None:
            inertia = ET.SubElement(elem, "inertia")
            for k in _INERTIA_KEYS:
                _set_text(inertia, k, "0.0")
        for k, v in value.items():
            _set_text(inertia, k, str(_number(v, f"inertia.{k}")))
    elif key in ("inertial_origin", "visual_origin"):
        if not isinstance(value, dict) or set(value) - {"xyz", "rpy"}:
            raise ValueError(f"{key} must be an object with xyz and/or rpy")
        origin = elem.find(key)
        if origin is None:
            origin = ET.SubElement(elem, key)
            for k in ("xyz", "rpy"):
                _set_text(origin, k, "0.0 0.0 0.0")
        for k, v in value.items():
            _set_text(origin, k, _join(_vector(v, f"{key}.{k}")))
    else:
        raise KeyError(key)


def _set_gear_field(project: Project, elem: ET.Element, key: str, value) -> None:
    number = _number(value, key)
    if key == "gear_ratio":
        if number == 0:
            raise ValueError("gear_ratio must not be 0")
        _set_text(elem, "gear_ratio", str(number))
        return
    follower = _constraint_info(project, elem)["follower"]
    is_slide = follower is not None and _axis_id(project.node(follower["node"])) == 5
    if is_slide != (key == "gear_offset_m"):
        raise ValueError(f"Use {'gear_offset_m' if is_slide else 'gear_offset_deg'} for this follower")
    _set_text(elem, "gear_offset", str(number if is_slide else math.radians(number)))


def _flatten(elem: ET.Element) -> dict[str, str]:
    """{path: text} of all values below an element"""
    values, counts = {}, {}
    for child in elem:
        total = len(elem.findall(child.tag))
        counts[child.tag] = counts.get(child.tag, 0) + 1
        label = f"{child.tag}[{counts[child.tag] - 1}]" if total > 1 or child.tag in ("point", "collider") else child.tag
        if len(child):
            values.update({f"{label}.{k}": v for k, v in _flatten(child).items()})
        else:
            values[label] = (child.text or "").strip()
    return values


def _same_text(a: str | None, b: str | None, tolerance: float = 1e-9) -> bool:
    """Equal as text, or as lists of numbers"""
    if a == b:
        return True
    try:
        numbers_a, numbers_b = [float(v) for v in a.split()], [float(v) for v in b.split()]
    except (AttributeError, ValueError):
        return False
    return len(numbers_a) == len(numbers_b) and all(
        math.isclose(x, y, rel_tol=tolerance, abs_tol=tolerance) for x, y in zip(numbers_a, numbers_b))


def _changes(before: dict[str, str], after: dict[str, str]) -> dict[str, dict]:
    return {k: {"before": before.get(k), "after": after.get(k)}
            for k in [*before, *(k for k in after if k not in before)]
            if not _same_text(before.get(k), after.get(k))}


@tool
def modify_node(filepath: str, node_name: str, params: dict, output_path: str | None = None) -> dict:
    """
    特定ノードのパラメータを変更してXMLに書き戻す（自動バックアップあり）。
    値に1つでも誤りがあれば、何も変更しない。

    Args:
        filepath:  XMLプロジェクトファイルのパス
        node_name: 変更対象のノード名
        params:    変更するパラメータの辞書。指定可能なキー:
          スカラー値:
            mass_kg, volume_m3,
            joint_effort_Nm, joint_velocity_rads,
            joint_damping, joint_stiffness, joint_armature,
            joint_frictionloss, joint_kv, joint_margin,
            massless_decoration, is_imu_site, is_camera_node, hide_mesh, backlash_preset
          関節:
            rotation_axis: "X"|"Y"|"Z"|"Fixed"|"Slide"
            axis_reversed: 軸を逆向きにする
            is_free_joint: モーターのない受動関節にする（軸は rotation_axis で指定。Fixed ならボール関節）。
                           joint_stiffness が 0 でなければ、ばねとして働く
            joint_lower_deg, joint_upper_deg: 可動域 [deg]（関節のゼロ点から。画面の表示と同じ）
            slide_axis: "X"|"Y"|"Z", slide_lower_m, slide_upper_m: 直動関節
            body_angle_deg: [x, y, z] 初期姿勢の角度。可動域はゼロ点に対して保たれる
          見た目:
            color: [r, g, b] (0-1) または "#rrggbb", mesh_scale: [x, y, z], stl_file
          慣性テンソル (inertia サブキー):
            inertia: {ixx, ixy, ixz, iyy, iyz, izz}
          原点 (origin サブキー, rpy は rad):
            inertial_origin: {xyz: "x y z", rpy: "r p y"}
            visual_origin:   {xyz: "x y z", rpy: "r p y"}
          歯車ノードのみ:
            gear_ratio, gear_offset_deg（従動側が Slide なら gear_offset_m）
        output_path: 別名で保存する場合のパス（省略時は上書き）

    Returns:
        {status, saved_path, backup_path, node_name, changed: {field: {before, after}}}

    Example:
        modify_node("roid1.xml", "l_arm_upper",
                    {"mass_kg": 0.12, "joint_damping": 0.20,
                     "inertia": {"ixx": 0.0005, "iyy": 0.0006, "izz": 0.0004}})
    """
    project = Project(filepath)
    elem = project.node(node_name)
    before = _flatten(elem)
    is_constraint = _is_constraint(elem)
    if _node_type(elem) == "BaseLinkNode":
        raise ValueError("base_link has no parameters. Use update_project_settings for its height")

    unknown = []
    # The joint type and angle come first because the limits depend on them
    for key in sorted(params, key=lambda k: {"rotation_axis": 0, "body_angle_deg": 1}.get(k, 2)):
        if _node_type(elem) == "GearNode" and key in _GEAR_FIELDS:
            _set_gear_field(project, elem, key, params[key])
        elif is_constraint:
            unknown.append(key)
        else:
            try:
                _set_field(project, elem, key, params[key])
            except KeyError:
                unknown.append(key)
    if unknown:
        raise ValueError(f"Nothing was changed. Unknown parameters for this node: {unknown}")
    if not is_constraint and any(k in params for k in _LIMIT_FIELDS):
        lower, upper = project.limits(elem)
        if lower > upper:
            raise ValueError("Nothing was changed: the lower limit is above the upper limit")

    changed = _changes(before, _flatten(elem))
    if not changed:
        return {"status": "ok", "node_name": node_name, "changed": {}, "detail": "All values were already set"}
    return {"status": "ok", "node_name": node_name, **project.commit(output_path), "changed": changed}


@tool
def bulk_set_joint_param(
    filepath: str,
    param: str,
    value: float | bool,
    node_names: list[str] | None = None,
    axis_filter: str | None = None,
    output_path: str | None = None,
) -> dict:
    """
    複数ノードの同一関節パラメータを一括更新する（自動バックアップあり）。

    Args:
        filepath:    XMLプロジェクトファイルのパス
        param:       変更するパラメータ名（例: "joint_damping", "joint_upper_deg", "is_free_joint"）
        value:       設定する値
        node_names:  対象ノード名リスト。None なら全ての部品が対象
        axis_filter: 関節タイプで絞り込み (例: "X", "Z", "Fixed")。None なら全タイプ
        output_path: 別名で保存する場合のパス（省略時は上書き）

    Returns:
        {status, backup_path, updated_count, skipped_count, updated: [node_name, ...]}
    """
    allowed = [*_SCALAR_FIELDS, *_LIMIT_FIELDS]
    if param not in allowed:
        raise ValueError(f"param '{param}' is not writable. Choose from: {allowed}")
    if axis_filter is not None and axis_filter not in _AXIS_INDEX:
        raise ValueError(f"axis_filter must be one of {list(_AXIS_INDEX)}")
    project = Project(filepath)
    for name in node_names or []:
        project.node(name)

    updated, skipped, inverted = [], [], []
    for elem in project.parts:
        name = elem.findtext("name")
        if ((node_names is not None and name not in node_names)
                or (axis_filter is not None and _AXIS_NAME.get(_axis_id(elem)) != axis_filter)):
            skipped.append(name)
            continue
        _set_field(project, elem, param, value)
        lower, upper = project.limits(elem)
        if param in _LIMIT_FIELDS and lower > upper:
            inverted.append(name)
        updated.append(name)
    if inverted:
        raise ValueError(f"Nothing was changed: the lower limit would be above the upper limit for {inverted}")
    if not updated:
        raise ValueError("Nothing was changed: no part matches")
    return {
        "status":        "ok",
        "param":         param,
        "value":         value,
        **project.commit(output_path),
        "updated_count": len(updated),
        "skipped_count": len(skipped),
        "updated":       updated,
    }


# ── left/right symmetry ──────────────────────────────────────────────────────

_MIRROR_COPIED = ("mass", "volume", "joint_effort", "joint_velocity", "joint_damping", "joint_stiffness",
                  "joint_armature", "joint_frictionloss", "joint_kv", "joint_margin", "massless_decoration",
                  "hide_mesh")
_MOTOR_TAGS = ("joint_effort", "joint_velocity", "joint_damping", "joint_stiffness", "joint_armature",
               "joint_frictionloss", "joint_kv", "joint_margin")
_MIRROR_COMPUTED = ("rotation_axis", "joint_limits", "body_angle", "inertia", "inertial_origin")
_MIRROR_ON_REQUEST = ("color", "is_free_joint", "backlash_preset", "visual_origin", "colliders")


def _mirror_xyz(v):
    return [v[0], 0.0 - v[1], v[2]]


def _mirror_rpy(v):
    return [0.0 - v[0], v[1], 0.0 - v[2]]


def _joint_sign(source: ET.Element, target: ET.Element) -> int:
    """s in 'target position = s * source position' for a mirrored pose, like Build r_ from l_.
    Mirroring across the XZ plane flips rotations about X and Z, and slides along Y."""
    axis = _axis_id(source)
    flips = int(_read_number(source, "slide_axis")) == 1 if axis == 5 else axis in (0, 2)
    same = (source.findtext("axis_reversed") == "True") == (target.findtext("axis_reversed") == "True")
    return -1 if flips == same else 1


def _mirrored_limits(project: Project, source: ET.Element, target: ET.Element) -> tuple[float, float]:
    sign = _joint_sign(source, target)
    lower, upper = (sign * v + 0.0 for v in project.limits(source))
    return (lower, upper) if sign > 0 else (upper, lower)


def _mirrored_origin(elem: ET.Element, tag: str) -> dict:
    return {"xyz": _mirror_xyz(_read_vector(elem, f"{tag}/xyz")), "rpy": _mirror_rpy(_read_vector(elem, f"{tag}/rpy"))}


def _mirrored_inertia(elem: ET.Element) -> dict:
    inertia = elem.find("inertia")
    values = {k: _read_number(inertia, k) if inertia is not None else 0.0 for k in _INERTIA_KEYS}
    return {k: 0.0 - v if k in ("ixy", "iyz") else v for k, v in values.items()}


def _mirror_pairs(project: Project, source_prefix: str, target_prefix: str):
    """([(source, target)], [source without partner], [target without partner])"""
    if not source_prefix or source_prefix == target_prefix:
        raise ValueError("source_prefix and target_prefix must be different and not empty")
    pairs, no_target, no_source = [], [], []
    for elem in project.parts:
        name = elem.findtext("name")
        target_name = _mirror_name(name, source_prefix, target_prefix)
        if target_name is not None:
            target = project.find(target_name)
            if target is not None:
                pairs.append((elem, target))
            else:
                no_target.append(name)
            continue
        source_name = _mirror_name(name, target_prefix, source_prefix)
        if source_name is not None and project.find(source_name) is None:
            no_source.append(name)
    return pairs, no_target, no_source


def _different_motors(source: ET.Element, target: ET.Element) -> bool:
    """Only one side has a motor, e.g. both shoulders on one gear pair"""
    return (source.findtext("is_free_joint") == "True") != (target.findtext("is_free_joint") == "True")


def _geared_together(project: Project, a: str, b: str) -> bool:
    return any({c["from"] for c in project.connections if c["to"] == n.findtext("name")} == {a, b}
               for n in project.nodes if _node_type(n) == "GearNode")


def _symmetry_diffs(project: Project, source: ET.Element, target: ET.Element) -> dict:
    """{param: {source_val, expected_val, target_val}} where the target is not the mirror image"""
    diffs = {}

    def compare(label, source_value, expected, actual, rel_tol=1e-3, abs_tol=1e-9):
        pairs = list(zip(expected, actual)) if isinstance(expected, (list, tuple)) else [(expected, actual)]
        if any(a != b and (isinstance(a, str) or not math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol))
               for a, b in pairs):
            diffs[label] = {"source_val": source_value, "expected_val": expected, "target_val": actual}

    a, b = _parse_node(source, project), _parse_node(target, project)
    compare("rotation_axis", a["rotation_axis"], a["rotation_axis"], b["rotation_axis"])
    compare("mass_kg", a["mass_kg"], a["mass_kg"], b["mass_kg"])
    if not _different_motors(source, target):
        for key in ("joint_effort_Nm", "joint_velocity_rads", "joint_damping", "joint_stiffness", "joint_kv",
                    "joint_armature", "joint_frictionloss"):
            compare(key, a[key], a[key], b[key])
    elif not _geared_together(project, a["name"], b["name"]):
        compare("is_free_joint", str(a["is_free_joint"]), str(a["is_free_joint"]), str(b["is_free_joint"]))
    for key in ("massless_decoration", "hide_mesh"):
        compare(key, str(a[key]), str(a[key]), str(b[key]))
    if a["rotation_axis"] == b["rotation_axis"] and _axis_id(source) in _MOVING_AXES:
        slide = _axis_id(source) == 5
        show = (lambda v: [round(x, 6) + 0.0 for x in v]) if slide else (
            lambda v: [round(math.degrees(x), 4) + 0.0 for x in v])
        compare("joint_limits_m" if slide else "joint_limits_deg", show(project.limits(source)),
                show(_mirrored_limits(project, source, target)), show(project.limits(target)), 0, 0.01 if not slide else 1e-5)
    compare("body_angle_deg", a["body_angle_deg"], [v + 0.0 for v in _mirror_rpy(a["body_angle_deg"])],
            b["body_angle_deg"], 0, 0.01)
    expected = _mirrored_inertia(source)
    size = max(abs(v) for v in expected.values())
    inertia = b.get("inertia") or dict.fromkeys(_INERTIA_KEYS, 0.0)
    compare("inertia", a.get("inertia"), list(expected.values()), [inertia[k] for k in expected], 0, max(size * 0.01, 1e-12))
    compare("center_of_mass", _read_vector(source, "inertial_origin/xyz"), _mirrored_origin(source, "inertial_origin")["xyz"],
            _read_vector(target, "inertial_origin/xyz"), 0, 1e-4)
    return diffs


@tool
def mirror_node_params(
    filepath: str,
    source_prefix: str = "l_",
    target_prefix: str = "r_",
    params: list[str] | None = None,
    output_path: str | None = None,
) -> dict:
    """
    左右対称ノードのパラメータをミラーリングする（l_ → r_、L_ → R_ など）。XZ 平面に対する鏡像を計算する。
    - 可動域は、反対側で同じ姿勢になるように、軸の向きを考えて変換する（コピー先の axis_reversed は変えない）
    - 片側だけにモーターがある関節（is_free_joint が左右で違う）では、モーターの値をコピーしない
    - 重心の Y、慣性の ixy と iyz、初期姿勢の X と Z の符号を反転する
    メッシュ・接続点・存在しない部品も含めて右側を作り直す場合は build_right_from_left を使う。

    Args:
        filepath:       XMLプロジェクトファイルのパス
        source_prefix:  コピー元プレフィックス（デフォルト "l_"。"L_" にも一致する）
        target_prefix:  コピー先プレフィックス（デフォルト "r_"）
        params:         対象を限定するリスト。None なら色などを除く全て。
                        modify_node のキー、または joint_limits, body_angle, rotation_axis, inertia, inertial_origin。
                        指定した時だけ対象になるもの: color, is_free_joint, backlash_preset, visual_origin, colliders
        output_path:    別名で保存する場合のパス（省略時は上書き）

    Returns:
        {status, backup_path, mirrored: [{source, target, changed: [...]}], unmatched: [...]}
    """
    names = {"joint_lower_deg": "joint_limits", "joint_upper_deg": "joint_limits", "joint_lower": "joint_limits",
             "joint_upper": "joint_limits", "slide_lower_m": "joint_limits", "slide_upper_m": "joint_limits",
             "body_angle_deg": "body_angle", "axis_reversed": "rotation_axis", "slide_axis": "rotation_axis",
             **{k: v[0] for k, v in _SCALAR_FIELDS.items() if k != "axis_reversed"}}
    allowed = {*_MIRROR_COPIED, *_MIRROR_COMPUTED, *_MIRROR_ON_REQUEST}
    wanted = {*_MIRROR_COPIED, *_MIRROR_COMPUTED} if params is None else {names.get(p, p) for p in params}
    if wanted - allowed:
        raise ValueError(f"Cannot mirror {sorted(wanted - allowed)}. Choose from: {sorted(allowed)}")

    project = Project(filepath)
    pairs, unmatched, _ = _mirror_pairs(project, source_prefix, target_prefix)
    mirrored = []
    for source, target in pairs:
        before = _flatten(target)
        keep_motor = _different_motors(source, target) and "is_free_joint" not in wanted
        for tag in (*_MIRROR_COPIED, "color", "is_free_joint", "backlash_preset"):
            if tag in wanted and not (keep_motor and tag in _MOTOR_TAGS) and source.find(tag) is not None:
                _set_text(target, tag, source.findtext(tag))
        if "rotation_axis" in wanted:
            if _axis_id(source) != _axis_id(target):
                _set_axis(target, _AXIS_NAME[_axis_id(source)])
            if source.find("slide_axis") is not None:
                _set_text(target, "slide_axis", source.findtext("slide_axis"))
        if "body_angle" in wanted and source.find("body_angle") is not None:
            project.set_body_angle(target, _mirror_rpy(_read_vector(source, "body_angle")))
        if "joint_limits" in wanted and _axis_id(source) == _axis_id(target) and _axis_id(source) in _MOVING_AXES:
            lower, upper = _mirrored_limits(project, source, target)
            if _axis_id(source) == 5:
                _set_text(target, "slide_lower", str(lower))
                _set_text(target, "slide_upper", str(upper))
            else:
                offset = _joint_offset(target)
                _set_text(target, "joint_lower", str(lower + offset))
                _set_text(target, "joint_upper", str(upper + offset))
        if "inertia" in wanted and source.find("inertia") is not None:
            _set_field(project, target, "inertia", _mirrored_inertia(source))
        for tag in ("inertial_origin", "visual_origin"):
            if tag in wanted and source.find(tag) is not None:
                _set_field(project, target, tag, _mirrored_origin(source, tag))
        if "colliders" in wanted:
            _mirror_colliders(source, target)
        changed = _changes(before, _flatten(target))
        if changed:
            mirrored.append({"source": source.findtext("name"), "target": target.findtext("name"),
                             "changed": list(changed)})

    result = {
        "status":          "ok",
        "pair_count":      len(pairs),
        "mirrored_count":  len(mirrored),
        "unmatched_count": len(unmatched),
        "mirrored":        mirrored,
        "unmatched":       unmatched,
    }
    if mirrored:
        result.update(project.commit(output_path))
    else:
        result["detail"] = "Nothing to change"
    return result


def _mirror_colliders(source: ET.Element, target: ET.Element) -> None:
    old = target.find("colliders")
    if old is not None:
        target.remove(old)
    colliders = copy.deepcopy(source.find("colliders"))
    if colliders is None:
        return
    target.append(colliders)
    for col in colliders:
        _set_text(col, "position", _join(_mirror_xyz(_read_vector(col, "position"))))
        _set_text(col, "rotation", _join(_mirror_rpy(_read_vector(col, "rotation"))))
        if col.findtext("mesh"):
            _set_text(col, "mesh_scale", _join(_mirror_xyz(_read_vector(col, "mesh_scale", (1.0, 1.0, 1.0)))))


@tool
def find_mirror_candidates(filepath: str,
                           source_prefix: str = "l_",
                           target_prefix: str = "r_") -> dict:
    """
    ミラーリング可能な左右ペアを検索し、左右対称になっていないパラメータを報告する。
    mirror_node_params を実行する前の確認に使う。

    Args:
        filepath:       XMLプロジェクトファイルのパス
        source_prefix:  コピー元プレフィックス（デフォルト "l_"。"L_" にも一致する）
        target_prefix:  コピー先プレフィックス（デフォルト "r_"）

    Returns:
        {pairs: [{source, target, in_sync, param_diffs: {param: {source_val, expected_val, target_val}}}],
         unmatched_sources: [...]}
    """
    project = Project(filepath)
    found, unmatched, _ = _mirror_pairs(project, source_prefix, target_prefix)
    pairs = []
    for source, target in found:
        diffs = _symmetry_diffs(project, source, target)
        pairs.append({"source": source.findtext("name"), "target": target.findtext("name"),
                      "in_sync": not diffs, "param_diffs": diffs})
    return {
        "source_prefix":     source_prefix,
        "target_prefix":     target_prefix,
        "pair_count":        len(pairs),
        "in_sync_count":     sum(1 for p in pairs if p["in_sync"]),
        "out_of_sync_count": sum(1 for p in pairs if not p["in_sync"]),
        "unmatched_count":   len(unmatched),
        "pairs":             pairs,
        "unmatched_sources": unmatched,
    }


@tool
def check_symmetry(filepath: str, source_prefix: str = "l_", target_prefix: str = "r_",
                   tolerance_mm: float = 0.1) -> dict:
    """
    ロボット全体が左右対称かを調べる。パラメータ（可動域・質量・慣性など）に加えて、
    初期姿勢での関節の位置と向きも比べる。違いのある部品だけを返す。

    Args:
        filepath:       XMLプロジェクトファイルのパス
        source_prefix:  左側のプレフィックス（"l_" は "L_" にも一致する）
        target_prefix:  右側のプレフィックス
        tolerance_mm:   位置の許容差 [mm]

    Returns:
        {symmetric, pair_count, differences: [{source, target, position_error_mm, angle_error_deg, param_diffs}],
         missing_on_target_side, missing_on_source_side,
         same_value_joints:     左右に同じ値を入れると対称に動く関節,
         opposite_value_joints: 符号を逆にすると対称に動く関節}
    """
    import numpy as np
    project = Project(filepath)
    world = project.world_transforms()
    pairs, no_target, no_source = _mirror_pairs(project, source_prefix, target_prefix)
    flip = np.diag([1.0, -1.0, 1.0, 1.0])
    differences, same, opposite = [], [], []
    for source, target in pairs:
        a, b = source.findtext("name"), target.findtext("name")
        entry = {"param_diffs": _symmetry_diffs(project, source, target)}
        if a in world and b in world:
            error = np.linalg.inv(flip @ world[a] @ flip) @ world[b]
            distance = float(np.linalg.norm(error[:3, 3])) * 1000
            angle = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(error[:3, :3]) - 1) / 2))))
            if distance > tolerance_mm:
                entry["position_error_mm"] = round(distance, 4)
            if angle > 0.01:
                entry["angle_error_deg"] = round(angle, 4)
        elif (a in world) != (b in world):
            entry["detail"] = f"'{b if a in world else a}' is not reachable from base_link"
        if len(entry) > 1 or entry["param_diffs"]:
            differences.append({"source": a, "target": b, **entry})
        if _axis_id(source) in _MOVING_AXES and _axis_id(source) == _axis_id(target):
            (same if _joint_sign(source, target) > 0 else opposite).append(f"{a} / {b}")
    return {
        "symmetric": not (differences or no_target or no_source),
        "pair_count": len(pairs),
        "difference_count": len(differences),
        "differences": differences,
        "missing_on_target_side": no_target,
        "missing_on_source_side": no_source,
        "same_value_joints": same,
        "opposite_value_joints": opposite,
    }


@tool
def build_right_from_left(filepath: str, output_path: str | None = None,
                          add_missing: bool = True, overwrite_existing: bool = True) -> dict:
    """
    左側（l_ / L_）から右側（r_ / R_）を作る。Assembler の「Build r_ from l_」と同じ処理。自動バックアップあり。

    Args:
        filepath:           XMLプロジェクトファイルのパス
        output_path:        別名で保存する場合のパス（省略時は上書き）
        add_missing:        右側に足りない部品、歯車、Coincident を作って接続する
        overwrite_existing: 既存の右側の部品を、左側のミラーのパラメータとコライダーで上書きする。
                            メッシュ、関節の向き（Reverse）、どちら側にモーターがあるかは右側のまま残す

    Returns:
        {status, added, removed, needs_check, summary, saved_path, backup_path, warnings}
    """
    project = Project(filepath)
    missing = project.missing_files()
    if missing:  # The Assembler would drop these references when it saves
        raise ValueError(f"Nothing was changed: {len(missing)} mesh files are missing: {missing[:10]}")
    target = _abs(output_path) if output_path else project.path
    os.makedirs(os.path.dirname(target), exist_ok=True)
    temporary = f"{target}.{os.getpid()}.build.tmp"
    try:
        results, warnings = _run_headless([{"op": "load", "path": project.path}, {"op": "build_right", "add_missing": add_missing,
                                                                             "overwrite_existing": overwrite_existing},
                                           {"op": "save", "path": temporary}])
        return {"status": "ok", **results[1], **_replace_project(temporary, target), "warnings": warnings}
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


@tool
def sync_joints_to_defaults(
    filepath: str,
    only_nodes: list[str] | None = None,
    output_path: str | None = None,
) -> dict:
    """
    プロジェクトの default_joint_settings を全ての部品（または指定ノード）に適用する。

    個別に設定済みのノードを一括でデフォルトに戻したいときに使う。
    質量・慣性テンソル・関節タイプ・関節限界は変更しない。

    Args:
        filepath:    XMLプロジェクトファイルのパス
        only_nodes:  対象ノード名リスト。None なら全ての部品が対象
        output_path: 別名で保存する場合のパス（省略時は上書き）

    Returns:
        {status, backup_path, updated_count, defaults_applied}
    """
    project = Project(filepath)
    settings = project.root.find("default_joint_settings")
    if settings is None:
        raise ValueError("No default_joint_settings in project")
    for name in only_nodes or []:
        project.node(name)
    defaults = {tag: settings.findtext(key) for key, tag in _DEFAULT_SETTINGS.items() if settings.findtext(key)}
    updated = []
    for elem in project.parts:
        name = elem.findtext("name")
        if only_nodes is None or name in only_nodes:
            for tag, value in defaults.items():
                _set_text(elem, tag, value)
            updated.append(name)
    if not updated:
        raise ValueError("Nothing was changed: no part matches")
    return {"status": "ok", **project.commit(output_path), "defaults_applied": defaults,
            "updated_count": len(updated), "updated": updated}


# default_joint_settings key → node tag
_DEFAULT_SETTINGS = {
    "effort": "joint_effort", "velocity": "joint_velocity", "damping": "joint_damping",
    "stiffness_kp": "joint_stiffness", "armature": "joint_armature", "frictionloss": "joint_frictionloss",
    "damping_kv": "joint_kv", "margin": "joint_margin",
}


@tool
def export_joint_csv(filepath: str, output_path: str | None = None) -> dict:
    """
    全関節パラメータをCSVファイルにエクスポートする。

    Args:
        filepath:    XMLプロジェクトファイルのパス
        output_path: 出力CSVパス。None なら プロジェクトと同じディレクトリに自動命名

    Returns:
        {status, output_path, row_count, columns}
    """
    project = Project(filepath)
    columns = ["name", "rotation_axis", "axis_reversed", "is_free_joint", "mass_kg", "ixx", "iyy", "izz", "ixy", "ixz",
               "iyz", "joint_effort_Nm", "joint_velocity_rads", "joint_damping", "joint_stiffness", "joint_armature",
               "joint_frictionloss", "joint_kv", "joint_lower_deg", "joint_upper_deg", "slide_axis", "slide_lower_m",
               "slide_upper_m", "massless_decoration", "is_imu_site", "is_camera_node", "stl_file"]
    rows = []
    for elem in project.parts:
        node = _parse_node(elem, project)
        rows.append({**node, **(node.get("inertia") or dict.fromkeys(_INERTIA_KEYS, 0)), "stl_file": node["stl_file"] or ""})
    if output_path:
        output_path = _abs(output_path)
    else:
        robot = re.sub(r"[^\w\-]", "_", project.root.findtext("robot_name") or "robot")
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(project.dir, f"{robot}_joints_{timestamp}.csv")
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return {"status": "ok", "output_path": output_path, "row_count": len(rows), "columns": columns}


# ── editing: structure ───────────────────────────────────────────────────────

def _read_parts_xml_points(xml_path: str) -> list[dict]:
    """Parse parts XML → list of {name, xyz, angle}"""
    return [{"name": pt.get("name") or f"point_{i}",
             "xyz": _read_vector(pt, "point_xyz"), "angle": _read_vector(pt, "point_angle")}
            for i, pt in enumerate(ET.parse(xml_path).getroot().findall("point"), 1)]


@tool
def add_node(
    filepath: str,
    name: str,
    rotation_axis: str = "Z",
    stl_file: str | None = None,
    xml_file: str | None = None,
    pos_x: float = 0.0,
    pos_y: float = 0.0,
    output_path: str | None = None,
) -> dict:
    """
    新規部品をプロジェクト XML に追加する（自動バックアップあり）。続けて connect_nodes で親につなぐ。

    質量・慣性テンソルは後で compute_inertia_from_mesh または modify_node で設定する。
    関節パラメータはプロジェクトの default_joint_settings が自動適用される。

    Args:
        filepath:       XMLプロジェクトファイルのパス
        name:           新ノード名
        rotation_axis:  "X"|"Y"|"Z"|"Fixed"|"Slide"
        stl_file:       ビジュアルメッシュのパス（絶対パス、またはプロジェクトからの相対パス）
        xml_file:       PartsEditor出力XMLのパス。接続ポイントを読み込む
        pos_x, pos_y:   ノードグラフ上の表示位置
        output_path:    別名で保存する場合のパス（省略時は上書き）
    """
    project = Project(filepath)
    project.check_new_name(name)
    settings = project.root.find("default_joint_settings")
    defaults = {"effort": "10.0", "velocity": "3.0", "damping": "0.18", "stiffness_kp": "50.0", "damping_kv": "1.0",
                "margin": "0.0035", "armature": "0.01", "frictionloss": "0.005"}
    defaults.update({ch.tag: ch.text for ch in (settings if settings is not None else []) if ch.text})
    elem = ET.Element("node")
    for tag, value in [
        ("name", name), ("type", "insilico.nodes.FooNode"),
        ("pos_x", str(_number(pos_x, "pos_x"))), ("pos_y", str(_number(pos_y, "pos_y"))),
        ("mass", "0.0"), ("volume", "0.0"), ("color", "1.0 1.0 1.0 1.0"),
        ("rotation_axis", "2"), ("axis_reversed", "False"), ("is_free_joint", "False"),
        ("slide_axis", "0"), ("slide_lower", "-0.05"), ("slide_upper", "0.05"),
        ("joint_lower", str(-math.pi)), ("joint_upper", str(math.pi)),
        *((tag, defaults[key]) for key, tag in _DEFAULT_SETTINGS.items()),
        ("body_angle", "0.0 0.0 0.0"),
        ("is_mesh_reversed", "False"), ("massless_decoration", "False"),
        ("hide_mesh", "False"), ("is_imu_site", "False"), ("is_camera_node", "False"),
    ]:
        _set_text(elem, tag, value)
    _set_axis(elem, rotation_axis)
    _set_field(project, elem, "inertia", {})
    for tag in ("inertial_origin", "visual_origin"):
        _set_field(project, elem, tag, {})
    if stl_file:
        _set_field(project, elem, "stl_file", stl_file)
    project.add_node(elem)
    points = []
    if xml_file:
        _set_text(elem, "xml_file", project.reference(xml_file))
        points = _read_parts_xml_points(project.file(elem.findtext("xml_file")))
    for point in points:
        project.add_point(name, point["xyz"], angle=point["angle"], point_name=point["name"])
    return {
        "status":      "ok",
        "added_node":  name,
        "ports":       [f"out_{i + 1}" for i in range(len(points))],
        **project.commit(output_path),
        "tip":         "Connect it with connect_nodes, and set mass/inertia with compute_inertia_from_mesh",
    }


@tool
def delete_node(filepath: str, node_name: str, output_path: str | None = None) -> dict:
    """
    ノードとそのすべての接続を削除する（自動バックアップあり）。子の部品は残るが、親がなくなる。

    Args:
        filepath:    XMLプロジェクトファイルのパス
        node_name:   削除するノード名
        output_path: 別名で保存する場合のパス（省略時は上書き）
    """
    project = Project(filepath)
    elem = project.node(node_name)
    if _node_type(elem) == "BaseLinkNode":
        raise ValueError("base_link cannot be deleted")
    orphans = [c["to"] for c in project.children().get(node_name, [])]
    project.root.find("nodes").remove(elem)
    removed = project.remove_connections(lambda c: node_name in (c["from"], c["to"]))
    broken = [n.findtext("name") for n in project.nodes if _is_constraint(n)
              and n.findtext("name") in [c["to"] for c in removed]]
    return {
        "status":              "ok",
        "deleted_node":        node_name,
        "removed_connections": removed,
        "children_without_parent": orphans,
        "constraints_to_repair":   broken,
        **project.commit(output_path),
    }


def _port_alias(project: Project, node_name: str, port: str) -> str:
    """Accept the old spelling 'port_N' for 'out_N', and 'out' for the first port"""
    if _node_type(project.node(node_name)) == "BaseLinkNode":
        return "out" if port in ("out", "out_1", "port_1") else port
    return "out_1" if port == "out" else re.sub(r"^port_", "out_", port)


@tool
def connect_nodes(
    filepath: str,
    from_node: str,
    to_node: str,
    from_port: str | None = None,
    to_port: str = "in",
    output_path: str | None = None,
) -> dict:
    """
    2つのノードを接続する（自動バックアップあり）。子の関節は、親の接続点の位置に置かれる。

    Args:
        filepath:    XMLプロジェクトファイルのパス
        from_node:   接続元ノード名（親）
        to_node:     接続先ノード名（子）
        from_port:   接続元ポート名（base_link は "out"、他は "out_1", "out_2" ...）。
                     省略時は最初の空いているポート
        to_port:     接続先ポート名（部品は "in"、歯車は "driver"/"follower"、Coincident は "in_1"/"in_2"）
        output_path: 別名で保存する場合のパス（省略時は上書き）
    """
    project = Project(filepath)
    parent, child = project.node(from_node), project.node(to_node)
    if _node_type(child) == "BaseLinkNode" or _is_constraint(parent):
        raise ValueError(f"'{from_node}' cannot be the parent of '{to_node}'")
    inputs = _CONSTRAINT_INPUTS.get(_node_type(child), ("in",))
    if to_port not in inputs:
        raise ValueError(f"'{to_node}' has the inputs {list(inputs)}, not '{to_port}'")
    used = next((c for c in project.connections if c["to"] == to_node and c["to_port"] == to_port), None)
    if used:
        raise ValueError(f"'{to_node}' is already connected to '{used['from']}'. Use move_node or disconnect_nodes")
    if not _is_constraint(child) and from_node in {to_node} | project.descendants(to_node):
        raise ValueError(f"'{from_node}' is '{to_node}' or one of its children: this would make a loop")

    if from_port is None:
        busy = {c["from_port"] for c in project.connections if c["from"] == from_node}
        ports = ["out"] if _node_type(parent) == "BaseLinkNode" else [
            f"out_{i + 1}" for i in range(len(parent.findall("points/point")))]
        from_port = next((p for p in ports if p not in busy or p == "out"), None)
        if from_port is None:
            raise ValueError(f"'{from_node}' has no free port. Add one with set_connection_point")
    from_port = _port_alias(project, from_node, from_port)
    point = project.point(from_node, from_port)
    project.connect(from_node, from_port, to_node, to_port)
    if point is not None and not _is_constraint(child):
        # The Assembler keeps the angle of the point and of the child equal
        angle = _read_vector(child, "body_angle")
        project.set_body_angle(child, angle if any(angle) else _read_vector(point, "angle"))
    return {
        "status":     "ok",
        "connection": f"{from_node}[{from_port}] → {to_node}[{to_port}]",
        "position":   _read_vector(point, "xyz"),
        **project.commit(output_path),
    }


@tool
def disconnect_nodes(filepath: str, from_node: str, to_node: str, output_path: str | None = None) -> dict:
    """
    2つのノード間の接続をすべて削除する（自動バックアップあり）。

    Args:
        filepath:    XMLプロジェクトファイルのパス
        from_node:   接続元ノード名
        to_node:     接続先ノード名
        output_path: 別名で保存する場合のパス（省略時は上書き）
    """
    project = Project(filepath)
    removed = project.remove_connections(lambda c: c["from"] == from_node and c["to"] == to_node)
    if not removed:
        return {"status": "not_found", "removed_ports": [], "detail": f"'{from_node}' → '{to_node}' is not connected"}
    return {"status": "ok", "removed_ports": [c["from_port"] for c in removed], **project.commit(output_path)}


@tool
def set_connection_point(
    filepath: str,
    node_name: str,
    port: str | None = None,
    xyz: list[float] | None = None,
    angle_deg: list[float] | None = None,
    name: str | None = None,
    output_path: str | None = None,
) -> dict:
    """
    部品の接続点（子の関節が付く位置）を変更する。port を省略すると新しい接続点を追加する。
    つながっている子の部品は、その先も含めて一緒に動く。

    Args:
        filepath:    XMLプロジェクトファイルのパス
        node_name:   接続点を持つ部品（親）の名前
        port:        "out_1", "out_2" ...。省略時は追加
        xyz:         部品の座標系での位置 [m]
        angle_deg:   子の初期姿勢の角度 [x, y, z]（子の body_angle と連動する）
        name:        接続点の名前
        output_path: 別名で保存する場合のパス（省略時は上書き）
    """
    project = Project(filepath)
    added = port is None
    if added:
        port = project.add_point(node_name)
    port = _port_alias(project, node_name, port)
    point = project.point(node_name, port)
    if point is None:
        raise ValueError("The connection point of base_link is always the origin")
    before = {} if added else _flatten(point)
    if xyz is not None:
        _set_text(point, "xyz", _join(_vector(xyz, "xyz")))
    if name is not None:
        _set_text(point, "name", name)
    if angle_deg is not None:
        angle = [math.radians(v) for v in _vector(angle_deg, "angle_deg")]
        _set_text(point, "angle", _join(angle))
        for c in project.connections:
            if c["from"] == node_name and c["from_port"] == port and c["to_port"] == "in":
                project.set_body_angle(project.node(c["to"]), angle)
    changed = _changes(before, _flatten(point))
    if not changed:
        return {"status": "ok", "port": port, "changed": {}, "detail": "All values were already set"}
    return {"status": "ok", "node_name": node_name, "port": port, "added": added, "changed": changed,
            **project.commit(output_path)}


@tool
def move_node(
    filepath: str,
    node_name: str,
    new_parent: str,
    new_port: str | None = None,
    keep_world_position: bool = True,
    output_path: str | None = None,
) -> dict:
    """
    部品の親を付け替える（自動バックアップあり）。その先の部品も一緒に移動する。

    Args:
        filepath:    XMLプロジェクトファイルのパス
        node_name:   付け替える部品
        new_parent:  新しい親
        new_port:    新しい親の接続点。省略時は新しい接続点を作る
        keep_world_position: True なら、3D画面での位置と向きを変えない（接続点の位置を計算して書き換える）。
                     False なら、new_port の位置へ移る（new_port の省略時は、元の親での値をそのまま使う）
        output_path: 別名で保存する場合のパス（省略時は上書き）
    """
    project = Project(filepath)
    elem, parent = project.node(node_name), project.node(new_parent)
    if _node_type(elem) != "FooNode" or _is_constraint(parent):
        raise ValueError(f"'{node_name}' cannot be moved to '{new_parent}'")
    if new_parent in {node_name} | project.descendants(node_name):
        raise ValueError(f"'{new_parent}' is '{node_name}' or one of its children: this would make a loop")
    old = project.parent(node_name)
    to_base = _node_type(parent) == "BaseLinkNode"
    if new_port is not None:
        new_port = _port_alias(project, new_parent, new_port)
        project.point(new_parent, new_port)
        others = [c["to"] for c in project.connections
                  if c["from"] == new_parent and c["from_port"] == new_port and c["to"] != node_name]
        if others and not to_base and keep_world_position:
            raise ValueError(f"'{new_port}' is used by {others}. Omit new_port to add a new connection point")
    angle = _read_vector(elem, "body_angle")

    if keep_world_position:
        import numpy as np
        world = project.world_transforms()
        absent = [n for n in (node_name, new_parent) if n not in world]
        if absent:
            raise ValueError(f"The position of {absent} is unknown: not connected to base_link. "
                             "Use keep_world_position=false")
        local = np.linalg.inv(world[new_parent]) @ world[node_name]
        xyz = _clean(local[:3, 3])
        angle = _clean(_rpy(local), 12)  # The exporters use only the angle of a point, not its rpy
    elif new_port is None and old is not None and not to_base:
        xyz = _read_vector(project.point(old["from"], old["from_port"]), "xyz")
    else:
        xyz = None  # Use the port as it is

    if to_base:
        if keep_world_position and (any(abs(v) > 1e-9 for v in [*xyz, *angle])):
            raise ValueError(f"Parts on base_link are always at the origin, but '{node_name}' is at {xyz}. "
                             "Use keep_world_position=false, or connect it through another part")
        new_port = "out"
    elif new_port is None:
        new_port = project.add_point(new_parent, xyz or (0, 0, 0), angle, f"{node_name}_joint")
    elif xyz is not None:
        point = project.point(new_parent, new_port)
        _set_text(point, "xyz", _join(xyz))
        _set_text(point, "rpy", _join((0, 0, 0)))
    project.remove_connections(lambda c: c["to"] == node_name and c["to_port"] == "in")
    project.connect(new_parent, new_port, node_name, "in")
    project.set_body_angle(elem, angle)
    point = project.point(new_parent, new_port)
    return {
        "status":       "ok",
        "old_parent":   f"{old['from']}[{old['from_port']}]" if old else None,
        "new_parent":   f"{new_parent}[{new_port}]",
        "position_in_parent": _read_vector(point, "xyz"),
        "rotation_in_parent_deg": [round(math.degrees(v), 6) + 0.0 for v in _read_vector(elem, "body_angle")],
        **project.commit(output_path),
    }


@tool
def rename_node(filepath: str, old_name: str, new_name: str, output_path: str | None = None) -> dict:
    """
    ノード名を変更する（接続の参照も同時に更新する）。

    Args:
        filepath:    XMLプロジェクトファイルのパス
        old_name:    現在のノード名
        new_name:    新しいノード名
        output_path: 別名で保存する場合のパス（省略時は上書き）
    """
    project = Project(filepath)
    elem = project.node(old_name)
    if _node_type(elem) == "BaseLinkNode":
        raise ValueError("base_link cannot be renamed")
    project.check_new_name(new_name)
    _set_text(elem, "name", new_name)
    updated = 0
    for reference in (*project.root.findall("connections/connection/from_node"),
                      *project.root.findall("connections/connection/to_node")):
        if reference.text == old_name:
            reference.text = new_name
            updated += 1
    return {"status": "ok", "old_name": old_name, "new_name": new_name, "connections_updated": updated,
            **project.commit(output_path)}


@tool
def clone_node(
    filepath: str,
    source_name: str,
    new_name: str,
    pos_offset_x: float = 200.0,
    pos_offset_y: float = 0.0,
    output_path: str | None = None,
) -> dict:
    """
    既存ノードを深いコピーで複製する（接続はコピーしない）。

    物理パラメータをすべて引き継いだ新ノードを作成し、その後
    modify_node や connect_nodes で調整するワークフローに向いている。

    Args:
        filepath:      XMLプロジェクトファイルのパス
        source_name:   コピー元ノード名
        new_name:      新ノード名
        pos_offset_x:  グラフ上の X 位置オフセット
        pos_offset_y:  グラフ上の Y 位置オフセット
        output_path:   別名で保存する場合のパス（省略時は上書き）
    """
    project = Project(filepath)
    source = project.node(source_name)
    if _node_type(source) == "BaseLinkNode":
        raise ValueError("base_link cannot be cloned")
    project.check_new_name(new_name)
    elem = copy.deepcopy(source)
    _set_text(elem, "name", new_name)
    for tag, offset in (("pos_x", pos_offset_x), ("pos_y", pos_offset_y)):
        _set_text(elem, tag, str(_read_number(elem, tag) + _number(offset, tag)))
    project.add_node(elem)
    return {"status": "ok", "cloned_from": source_name, "new_node": new_name, **project.commit(output_path),
            "tip": "Use connect_nodes to wire the new node into the graph"}


# ── editing: gears and closed links ──────────────────────────────────────────

def _add_constraint(project: Project, node_type: str, name: str, near: str, **values) -> None:
    elem = ET.Element("node")
    anchor = project.node(near)
    for tag, value in (("name", name), ("type", f"insilico.nodes.{node_type}"),
                       ("pos_x", _read_number(anchor, "pos_x") + 250), ("pos_y", _read_number(anchor, "pos_y") + 80),
                       *values.items()):
        _set_text(elem, tag, str(value))
    project.add_node(elem)


def _free_name(project: Project, name: str) -> str:
    candidate, number = name, 2
    while project.find(candidate) is not None:
        candidate, number = f"{name}_{number}", number + 1
    return candidate


@tool
def add_gear(
    filepath: str,
    driver: str,
    follower: str,
    gear_ratio: float = 1.0,
    offset: float = 0.0,
    name: str | None = None,
    passive_follower: bool = False,
    output_path: str | None = None,
) -> dict:
    """
    2つの関節を歯車で連動させる（自動バックアップあり）。従動側 = offset + gear_ratio × 駆動側。
    比率とオフセットは後から modify_node で変更できる。

    Args:
        filepath:    XMLプロジェクトファイルのパス
        driver:      駆動側の部品名（その部品の関節が動かす側になる）
        follower:    従動側の部品名
        gear_ratio:  比率。負の値で逆回転。Slide が関係する場合は [m/rad] など
        offset:      駆動側が 0 の時の従動側の位置 [deg]（従動側が Slide なら [m]）
        name:        歯車ノードの名前（省略時は自動）
        passive_follower: True なら従動側をモーターなし（is_free_joint）、ばねなし（joint_stiffness = 0）にする
        output_path: 別名で保存する場合のパス（省略時は上書き）
    """
    project = Project(filepath)
    for part in (driver, follower):
        if _node_type(project.node(part)) != "FooNode" or _axis_id(project.node(part)) not in _MOVING_AXES:
            raise ValueError(f"'{part}' has no X/Y/Z/Slide joint")
    if driver == follower:
        raise ValueError("driver and follower are the same node")
    for elem in project.nodes:
        if _node_type(elem) == "GearNode":
            info = _constraint_info(project, elem)
            ends = [info[p]["node"] if info[p] else None for p in ("driver", "follower")]
            if set(ends) == {driver, follower} or ends[1] == follower:
                raise ValueError(f"'{elem.findtext('name')}' already links {ends[0]} → {ends[1]}. "
                                 "Change it with modify_node, or delete it first")
    if name is not None:
        project.check_new_name(name)
    name = name or _free_name(project, f"Gear_{driver}_{follower}")
    _add_constraint(project, "GearNode", name, driver, gear_ratio="1.0", gear_offset="0.0")
    for port, part in (("driver", driver), ("follower", follower)):
        project.connect(part, project.add_point(part, point_name=f"{name}_{port}"), name, port)
    gear, follower_elem = project.node(name), project.node(follower)
    _set_gear_field(project, gear, "gear_ratio", gear_ratio)
    _set_gear_field(project, gear, "gear_offset_m" if _axis_id(follower_elem) == 5 else "gear_offset_deg", offset)
    if passive_follower:
        _set_text(follower_elem, "is_free_joint", "True")
        _set_text(follower_elem, "joint_stiffness", "0.0")  # Would be a spring without the motor
    warnings = []
    if follower_elem.findtext("is_free_joint") != "True":
        warnings.append(f"'{follower}' also has its own motor, which can work against the gear. "
                        "Set is_free_joint to true if only the driver has a motor")
    return {"status": "ok", "name": name, **_constraint_info(project, gear), "warnings": warnings,
            **project.commit(output_path)}


@tool
def add_coincident(
    filepath: str,
    node_a: str,
    node_b: str,
    anchor_xyz: list[float] | None = None,
    port_a: str | None = None,
    port_b: str | None = None,
    name: str | None = None,
    output_path: str | None = None,
) -> dict:
    """
    2つの部品を1点で結び、閉リンク（四節リンクなど）を作る（自動バックアップあり）。MJCF の書き出しで有効。

    Args:
        filepath:    XMLプロジェクトファイルのパス
        node_a, node_b: 結ぶ部品
        anchor_xyz:  結ぶ点の位置 [m]（node_a の座標系）。node_b 側の点は初期姿勢から自動で計算する
        port_a, port_b: anchor_xyz の代わりに、既存の接続点（"out_2" など）を使う場合
        name:        ノードの名前（省略時は自動）
        output_path: 別名で保存する場合のパス（省略時は上書き）
    """
    import numpy as np
    project = Project(filepath)
    for part in (node_a, node_b):
        if _node_type(project.node(part)) != "FooNode":
            raise ValueError(f"'{part}' is not a part")
    if node_a == node_b:
        raise ValueError("node_a and node_b are the same node")
    if (anchor_xyz is None) == (port_a is None or port_b is None):
        raise ValueError("Give either anchor_xyz, or both port_a and port_b")
    if name is not None:
        project.check_new_name(name)
    name = name or _free_name(project, f"Coincident_{node_a}_{node_b}")
    world = project.world_transforms()
    absent = [n for n in (node_a, node_b) if n not in world]
    if absent:
        raise ValueError(f"{absent} is not connected to base_link")
    if anchor_xyz is not None:
        xyz_a = _vector(anchor_xyz, "anchor_xyz")
        xyz_b = _clean((np.linalg.inv(world[node_b]) @ world[node_a] @ [*xyz_a, 1.0])[:3])
        port_a = project.add_point(node_a, xyz_a, point_name=f"{name}_1")
        port_b = project.add_point(node_b, xyz_b, point_name=f"{name}_2")
    else:
        port_a, port_b = _port_alias(project, node_a, port_a), _port_alias(project, node_b, port_b)
    ends = ({"node": node_a, "port": port_a}, {"node": node_b, "port": port_b})
    gap = _coincident_gap(project, world, *ends)
    _add_constraint(project, "CoincidentNode", name, node_a)
    for port, end in zip(("in_1", "in_2"), ends):
        project.connect(end["node"], end["port"], name, port)
    warnings = [f"The two points are {gap} mm apart at the initial pose"] if gap > 1 else []
    return {"status": "ok", "name": name, "in_1": ends[0], "in_2": ends[1], "gap_mm": gap, "warnings": warnings,
            **project.commit(output_path)}


@tool
def update_project_settings(
    filepath: str,
    robot_name: str | None = None,
    base_link_height: float | None = None,
    default_joint_settings: dict | None = None,
    mjcf_defaults: dict | None = None,
    output_path: str | None = None,
) -> dict:
    """
    プロジェクト全体の設定を更新する（自動バックアップあり）。

    Args:
        filepath:               XMLプロジェクトファイルのパス
        robot_name:             新しいロボット名（None で変更なし）
        base_link_height:       MJCF出力用の基準高さ [m]
        default_joint_settings: 更新するキー: effort, velocity, damping,
                                stiffness_kp, margin, armature, frictionloss, damping_kv
        mjcf_defaults:          更新するキー: option_impratio, joint_damping,
                                geom_friction, geom_margin, geom_condim,
                                motor_ctrlrange, option_timestep, option_iterations,
                                mesh_simplify_threshold, mesh_max_faces
        output_path:            別名で保存する場合のパス（省略時は上書き）

    Returns:
        {status, backup_path, changed}
    """
    project = Project(filepath)
    root = project.root
    before = _flatten_settings(root)
    if robot_name is not None:
        if not robot_name.strip():
            raise ValueError("robot_name is empty")
        _set_text(root, "robot_name", robot_name.strip())
    if base_link_height is not None:
        _set_text(root, "base_link_height", str(_number(base_link_height, "base_link_height")))
    for section, values in (("default_joint_settings", default_joint_settings), ("mjcf_defaults", mjcf_defaults)):
        for key, value in (values or {}).items():
            elem = root.find(section)
            if elem is None:
                elem = ET.SubElement(root, section)
            known = _SETTING_KEYS[section] | {ch.tag for ch in elem}
            if key not in known:
                raise ValueError(f"Nothing was changed. Unknown key '{key}' in {section}. Keys: {sorted(known)}")
            if key != "option_integrator":
                _number(value, key)
            _set_text(elem, key, str(value))
    changed = _changes(before, _flatten_settings(root))
    if not changed:
        return {"status": "ok", "changed": {}, "detail": "All values were already set"}
    return {"status": "ok", **project.commit(output_path), "changed": changed}


_SETTING_KEYS = {
    "default_joint_settings": set(_DEFAULT_SETTINGS),
    "mjcf_defaults": {"option_impratio", "joint_damping", "geom_friction", "geom_margin", "geom_condim",
                      "motor_ctrlrange", "option_timestep", "option_iterations", "option_integrator",
                      "mesh_simplify_threshold", "mesh_max_faces"},
}


def _flatten_settings(root: ET.Element) -> dict[str, str]:
    """All project values except nodes, connections and the editor layout"""
    return {k: v for k, v in _flatten(root).items() if not k.startswith(("nodes", "connections", "node_grid"))}


# ── colliders ────────────────────────────────────────────────────────────────

_SHAPE_SIZES = {
    "box": ("size_x", "size_y", "size_z"),
    "sphere": ("radius",),
    "cylinder": ("radius", "length"),
    "capsule": ("radius", "length"),
}


def _set_geometry(col: ET.Element, shape: str, geometry: dict) -> None:
    if shape not in _SHAPE_SIZES:
        raise ValueError(f"shape must be one of {list(_SHAPE_SIZES)}")
    sizes = _SHAPE_SIZES[shape]
    if not isinstance(geometry, dict) or set(geometry) != set(sizes):
        raise ValueError(f"{shape} needs the sizes {list(sizes)} in meters")
    values = {k: _number(geometry[k], k) for k in sizes}
    if min(values.values()) <= 0:
        raise ValueError("Collider sizes must be positive")
    data = col.find("data")
    if data is None:
        data = ET.SubElement(col, "data")
    _set_text(col, "type", "primitive")
    _set_text(data, "type", shape)
    _set_text(data, "geometry", str(values))


def _add_collider(elem: ET.Element, shape: str, geometry: dict, position, rotation_deg) -> None:
    colliders = elem.find("colliders")
    if colliders is None:
        colliders = ET.SubElement(elem, "colliders")
    for col in list(colliders):
        if not col.findtext("type"):  # Placeholder of the Assembler for "not set"
            colliders.remove(col)
    col = ET.SubElement(colliders, "collider")
    _set_text(col, "type", "primitive")
    _set_text(col, "enabled", "True")
    _set_geometry(col, shape, geometry)
    _set_text(col, "position", _join(position))
    _set_text(col, "rotation", _join(rotation_deg))


@tool
def set_colliders(
    filepath: str,
    node_name: str,
    action: str,
    index: int | None = None,
    shape: str | None = None,
    geometry: dict | None = None,
    position: list[float] | None = None,
    rotation_deg: list[float] | None = None,
    mesh: str | None = None,
    mesh_scale: list[float] | None = None,
    output_path: str | None = None,
) -> dict:
    """
    コライダーを追加・変更・削除・有効化する（自動バックアップあり）。
    メッシュに合わせて自動で作る場合は fit_collider を使う。

    Args:
        filepath:     XMLプロジェクトファイルのパス
        node_name:    部品名
        action:       "add" | "update" | "remove" | "enable" | "disable"
        index:        対象の番号（get_collision_info の index）。remove/enable/disable は省略時に全て
        shape:        "box" | "sphere" | "cylinder" | "capsule" | "mesh"
        geometry:     box: {size_x, size_y, size_z} / sphere: {radius} / cylinder, capsule: {radius, length}（Z軸方向）[m]
        position:     位置 [x, y, z] [m]。部品のメッシュの原点（visual_origin の xyz）から測る
        rotation_deg: 角度 [x, y, z] [deg]
        mesh:         shape="mesh" の時のファイル。mesh_scale: [x, y, z]
        output_path:  別名で保存する場合のパス（省略時は上書き）
    """
    project = Project(filepath)
    elem = project.node(node_name)
    if _node_type(elem) != "FooNode":
        raise ValueError(f"'{node_name}' is not a part")
    existing = elem.findall("colliders/collider")
    if action not in ("add", "update", "remove", "enable", "disable"):
        raise ValueError("action must be add, update, remove, enable or disable")
    if action != "add":
        if index is None and action == "update":
            raise ValueError("update needs the index of the collider")
        if index is not None and not 0 <= index < len(existing):
            raise ValueError(f"'{node_name}' has {len(existing)} colliders (index from 0), not index {index}")
        if not existing:
            raise ValueError(f"'{node_name}' has no colliders")
    targets = existing if index is None else existing[index:index + 1]

    if action == "remove":
        for col in targets:
            elem.find("colliders").remove(col)
    elif action in ("enable", "disable"):
        for col in targets:
            _set_text(col, "enabled", str(action == "enable"))
    else:
        if action == "add":
            colliders = elem.find("colliders")
            if colliders is None:
                colliders = ET.SubElement(elem, "colliders")
            if shape is None or (shape == "mesh") != (mesh is not None):
                raise ValueError('add needs a shape and its geometry, or shape="mesh" and a mesh file')
            col = ET.SubElement(colliders, "collider")
            for tag, value in (("type", ""), ("enabled", "True"),
                               ("position", "0.0 0.0 0.0"), ("rotation", "0.0 0.0 0.0")):
                _set_text(col, tag, value)
        else:
            col = targets[0]
        if mesh is not None:
            _set_text(col, "type", "mesh")
            _set_text(col, "mesh", project.reference(mesh))
            if col.find("data") is not None:
                col.remove(col.find("data"))
        elif shape is not None or geometry is not None:
            _set_geometry(col, shape or col.findtext("data/type") or "", geometry or {})
            for tag in ("mesh", "mesh_scale"):
                if col.find(tag) is not None:
                    col.remove(col.find(tag))
        if mesh_scale is not None:
            if col.findtext("type") != "mesh":
                raise ValueError("mesh_scale is only for mesh colliders")
            _set_text(col, "mesh_scale", _join(_vector(mesh_scale, "mesh_scale")))
        if position is not None:
            _set_text(col, "position", _join(_vector(position, "position")))
        if rotation_deg is not None:
            _set_text(col, "rotation", _join(_vector(rotation_deg, "rotation_deg")))
    colliders = [_collider_info(c, i) for i, c in enumerate(elem.findall("colliders/collider"))]
    return {"status": "ok", "node_name": node_name, "colliders": colliders, **project.commit(output_path)}


def _fit_shape(vertices, shape: str, axis: str, scale: float) -> tuple[dict, list[float], list[float]]:
    """Smallest simple shape along the axes of the part around all vertices → (geometry, center, rotation_deg)"""
    import numpy as np
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    center, size = (low + high) / 2, high - low
    if shape == "box":
        geometry = {k: max(float(v) * scale, 1e-4) for k, v in zip(_SHAPE_SIZES["box"], size)}
        return geometry, _clean(center), [0.0, 0.0, 0.0]
    if shape == "sphere":
        return {"radius": float(np.linalg.norm(vertices - center, axis=1).max()) * scale}, _clean(center), [0.0, 0.0, 0.0]

    options = []
    for i, name in enumerate("XYZ"):
        if axis not in ("auto", name):
            continue
        others = [k for k in range(3) if k != i]
        radius = float(np.linalg.norm((vertices - center)[:, others], axis=1).max())
        length = float(size[i])
        volume = math.pi * radius ** 2 * length
        if shape == "capsule":  # The caps reach past the length: shorten it as far as all vertices allow
            distance = np.linalg.norm((vertices - center)[:, others], axis=1)
            along = np.abs((vertices - center)[:, i])
            length = max(0.0, 2 * float((along - np.sqrt(np.maximum(radius ** 2 - distance ** 2, 0))).max()))
            volume = math.pi * radius ** 2 * (length + radius * 4 / 3)
        rotation = {"X": [0.0, 90.0, 0.0], "Y": [90.0, 0.0, 0.0], "Z": [0.0, 0.0, 0.0]}[name]
        options.append((volume, {"radius": radius * scale, "length": max(length * scale, 1e-4)}, rotation))
    _, geometry, rotation = min(options, key=lambda o: o[0])
    return geometry, _clean(center), rotation


@tool
def fit_collider(
    filepath: str,
    node_names: list[str],
    shape: str = "box",
    axis: str = "auto",
    scale: float = 1.0,
    replace: bool = False,
    output_path: str | None = None,
) -> dict:
    """
    メッシュ全体を囲む単純な形のコライダーを自動で作る（自動バックアップあり）。

    Args:
        filepath:    XMLプロジェクトファイルのパス
        node_names:  部品名のリスト
        shape:       "box" | "sphere" | "cylinder" | "capsule"
        axis:        cylinder / capsule の方向 "X"|"Y"|"Z"。"auto" なら体積が最小になる向き
        scale:       大きさの倍率（0.9 なら少し小さくする）
        replace:     True なら既存のコライダーを置き換える。False なら追加する
        output_path: 別名で保存する場合のパス（省略時は上書き）
    """
    if shape not in _SHAPE_SIZES:
        raise ValueError(f"shape must be one of {list(_SHAPE_SIZES)}")
    if axis not in ("auto", "X", "Y", "Z"):
        raise ValueError("axis must be auto, X, Y or Z")
    if _number(scale, "scale") <= 0:
        raise ValueError("scale must be positive")
    if not node_names:
        raise ValueError("node_names is empty")
    project = Project(filepath)
    fitted = []
    for name in node_names:
        elem = project.node(name)
        geometry, center, rotation = _fit_shape(project.mesh(elem).vertices, shape, axis, scale)
        if replace and elem.find("colliders") is not None:
            elem.remove(elem.find("colliders"))
        # Collider positions are measured from the visual origin
        position = _clean(c - v for c, v in zip(center, _read_vector(elem, "visual_origin/xyz")))
        _add_collider(elem, shape, {k: round(v, 6) for k, v in geometry.items()}, position, rotation)
        infos = [_collider_info(c, i) for i, c in enumerate(elem.findall("colliders/collider"))]
        fitted.append({"node": name, **infos[-1], "collider_count": len(infos)})
    return {"status": "ok", "fitted": fitted, **project.commit(output_path)}


@tool
def get_collision_info(filepath: str, node_name: str | None = None) -> dict:
    """
    コライダー詳細情報を返す。node_name を指定すると1ノードのみ、
    None なら全ノードのコライダーサマリーを返す。

    Args:
        filepath:  XMLプロジェクトファイルのパス
        node_name: ノード名（None なら全ノード）
    """
    project = Project(filepath)
    results = []
    for elem in [project.node(node_name)] if node_name else project.parts:
        colliders = [_collider_info(c, i) for i, c in enumerate(elem.findall("colliders/collider"))]
        results.append({"node": elem.findtext("name"), "collider_count": len(colliders), "colliders": colliders})
    return {"robot_name": project.root.findtext("robot_name"), "queried_node": node_name, "nodes": results}


# ── mass and inertia ─────────────────────────────────────────────────────────

def _mass_properties(mesh, mass_kg: float | None, density_kg_m3: float | None) -> dict:
    """Uniform density properties. Falls back to the convex hull when the mesh is not closed."""
    used = "mesh"
    if not mesh.is_watertight or mesh.volume <= 0:
        mesh, used = mesh.convex_hull, "convex hull (the mesh is not closed)"
    volume = float(mesh.volume)
    if volume <= 0:
        raise ValueError("The mesh has no volume")
    mass = float(mass_kg) if mass_kg is not None else volume * float(density_kg_m3)
    tensor = mesh.moment_inertia * (mass / volume / mesh.density)
    return {
        "mass_kg": mass,
        "volume_m3": volume,
        "center_of_mass_xyz": _clean(mesh.center_mass),
        "inertia": {k: float(f"{tensor['xyz'.index(k[1])]['xyz'.index(k[2])]:.9g}") for k in _INERTIA_KEYS},
        "computed_from": used,
    }


@tool
def compute_inertia_from_mesh(
    filepath: str,
    node_names: list[str],
    mass_kg: float | None = None,
    density_kg_m3: float | None = None,
    output_path: str | None = None,
) -> dict:
    """
    部品のメッシュから重心と慣性テンソルを計算して設定する（密度は均一とする。自動バックアップあり）。
    メッシュの倍率・鏡像・取り付け位置（visual_origin）も反映する。
    メッシュが閉じていない場合は凸包で計算し、結果の computed_from に示す。

    Args:
        filepath:      XMLプロジェクトファイルのパス
        node_names:    部品名のリスト
        mass_kg:       質量 [kg]。省略時は今の質量を使う
        density_kg_m3: 密度 [kg/m³]。指定すると質量も体積から計算する（mass_kg とは同時に指定できない）
        output_path:   別名で保存する場合のパス（省略時は上書き）
    """
    if mass_kg is not None and density_kg_m3 is not None:
        raise ValueError("Give mass_kg or density_kg_m3, not both")
    for label, value in (("mass_kg", mass_kg), ("density_kg_m3", density_kg_m3)):
        if value is not None and _number(value, label) <= 0:
            raise ValueError(f"{label} must be positive")
    if not node_names:
        raise ValueError("node_names is empty")
    project = Project(filepath)
    computed = []
    for name in node_names:
        elem = project.node(name)
        mass = mass_kg if mass_kg is not None or density_kg_m3 is not None else _read_number(elem, "mass")
        if mass == 0:
            raise ValueError(f"The mass of '{name}' is 0. Give mass_kg or density_kg_m3")
        result = _mass_properties(project.mesh(elem), mass, density_kg_m3)
        before = _read_vector(elem, "inertial_origin/xyz"), _read_number(elem, "mass")
        _set_field(project, elem, "mass_kg", result["mass_kg"])
        _set_field(project, elem, "volume_m3", result["volume_m3"])
        _set_field(project, elem, "inertia", result["inertia"])
        _set_field(project, elem, "inertial_origin", {"xyz": result["center_of_mass_xyz"], "rpy": [0, 0, 0]})
        computed.append({"node": name, **result, "before": {"mass_kg": before[1], "center_of_mass_xyz": before[0]}})
    return {"status": "ok", "computed": computed, **project.commit(output_path)}


@tool
def calculate_mesh_properties(
    mesh_path: str,
    mass_kg: float | None = None,
    density_kg_m3: float | None = None,
) -> dict:
    """
    メッシュファイル (.stl/.dae/.obj) の物理プロパティを trimesh で計算する。
    プロジェクトの部品に設定する場合は compute_inertia_from_mesh が便利。

    mass_kg か density_kg_m3 のいずれかを指定すると慣性テンソルを計算できる。
    どちらも指定しない場合は volume と CoM のみ返す。

    Args:
        mesh_path:      メッシュファイルのパス (.stl / .dae / .obj)
        mass_kg:        質量 [kg]（指定すると慣性テンソルを計算）
        density_kg_m3:  密度 [kg/m³]（指定すると質量と慣性テンソルを計算）

    Returns:
        {volume_m3, center_of_mass_xyz, mass_kg, inertia, bounds, surface_area_m2}
        ※ inertia は modify_node の params["inertia"] にそのまま渡せる
    """
    path = _abs(mesh_path)
    mesh = _load_mesh(path)
    result = _mass_properties(mesh, mass_kg if mass_kg is not None or density_kg_m3 is not None else 1.0, density_kg_m3)
    if mass_kg is None and density_kg_m3 is None:
        del result["mass_kg"], result["inertia"]
    return {
        "status":          "ok",
        "mesh_path":       path,
        **result,
        "surface_area_m2": round(float(mesh.area), 6),
        "bounds":          {"min": _clean(mesh.bounds[0], 6), "max": _clean(mesh.bounds[1], 6)},
        "size_xyz":        _clean(mesh.extents, 6),
        "is_watertight":   bool(mesh.is_watertight),
        "face_count":      len(mesh.faces),
    }


@tool
def suggest_inertia(
    mass_kg: float,
    shape: str,
    dim_a: float = 0.0,
    dim_b: float = 0.0,
    dim_c: float = 0.0,
) -> dict:
    """
    形状と質量から慣性テンソルを計算して返す（modify_node の inertia 引数にそのまま使える）。

    Args:
        mass_kg: 質量 [kg]
        shape:   "box" | "cylinder" | "sphere"
        dim_a:   box→幅X[m] / cylinder→半径[m] / sphere→半径[m]
        dim_b:   box→奥行Y[m] / cylinder→高さ[m] / sphere→(不使用)
        dim_c:   box→高さZ[m] / (他は不使用)

    Returns:
        {shape, mass_kg, dims, inertia: {ixx,ixy,ixz,iyy,iyz,izz}, note}
        ※ inertia 値を modify_node の params["inertia"] にそのまま渡せる

    Examples:
        suggest_inertia(0.1, "box", 0.05, 0.08, 0.06)
        suggest_inertia(0.15, "cylinder", 0.03, 0.12)
        suggest_inertia(0.05, "sphere", 0.025)
    """
    m = float(mass_kg)
    inertia = {"ixy": 0.0, "ixz": 0.0, "iyz": 0.0}

    if shape == "box":
        w, d, h = float(dim_a), float(dim_b), float(dim_c)
        inertia["ixx"] = m / 12.0 * (d**2 + h**2)
        inertia["iyy"] = m / 12.0 * (w**2 + h**2)
        inertia["izz"] = m / 12.0 * (w**2 + d**2)
        dims = {"width_x": w, "depth_y": d, "height_z": h}

    elif shape == "cylinder":
        r, h = float(dim_a), float(dim_b)
        inertia["ixx"] = m / 12.0 * (3 * r**2 + h**2)
        inertia["iyy"] = inertia["ixx"]
        inertia["izz"] = m / 2.0 * r**2
        dims = {"radius": r, "height": h}

    elif shape == "sphere":
        r = float(dim_a)
        v = 2.0 / 5.0 * m * r**2
        inertia["ixx"] = inertia["iyy"] = inertia["izz"] = v
        dims = {"radius": r}

    else:
        raise ValueError("shape must be 'box', 'cylinder', or 'sphere'")

    # Round to 7 significant digits (URDF convention)
    inertia = {k: round(v, 9) for k, v in inertia.items()}

    return {
        "shape":    shape,
        "mass_kg":  m,
        "dims":     dims,
        "inertia":  inertia,
        "note":     "Pass inertia dict directly to modify_node params['inertia']",
    }


@tool
def read_parts_xml(xml_path: str) -> dict:
    """
    PartsEditor が出力した部品 XML を読み込み、接続ポイント・慣性情報を返す。

    これらの接続ポイント (point) が URDF エクスポート時の joint origin になる。

    Args:
        xml_path: PartsEditor 出力 XML ファイルのパス

    Returns:
        {link_name, center_of_mass, mass, volume, inertia, points, joint_axis}
    """
    p = os.path.abspath(os.path.expanduser(xml_path))
    if not os.path.exists(p):
        raise FileNotFoundError(f"File not found: {p}")

    root = ET.parse(p).getroot()
    link_e = root.find("link")

    result: dict = {"status": "ok", "file": p}
    if link_e is not None:
        result["link_name"] = link_e.get("name")
        inertial_e = link_e.find("inertial")
        if inertial_e is not None:
            result["mass"]   = float(inertial_e.findtext("mass") or 0)
            result["volume"] = float(inertial_e.findtext("volume") or 0)
            com_e = link_e.find("center_of_mass")
            result["center_of_mass"] = (com_e.text or "0 0 0").split() if com_e is not None else None
            inertia_e = inertial_e.find("inertia")
            if inertia_e is not None:
                result["inertia"] = {
                    k: float(inertia_e.get(k, 0))
                    for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
                }

    # Connection points
    result["points"] = []
    for i, pt in enumerate(root.findall("point")):
        xyz = (pt.findtext("point_xyz") or "0 0 0").split()
        ang = (pt.findtext("point_angle") or "0 0 0").split()
        result["points"].append({
            "index":    i,
            "name":     pt.get("name", f"point{i+1}"),
            "type":     pt.get("type", ""),
            "xyz":      [float(v) for v in xyz],
            "angle_rad":[float(v) for v in ang],
        })

    joint_e = root.find("joint")
    if joint_e is not None:
        axis_e = joint_e.find("axis")
        result["joint_axis"] = axis_e.get("xyz") if axis_e is not None else None

    result["point_count"] = len(result["points"])
    return result


@tool
def get_robot_metrics(filepath: str) -> dict:
    """
    ロボットの質量分布・近似 CoM・慣性サマリーを計算して返す。

    joint_origin が不明のため CoM は link の inertial_origin のみから近似する（参考値）。

    Args:
        filepath: XMLプロジェクトファイルのパス
    """
    project = Project(filepath)
    root = project.root
    nodes = [_parse_node(n, project) for n in project.parts]

    total_mass = 0.0
    mass_by_node: list[dict] = []
    total_ixx = total_iyy = total_izz = 0.0

    for n in nodes:
        if n["massless_decoration"]:
            continue
        m = n["mass_kg"]
        total_mass += m
        inertia = n.get("inertia", {})
        total_ixx += inertia.get("ixx", 0)
        total_iyy += inertia.get("iyy", 0)
        total_izz += inertia.get("izz", 0)
        mass_by_node.append({"name": n["name"], "mass_kg": m,
                              "fraction_%": 0.0})  # filled below

    for entry in mass_by_node:
        entry["fraction_%"] = round(entry["mass_kg"] / total_mass * 100, 1) if total_mass else 0

    # Simple body-part grouping by name prefix
    groups: dict[str, float] = {}
    for entry in mass_by_node:
        nm = entry["name"].lower()
        if nm.startswith(("l_", "r_")):
            prefix = nm[:2]
        elif nm.startswith("c_"):
            prefix = "c_"
        else:
            prefix = "other"
        groups[prefix] = groups.get(prefix, 0) + entry["mass_kg"]

    return {
        "robot_name":        root.findtext("robot_name"),
        "total_mass_kg":     round(total_mass, 4),
        "sum_ixx":           round(total_ixx, 6),
        "sum_iyy":           round(total_iyy, 6),
        "sum_izz":           round(total_izz, 6),
        "mass_by_group":     {k: round(v, 4) for k, v in sorted(groups.items())},
        "mass_by_node":      sorted(mass_by_node, key=lambda x: -x["mass_kg"]),
    }


# ── project files ────────────────────────────────────────────────────────────

@tool
def diff_projects(filepath_a: str, filepath_b: str, include_layout: bool = False, max_nodes: int = 100) -> dict:
    """
    2つのプロジェクトの違いを一覧にする。編集の前後や、バックアップとの比較に使う。

    Args:
        filepath_a, filepath_b: XMLプロジェクトファイル（.bak も可）のパス
        include_layout: True なら、ノードグラフ上の表示位置の違いも含める
        max_nodes:      違いの詳細を返す部品の最大数

    Returns:
        {identical, added_nodes, removed_nodes, changed_nodes: {name: {field: {before, after}}},
         added_connections, removed_connections, settings}
    """
    a, b = Project(filepath_a), Project(filepath_b)

    def values(project, elem):
        elem = copy.deepcopy(elem)
        ports = {c["from_port"] for c in project.connections if c["from"] == elem.findtext("name")}
        points = elem.find("points")
        for number, point in reversed(list(enumerate(points if points is not None else [], 1))):
            # The Assembler adds and drops unused default points by itself
            if (f"out_{number}" in ports or any(_read_vector(point, "xyz"))
                    or not re.fullmatch(r"point_\d+", point.findtext("name") or "")):
                break
            points.remove(point)
        if points is not None and not len(points):
            elem.remove(points)
        flat = _flatten(elem)
        if not include_layout:
            flat = {k: v for k, v in flat.items() if k not in ("pos_x", "pos_y")}
        for key in flat:  # The same file can be written differently from another directory
            if key in ("stl_file", "xml_file") or (key.startswith("colliders") and key.endswith(".mesh")):
                flat[key] = project.file(flat[key])
        return flat

    nodes_a, nodes_b = ({n.findtext("name"): values(p, n) for n in p.nodes} for p in (a, b))
    changed = {name: _changes(nodes_a[name], nodes_b[name]) for name in nodes_a if name in nodes_b}
    changed = {name: diff for name, diff in changed.items() if diff}
    links_a, links_b = ([f"{c['from']}[{c['from_port']}] → {c['to']}[{c['to_port']}]" for c in p.connections]
                        for p in (a, b))
    settings = _changes(_flatten_settings(a.root), _flatten_settings(b.root))
    result = {
        "added_nodes": [n for n in nodes_b if n not in nodes_a],
        "removed_nodes": [n for n in nodes_a if n not in nodes_b],
        "changed_node_count": len(changed),
        "changed_nodes": dict(list(changed.items())[:max_nodes]),
        "added_connections": [c for c in links_b if c not in links_a],
        "removed_connections": [c for c in links_a if c not in links_b],
        "settings": settings,
    }
    return {"identical": not any(result.values()), **result}


def _backups(path: str) -> list[str]:
    """Backups of a project, newest first"""
    pattern = re.compile(re.escape(os.path.basename(path)) + r"\.(\d{8}_\d{6}(_\d{6})?)\.bak")
    directory = os.path.dirname(path)
    names = os.listdir(directory) if os.path.isdir(directory) else []
    found = [(m[1], os.path.join(directory, n)) for n in names if (m := pattern.fullmatch(n))]
    return [p for _, p in sorted(found, reverse=True)]


@tool
def list_backups(filepath: str) -> dict:
    """
    MCP の編集時に作られた自動バックアップの一覧を、新しい順に返す。
    内容の違いは diff_projects、復元は restore_backup で行う。

    Args:
        filepath: XMLプロジェクトファイルのパス
    """
    backups = _backups(_abs(filepath))
    return {"filepath": _abs(filepath), "count": len(backups), "backups": [
        {"backup_path": p, "created": os.path.basename(p)[len(os.path.basename(_abs(filepath))) + 1:-4],
         "size_kb": round(os.path.getsize(p) / 1024, 1)} for p in backups]}


@tool
def restore_backup(filepath: str, backup_path: str | None = None) -> dict:
    """
    プロジェクトをバックアップの状態に戻す。今の状態も先にバックアップするので、やり直せる。

    Args:
        filepath:    XMLプロジェクトファイルのパス
        backup_path: 戻すバックアップ（list_backups の backup_path）。省略時は最新
    """
    path = _abs(filepath)
    backups = _backups(path)
    if not backups:
        raise FileNotFoundError(f"No backups of {path}")
    chosen = _abs(backup_path) if backup_path else backups[0]
    if chosen not in backups:
        raise ValueError(f"Not a backup of this project: {chosen}")
    Project(chosen)  # Must be readable
    temporary = f"{path}.{os.getpid()}.tmp"
    try:
        shutil.copyfile(chosen, temporary)
        return {"status": "ok", "restored_from": chosen, **_replace_project(temporary, path)}
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


@tool
def import_model(source_path: str, output_path: str, overwrite: bool = False) -> dict:
    """
    URDF / xacro / SDF / SRDF / MJCF を取り込み、プロジェクトファイルを作る。
    Assembler の「Import MODEL」と同じ処理。

    Args:
        source_path: 取り込むファイル
        output_path: 作成するプロジェクトファイル（.xml）
        overwrite:   True なら既存のファイルを置き換える（バックアップあり）
    """
    source, target = _abs(source_path), _abs(output_path)
    if not os.path.isfile(source):
        raise FileNotFoundError(f"File not found: {source}")
    if os.path.splitext(source)[1].lower() not in (".urdf", ".xacro", ".sdf", ".srdf", ".xml", ".mjcf", ".zip"):
        raise ValueError("Supported files: .urdf .xacro .sdf .srdf, and .xml .mjcf for MJCF")
    if source.lower().endswith(".zip"):
        raise ValueError("Extract the zip file first: the project refers to its mesh files")
    if source == target:
        raise ValueError("output_path must be different from source_path")
    if os.path.exists(target) and not overwrite:
        raise ValueError(f"The file already exists: {target}. Use overwrite=true to replace it")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    temporary = f"{target}.{os.getpid()}.import.tmp"
    try:
        results, warnings = _run_headless([{"op": "import", "path": source}, {"op": "save", "path": temporary}])
        return {"status": "ok", **results[0], **_replace_project(temporary, target), "warnings": warnings}
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


# ── export ───────────────────────────────────────────────────────────────────

def _export(filepath: str, output_dir: str, operation: dict) -> tuple[dict, dict]:
    """Export with the Assembler → (result of the operation, common part of the answer)"""
    project = Project(filepath)
    output_dir = _abs(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    results, warnings = _run_headless([{"op": "load", "path": project.path},
                                       {**operation, "output_dir": output_dir}])
    missing = project.missing_files()
    if missing:
        warnings.append(f"{len(missing)} mesh files are missing from the export: {missing[:10]}")
    result = results[1]
    return result, {"output_directory": result["directory"], "file_count": result["files"], "warnings": warnings}


def _count_files(*path: str) -> int:
    directory = os.path.join(*path)
    return len(os.listdir(directory)) if os.path.isdir(directory) else 0


@tool
def export_urdf(filepath: str, output_dir: str, mesh_format: str = ".stl", standardize_names: bool = False) -> dict:
    """
    プロジェクトを URDF にエクスポートする。Assembler の「Export URDF」と同じ結果になる。
    同じ名前の出力先がある場合は上書きする。

    出力構造:
        {output_dir}/{robot_name}_description/
            urdf/{robot_name}.urdf
            meshes/

    Args:
        filepath:    XMLプロジェクトファイルのパス
        output_dir:  出力先ディレクトリ
        mesh_format: ".stl" (デフォルト) または ".dae"
        standardize_names: True ならリンク名と関節名を標準名に変換する（Robot Label Bridge）

    Returns:
        {status, urdf_path, mesh_count, output_directory, warnings}
    """
    if mesh_format not in (".stl", ".dae"):
        raise ValueError("mesh_format must be .stl or .dae")
    result, common = _export(filepath, output_dir, {
        "op": "export_urdf", "mesh_format": mesh_format, "standardize_names": standardize_names})
    absent = sorted({os.path.basename(m.get("filename")) for m in ET.parse(result["path"]).getroot().iter("mesh")
                     if not os.path.exists(os.path.join(result["directory"], "meshes", os.path.basename(m.get("filename"))))})
    if absent:
        common["warnings"].append(f"The URDF refers to {len(absent)} mesh files that were not exported "
                                  f"(parts with Hide Mesh, or missing meshes): {absent[:10]}")
    return {"status": "ok", "urdf_path": result["path"], "mesh_count": _count_files(result["directory"], "meshes"), **common}


@tool
def export_mjcf(
    filepath: str,
    output_dir: str,
    base_link_height: float | None = None,
    fix_base_to_ground: bool = False,
    mesh_max_faces: int | None = None,
    simplify_meshes: bool = True,
    standardize_names: bool = False,
) -> dict:
    """
    プロジェクトを MuJoCo MJCF にエクスポートする。Assembler の「Export MJCF」と同じ結果になる。
    歯車・閉リンク（Coincident）・逆向きの軸・バックラッシュも書き出す。同じ名前の出力先がある場合は上書きする。
    書き出した後は check_mjcf と simulate_mjcf で確認できる。

    出力構造:
        {output_dir}/{robot_name}_mjcf/
            {robot_name}_mjcf.xml  ← MJCF 本体
            assets/                ← メッシュ

    Args:
        filepath:           XMLプロジェクトファイルのパス
        output_dir:         出力先ディレクトリ
        base_link_height:   ルートボディの z 初期位置 [m]。None でプロジェクト設定値を使用
        fix_base_to_ground: True でルートを地面に固定（freejoint を付けない）
        mesh_max_faces:     この面数を超えるメッシュは除く。None でプロジェクト設定値を使用
        simplify_meshes:    False なら、面数の多いメッシュも簡略化しない
        standardize_names:  True ならリンク名と関節名を標準名に変換する（Robot Label Bridge）

    Returns:
        {status, mjcf_path, mesh_count, actuator_count, skipped_gears, output_directory, warnings}
    """
    result, common = _export(filepath, output_dir, {
        "op": "export_mjcf", "base_link_height": base_link_height, "fix_base_to_ground": fix_base_to_ground,
        "mesh_max_faces": mesh_max_faces, "simplify": simplify_meshes, "standardize_names": standardize_names})
    actuators = ET.parse(result["path"]).getroot().findall("actuator/*")
    return {"status": "ok", "mjcf_path": result["path"], "mesh_count": _count_files(result["directory"], "assets"),
            "actuator_count": len(actuators), "skipped_gears": result["skipped_gears"], **common}


@tool
def export_unity(filepath: str, output_dir: str) -> dict:
    """
    プロジェクトを Unity 用の URDF にエクスポートする。Assembler の「Export for Unity」と同じ結果になる。
    同じ名前の出力先がある場合は上書きする。

    Args:
        filepath:   XMLプロジェクトファイルのパス
        output_dir: 出力先ディレクトリ。中に {robot_name}_unity_description/ を作る
    """
    result, common = _export(filepath, output_dir, {"op": "export_unity"})
    return {"status": "ok", "urdf_path": result["path"], "mesh_count": _count_files(result["directory"], "meshes"), **common}


# ── verification ─────────────────────────────────────────────────────────────

@tool
def render_robot(
    filepath: str,
    views: list[str] | None = None,
    joint_positions: dict[str, float] | None = None,
    highlight: list[str] | None = None,
    focus: list[str] | None = None,
    show_colliders: bool = False,
    hide_meshes: bool = False,
    size: int = 800,
    save_dir: str | None = None,
):
    """
    ロボットの3D画像を返す。組み立ての結果、部品の位置、関節の動く向き、コライダーの大きさを目で確認できる。
    プロジェクトは変更しない。座標は X が前、Y が左、Z が上。

    Args:
        filepath:        XMLプロジェクトファイルのパス
        views:           "iso"（斜め前）| "front" | "back" | "left" | "right" | "top" | "bottom" のリスト（最大4つ）
        joint_positions: 関節の位置 {部品名: 角度[deg]}（Slide は [m]）。歯車の相手も一緒に動く
        highlight:       オレンジ色で強調する部品名のリスト
        focus:           画面いっぱいに映す部品名のリスト（省略時は全体）
        show_colliders:  True ならコライダーも表示する
        hide_meshes:     True ならメッシュを隠す（コライダーだけを見る時に使う）
        size:            画像の一辺の画素数（200〜1600）
        save_dir:        画像ファイルも保存する場合のフォルダ
    """
    project = Project(filepath)
    views = views or ["iso"]
    if len(views) > 4:
        raise ValueError("At most 4 views at a time")
    if not 200 <= size <= 1600:
        raise ValueError("size must be from 200 to 1600")
    for name in [*(joint_positions or {}), *(highlight or []), *(focus or [])]:
        project.node(name)
    with tempfile.TemporaryDirectory(prefix="urdf_kitchen_") as work_dir:
        results, warnings = _run_headless([{"op": "load", "path": project.path}, {
            "op": "render", "output_prefix": os.path.join(work_dir, "view"), "views": views, "width": size,
            "height": size, "joint_positions": joint_positions, "highlight": highlight or [], "focus": focus or [],
            "show_colliders": show_colliders or hide_meshes, "hide_mesh": hide_meshes}])
        images, saved = [], []
        for path in results[1]["pictures"]:
            with open(path, "rb") as f:
                images.append(Image(data=f.read(), format="png"))
            if save_dir:
                os.makedirs(_abs(save_dir), exist_ok=True)
                name = os.path.splitext(os.path.basename(project.path))[0]
                saved.append(shutil.copyfile(path, os.path.join(_abs(save_dir), f"{name}_{os.path.basename(path)[5:]}")))
    missing = project.missing_files()
    if missing:
        warnings.append(f"{len(missing)} mesh files are missing from the picture: {missing[:10]}")
    info = {"status": "ok", "views": views, "size_of_shown_parts_m": results[1]["size_m"],
            "saved_files": saved, "warnings": warnings}
    return [json.dumps(info, ensure_ascii=False), *images]


@tool
def check_mjcf(filepath: str, sweep_joints: bool = False) -> dict:
    """
    MJCF を MuJoCo で読み込み、構造と自己衝突を調べる。プロジェクトファイルを渡すと、一時的に書き出して調べる。
    MuJoCo が必要（pip install mujoco）。

    Args:
        filepath:     MJCF ファイル、またはプロジェクトファイルのパス
        sweep_joints: True なら各関節を1つずつ可動域いっぱいに動かし、自己衝突が起きる角度も調べる

    Returns:
        {bodies, joints, motors, gears, closed_loops, total_mass_kg, center_of_mass, lowest_point_z_m,
         self_collisions_at_rest, joint_list, sweep}
        ※ 角度は deg、Slide は m。親子や同じ親で固定された部品どうしの接触は、MuJoCo の仕様で対象外
    """
    with tempfile.TemporaryDirectory(prefix="urdf_kitchen_") as work_dir:
        ops = _mujoco_source(filepath, work_dir)
        check = {"op": "check_mjcf", "path": None if ops else _abs(filepath), "sweep_joints": sweep_joints}
        results, warnings = _run_headless([*ops, check])
    return {"status": "ok", **results[-1], "warnings": warnings}


@tool
def simulate_mjcf(
    filepath: str,
    targets: dict[str, float] | None = None,
    duration_s: float = 2.0,
    gravity: bool = False,
    hold_base: bool = True,
) -> dict:
    """
    MuJoCo でモーターを動かし、目標に届くか、発散しないか、歯車が追従するか、可動域を超えないかを調べる。
    プロジェクトファイルを渡すと、一時的に書き出して調べる。MuJoCo が必要（pip install mujoco）。

    Args:
        filepath:   MJCF ファイル、またはプロジェクトファイルのパス
        targets:    モーターの目標 {関節名または部品名: 角度[deg]}（Slide は [m]）。省略時は全て 0
        duration_s: シミュレーションの時間 [s]（最大 60）
        gravity:    True なら重力をかける
        hold_base:  True なら胴体を空中に固定する。立てるかを調べる時は gravity=True, hold_base=False
                    （足元に床を置き、胴体の傾きと高さの変化を base で返す）

    Returns:
        {stable, base, targets: [{joint, target, reached, error}], moved_joints, gear_errors, exceeded_limits,
         self_collisions_at_end}
    """
    if not 0 < _number(duration_s, "duration_s") <= 60:
        raise ValueError("duration_s must be above 0 and at most 60")
    with tempfile.TemporaryDirectory(prefix="urdf_kitchen_") as work_dir:
        ops = _mujoco_source(filepath, work_dir)
        results, warnings = _run_headless([*ops, {
            "op": "simulate_mjcf", "path": None if ops else _abs(filepath), "targets": targets or {},
            "duration": duration_s, "gravity": gravity, "hold_base": hold_base}])
    return {"status": "ok", **results[-1], "warnings": warnings}


if __name__ == "__main__":
    mcp.run()
