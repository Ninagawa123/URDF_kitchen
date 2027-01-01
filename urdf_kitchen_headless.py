#!/usr/bin/env python3
"""
File Name: urdf_kitchen_headless.py
Description: Runs the Assembler without a window, for urdf_kitchen_mcp.py.

Every operation uses the same code as the buttons of the Assembler, so the results are
the same as working on the screen. Called in its own process:

    python urdf_kitchen_headless.py job.json result.json

job.json:    {"ops": [{"op": "load", "path": "robot.xml"}, {"op": "export_mjcf", ...}]}
result.json: {"status": "ok", "results": [...], "messages": [...]}

The operations are the op_* functions below. They run in order and stop at the first error.
"""

import contextlib
import json
import math
import os
import sys
import time
import traceback
import xml.etree.ElementTree as ET

APP_DIR = os.path.dirname(os.path.abspath(__file__))

VIEW_DIRECTIONS = {  # name: (camera direction, view up)
    "front": ((1, 0, 0), (0, 0, 1)),
    "back": ((-1, 0, 0), (0, 0, 1)),
    "left": ((0, 1, 0), (0, 0, 1)),
    "right": ((0, -1, 0), (0, 0, 1)),
    "top": ((0, 0, 1), (1, 0, 0)),
    "bottom": ((0, 0, -1), (1, 0, 0)),
    "iso": ((1, 0.8, 0.6), (0, 0, 1)),
}


class JobError(Exception):
    """An operation failed for a reason the caller can understand"""


class Session:
    """The Assembler without a window. Dialogs are answered automatically and recorded."""

    def __init__(self):
        self.messages = []       # Texts of all message boxes
        self.directory = ''      # Answer to directory dialogs ('' = cancel)
        self.open_file = ''      # Answer to open file dialogs
        self.dialog_values = {}  # Values for the export settings dialogs
        self.mjcf_path = None    # Last exported MJCF, used when an operation gets no path
        self._graph = None

    @property
    def graph(self):
        if self._graph is None:
            self._graph = self._create_graph()
        return self._graph

    def _create_graph(self):
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'
        os.chdir(APP_DIR)  # The Assembler looks for ./model_source
        from PySide6 import QtWidgets
        self.QtWidgets = QtWidgets
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
        self._replace_dialogs(QtWidgets)
        import urdf_kitchen_Assembler as assembler
        self.assembler = assembler
        viewer = assembler.STLViewerWidget()
        graph = assembler.CustomNodeGraph(viewer)
        viewer.graph = graph
        graph.setup_custom_view()
        graph.create_base_link()
        return graph

    def _replace_dialogs(self, QtWidgets):
        box = QtWidgets.QMessageBox

        def record(level, title, text):
            self.messages.append({"level": level, "title": str(title), "text": str(text)})

        def static_box(level):
            def show(parent=None, title='', text='', *args, **kwargs):
                record(level, title, text)
                if title == "High Face Count Detected" and not self.dialog_values.get('simplify', True):
                    return box.No
                return box.Yes
            return staticmethod(show)

        for name, level in (('information', 'info'), ('question', 'question'),
                            ('warning', 'warning'), ('critical', 'error')):
            setattr(box, name, static_box(level))

        def exec_box(message_box):
            if message_box.windowTitle() == "Auto-resolve Missing Files":
                return box.Cancel  # Files with the same name can belong to another robot
            level = {box.Warning: 'warning', box.Critical: 'error'}.get(message_box.icon(), 'info')
            record(level, message_box.windowTitle(),
                   '\n'.join(t for t in (message_box.text(), message_box.informativeText()) if t))
            return box.Yes if message_box.standardButtons() & box.Yes else box.Ok

        def exec_dialog(dialog):
            self._fill_dialog(dialog)
            return QtWidgets.QDialog.Accepted

        box.exec = box.exec_ = exec_box
        QtWidgets.QDialog.exec = QtWidgets.QDialog.exec_ = exec_dialog
        files = QtWidgets.QFileDialog
        files.getExistingDirectory = staticmethod(lambda *a, **k: self.directory)
        files.getOpenFileName = staticmethod(lambda *a, **k: (self.open_file, ''))
        files.getSaveFileName = staticmethod(lambda *a, **k: ('', ''))

    def _fill_dialog(self, dialog):
        """Enter dialog_values into the settings dialogs of the exporters"""
        values = self.dialog_values
        if dialog.windowTitle() == "MJCF Export - Settings":
            if values.get('base_link_height') is not None:
                dialog.findChildren(self.QtWidgets.QLineEdit)[1].setText(repr(float(values['base_link_height'])))
        for check_box in dialog.findChildren(self.QtWidgets.QCheckBox):
            if check_box.text() == "Fix Base to Ground":
                check_box.setChecked(bool(values.get('fix_base_to_ground')))
            elif check_box.text().startswith("Standardize link and joint names") and check_box.isEnabled():
                check_box.setChecked(bool(values.get('standardize_names')))
        for radio in dialog.findChildren(self.QtWidgets.QRadioButton):
            if values.get('mesh_format') and radio.text().startswith(values['mesh_format']):
                radio.setChecked(True)

    def node(self, name):
        node = self.graph.get_node_by_name(name)
        if node is None:
            raise JobError(f"Node '{name}' not found")
        return node

    def errors_since(self, index):
        return [m['text'] for m in self.messages[index:] if m['level'] == 'error']


# ── project operations ───────────────────────────────────────────────────────

def op_load(session, path):
    """Load a project like the Load Project button"""
    graph = session.graph
    root = ET.parse(path).getroot()
    if root.tag != 'project':
        raise JobError(f"Not a URDF Kitchen project: {path}")
    expected = [name for name in (n.findtext('name') for n in root.findall('nodes/node')) if name]
    session.open_file = path
    first_message = len(session.messages)
    session.assembler.load_project(graph)
    session.app.processEvents()
    loaded = {node.name() for node in graph.all_nodes()}
    missing = [name for name in expected if name not in loaded]
    if missing:
        raise JobError(f"Could not load {len(missing)} nodes: {missing[:10]} {session.errors_since(first_message)}")
    return {"robot_name": graph.robot_name, "node_count": len(loaded)}


def op_import(session, path):
    """Import a URDF/xacro/SDF/SRDF or MJCF file like the Import MODEL button"""
    import urdf_kitchen_Importer as importer
    graph = session.graph
    session.open_file = path
    first_message = len(session.messages)
    is_mjcf = os.path.splitext(path)[1].lower() in ('.xml', '.mjcf', '.zip')
    succeeded = (importer.import_mjcf if is_mjcf else importer.import_urdf)(graph)
    session.app.processEvents()
    node_count = len(graph.all_nodes())
    if succeeded is False or node_count <= 1:
        raise JobError(f"Import failed: {session.errors_since(first_message) or 'no parts were created'}")
    return {"robot_name": graph.robot_name, "node_count": node_count, "format": "MJCF" if is_mjcf else "URDF"}


def op_save(session, path):
    """Save the project. The file appears only when it was written completely."""
    temporary = f"{path}.{os.getpid()}.tmp"
    first_message = len(session.messages)
    try:
        if not session.graph.save_project(temporary):
            raise JobError(f"Save failed: {session.errors_since(first_message)}")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return {"path": path}


def op_build_right(session, add_missing=True, overwrite_existing=True):
    """Run Build r_ from l_. The arguments are the check boxes of its dialog."""
    graph = session.graph
    before = {node.name() for node in graph.all_nodes()}
    first_message = len(session.messages)
    graph.build_r_from_l(add_missing=add_missing, overwrite_existing=overwrite_existing)
    errors = session.errors_since(first_message)
    if errors:
        raise JobError('\n'.join(errors))
    after = {node.name() for node in graph.all_nodes()}
    summary = [m for m in session.messages[first_message:] if m['title'] == "Build r_ from l_"]
    return {
        "added": sorted(after - before),
        "removed": sorted(before - after),
        "needs_check": any(m['level'] == 'warning' for m in summary),
        "summary": '\n'.join(m['text'] for m in summary),
    }


def _export(session, run, output_dir, directory_name, main_file, **dialog_values):
    """Run an exporter and check that it wrote its main file"""
    session.directory = output_dir
    session.dialog_values = dialog_values
    first_message = len(session.messages)
    started = time.time()
    try:
        run()
    finally:
        session.directory = ''
        session.dialog_values = {}
    directory = os.path.join(output_dir, directory_name)
    path = os.path.join(directory, main_file)
    if not os.path.exists(path) or os.path.getmtime(path) < started - 2:
        raise JobError(f"Export failed: {session.errors_since(first_message) or 'no file was written'}")
    return {
        "directory": directory,
        "path": path,
        "files": sum(len(files) for _, _, files in os.walk(directory)),
    }


def op_export_mjcf(session, output_dir, base_link_height=None, fix_base_to_ground=False,
                   standardize_names=False, mesh_max_faces=None, simplify=True):
    graph = session.graph
    if mesh_max_faces is not None:
        graph.default_mjcf_mesh_max_faces = int(mesh_max_faces)
    name = graph._sanitize_name(graph.robot_name or "robot")
    directory_name = graph._sanitize_name(f"{name}_mjcf")
    result = _export(session, graph.export_mjcf, output_dir, directory_name, f"{directory_name}.xml",
                     base_link_height=base_link_height, fix_base_to_ground=fix_base_to_ground,
                     standardize_names=standardize_names, simplify=simplify)
    session.mjcf_path = result["path"]
    result["skipped_gears"] = list(getattr(graph, '_skipped_gear_messages', []))
    return result


def op_export_urdf(session, output_dir, mesh_format=".stl", standardize_names=False):
    graph = session.graph
    name = graph.clean_robot_name(graph.robot_name or "robot")
    return _export(session, graph.export_urdf, output_dir, f"{name}_description",
                   os.path.join("urdf", f"{name}.urdf"),
                   mesh_format=mesh_format, standardize_names=standardize_names)


def op_export_unity(session, output_dir):
    graph = session.graph
    name = graph.get_robot_name()
    return _export(session, graph.export_for_unity, output_dir, f"{name}_unity_description", f"{name}.urdf")


def op_render(session, output_prefix, views=("iso",), width=900, height=900, joint_positions=None,
              highlight=(), focus=(), show_colliders=False, hide_mesh=False):
    """Save pictures of the 3D view. joint_positions: {node: degrees, or meters for Slide}"""
    graph = session.graph
    viewer = graph.stl_viewer
    viewer.render_suspended = True  # Each pose change would render otherwise

    for name, position in (joint_positions or {}).items():
        node = session.node(name)
        if node.rotation_axis not in (0, 1, 2, 5):
            raise JobError(f"Node '{name}' has no X/Y/Z/Slide joint")
        viewer.follow_children = True
        viewer.show_angle(node, float(position) if node.rotation_axis == 5 else math.radians(float(position)))

    if show_colliders:
        viewer.collider_toggle.setChecked(True)
    if hide_mesh:
        viewer.mesh_toggle.setChecked(False)
    for name in highlight:
        actor = viewer.stl_actors.get(session.node(name))
        if actor is None:
            raise JobError(f"Node '{name}' has no mesh to highlight")
        actor.GetProperty().SetColor(1.0, 0.35, 0.0)
        actor.GetProperty().SetOpacity(1.0)

    # The camera frames the focused parts, or everything
    actors = []
    for name in focus:
        actor = viewer.stl_actors.get(session.node(name))
        if actor is None:
            raise JobError(f"Node '{name}' has no mesh to focus on")
        actors.append(actor)
    if not actors:
        actors = [actor for actor in viewer.stl_actors.values() if actor.GetVisibility()]
    if not actors:  # Meshes are hidden or missing
        actors = [actor for entry in viewer.collider_actors.values()
                  for actor in (entry if isinstance(entry, list) else [entry])]
    if not actors:
        raise JobError("Nothing to show: no mesh could be loaded")
    bounds = [actor.GetBounds() for actor in actors]
    low = [min(b[i] for b in bounds) for i in (0, 2, 4)]
    high = [max(b[i] for b in bounds) for i in (1, 3, 5)]

    viewer.render_window.SetSize(int(width), int(height))
    camera = viewer.renderer.GetActiveCamera()
    camera.ParallelProjectionOn()
    camera.SetWindowCenter(0, 0)
    center = [(a + b) / 2 for a, b in zip(low, high)]
    radius = max(math.dist(low, high) / 2, 1e-4)
    pictures = []
    for view in views:
        if view not in VIEW_DIRECTIONS:
            raise JobError(f"Unknown view '{view}'. Use one of {list(VIEW_DIRECTIONS)}")
        direction, up = VIEW_DIRECTIONS[view]
        length = math.hypot(*direction)
        camera.SetFocalPoint(*center)
        camera.SetPosition(*(c + d / length * radius * 4 for c, d in zip(center, direction)))
        camera.SetViewUp(*up)

        # Fit the corners of the bounding box
        forward = [-d / length for d in direction]
        right = _normalized(_cross(forward, up))
        true_up = _cross(right, forward)
        corners = [[(low, high)[(k >> i) & 1][i] - center[i] for i in range(3)] for k in range(8)]
        half_width = max(abs(_dot(corner, right)) for corner in corners)
        half_height = max(abs(_dot(corner, true_up)) for corner in corners)
        camera.SetParallelScale(max(half_height, half_width * height / width, 1e-4) * 1.08)
        viewer.renderer.ResetCameraClippingRange()

        path = f"{output_prefix}_{view}.png"
        pixmap = viewer.offscreen_renderer.render_to_qpixmap()
        if pixmap is None or not pixmap.save(path):
            raise JobError(f"Could not write {path}")
        pictures.append(path)
    return {"pictures": pictures, "size_m": [round(b - a, 5) for a, b in zip(low, high)]}


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _normalized(a):
    length = math.hypot(*a)
    return [x / length for x in a]


# ── MuJoCo operations (no Qt needed) ─────────────────────────────────────────

class MujocoModel:
    """A compiled MJCF with helpers that keep the base and the gears consistent"""

    def __init__(self, path, floor=False):
        """floor: add a floor below the lowest point, unless the model has one"""
        try:
            import mujoco
        except ImportError:
            raise JobError("MuJoCo is not installed: pip install mujoco")
        import numpy
        self.mujoco, self.np = mujoco, numpy
        try:
            self.model = mujoco.MjModel.from_xml_path(path)
        except ValueError as e:
            raise JobError(f"MuJoCo could not load {path}: {e}")
        self.data = mujoco.MjData(self.model)
        if floor and not (self.model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE).any():
            spec = mujoco.MjSpec.from_file(path)
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], pos=[0, 0, self.lowest_point()])
            self.model = spec.compile()
            self.data = mujoco.MjData(self.model)
        model = self.model
        self.joints = {}  # name: id (hinge and slide only)
        for j in range(model.njnt):
            if model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                self.joints[self.name('JOINT', j)] = j
        self.gears = []  # (follower, driver, [c0..c4])
        for e in range(model.neq):
            if model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and model.eq_obj2id[e] >= 0:
                self.gears.append((int(model.eq_obj1id[e]), int(model.eq_obj2id[e]), model.eq_data[e, :5].tolist()))

    def lowest_point(self):
        """Lowest z of the colliding shapes at the current pose, or of all shapes when nothing collides"""
        model, data = self.model, self.data
        self.mujoco.mj_forward(model, data)
        solid = [g for g in range(model.ngeom) if model.geom_type[g] != self.mujoco.mjtGeom.mjGEOM_PLANE]
        bottoms = []
        for g in [g for g in solid if model.geom_contype[g] or model.geom_conaffinity[g]] or solid:
            # Bounding box of the geom in the world
            row = data.geom_xmat[g].reshape(3, 3)[2]
            bottoms.append(data.geom_xpos[g][2] + row @ model.geom_aabb[g, :3] - abs(row) @ model.geom_aabb[g, 3:])
        return float(min(bottoms, default=0.0))

    def name(self, kind, index):
        object_type = getattr(self.mujoco.mjtObj, f"mjOBJ_{kind}")
        return self.mujoco.mj_id2name(self.model, object_type, int(index)) or f"{kind.lower()}_{index}"

    def is_slide(self, joint):
        return self.model.jnt_type[joint] == self.mujoco.mjtJoint.mjJNT_SLIDE

    def shown(self, joint, value):
        """Degrees for hinges, meters for slides"""
        return round(float(value) if self.is_slide(joint) else math.degrees(value), 4)

    def find_joint(self, name):
        """Find a joint by its name, or by the name of its part"""
        if name in self.joints:
            return self.joints[name]
        for j in self.joints.values():
            if self.name('BODY', self.model.jnt_bodyid[j]) == name:
                return j
        raise JobError(f"Joint '{name}' not found. Joints: {list(self.joints)}")

    def position(self, joint):
        return float(self.data.qpos[self.model.jnt_qposadr[joint]])

    def set_position(self, joint, value):
        """Move a joint and everything geared to it"""
        positions, queue = {joint: value}, [joint]
        while queue:
            current = queue.pop()
            for follower, driver, c in self.gears:
                if current == driver and follower not in positions:
                    positions[follower] = sum(k * positions[driver] ** i for i, k in enumerate(c))
                    queue.append(follower)
                elif current == follower and driver not in positions and c[1] and not any(c[2:]):
                    positions[driver] = (positions[follower] - c[0]) / c[1]
                    queue.append(driver)
        for j, q in positions.items():
            self.data.qpos[self.model.jnt_qposadr[j]] = q

    def self_collisions(self):
        """{(body, body): penetration depth in mm} at the current pose, without the floor"""
        self.mujoco.mj_forward(self.model, self.data)
        found = {}
        for contact in self.data.contact[:self.data.ncon]:
            bodies = [int(self.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)]
            if 0 in bodies or contact.dist >= 0:
                continue
            pair = tuple(sorted(self.name('BODY', b) for b in bodies))
            found[pair] = max(found.get(pair, 0.0), -float(contact.dist) * 1000)
        return found


def op_check_mjcf(session, path=None, sweep_joints=False):
    """Load an MJCF file in MuJoCo and report its structure and self collisions"""
    robot = MujocoModel(path or session.mjcf_path)
    mujoco, model, data = robot.mujoco, robot.model, robot.data
    at_rest = robot.self_collisions()
    bodies = [b for b in range(1, model.nbody)]
    total_mass = float(model.body_mass.sum())
    actuated = {int(model.actuator_trnid[a, 0]) for a in range(model.nu)}
    followers = {g[0] for g in robot.gears}
    joints = []
    for name, j in robot.joints.items():
        joints.append({
            "joint": name,
            "part": robot.name('BODY', model.jnt_bodyid[j]),
            "type": "slide" if robot.is_slide(j) else "hinge",
            "axis": [round(float(v), 4) for v in model.jnt_axis[j]],
            "range": [robot.shown(j, v) for v in model.jnt_range[j]] if model.jnt_limited[j] else None,
            "has_motor": j in actuated,
            "gear_follower": j in followers,
        })
    result = {
        "bodies": len(bodies), "joints": len(joints), "motors": int(model.nu),
        "gears": [{"follower": robot.name('JOINT', f), "driver": robot.name('JOINT', d), "ratio": c[1],
                   "offset": robot.shown(f, c[0])} for f, d, c in robot.gears],
        "ball_joints": int((model.jnt_type == mujoco.mjtJoint.mjJNT_BALL).sum()),
        "closed_loops": int((model.eq_type == mujoco.mjtEq.mjEQ_CONNECT).sum()),
        "total_mass_kg": round(total_mass, 5),
        "center_of_mass": [round(float(v), 5) for v in data.subtree_com[0]],
        "lowest_point_z_m": round(robot.lowest_point(), 5),
        "self_collisions_at_rest": [{"parts": list(p), "depth_mm": round(d, 3)} for p, d in sorted(at_rest.items())],
        "joint_list": joints,
    }
    if sweep_joints:
        sweep = []
        for name, j in robot.joints.items():
            if not model.jnt_limited[j]:
                continue
            low, high = (float(v) for v in model.jnt_range[j])
            hits = {}
            for step in range(37):
                value = low + (high - low) * step / 36
                mujoco.mj_resetData(model, data)
                robot.set_position(j, value)
                for pair in robot.self_collisions():
                    if pair not in at_rest:
                        hits.setdefault(pair, []).append(value)
            sweep.append({
                "joint": name, "range": [robot.shown(j, low), robot.shown(j, high)],
                "collisions": [{"parts": list(p), "from": robot.shown(j, min(v)), "to": robot.shown(j, max(v)),
                                "steps": len(v)} for p, v in hits.items()],
            })
        result["sweep"] = sweep
        result["sweep_note"] = ("One joint at a time, 37 positions each. 'from'/'to' are the lowest and highest "
                                "colliding positions; collisions at rest are left out.")
    return result


def op_simulate_mjcf(session, path=None, targets=None, duration=2.0, gravity=False, hold_base=True):
    """Run the model with its motors. targets: {joint or part: degrees, or meters for slides}"""
    robot = MujocoModel(path or session.mjcf_path, floor=gravity and not hold_base)
    mujoco, np, model, data = robot.mujoco, robot.np, robot.model, robot.data
    motors = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)}
    goals = {}
    for name, value in (targets or {}).items():
        j = robot.find_joint(name)
        if j not in motors:
            raise JobError(f"Joint '{robot.name('JOINT', j)}' has no motor. "
                           f"Motors: {[robot.name('JOINT', k) for k in motors]}")
        goals[j] = float(value) if robot.is_slide(j) else math.radians(float(value))
        if model.actuator_ctrllimited[motors[j]]:
            low, high = model.actuator_ctrlrange[motors[j]]
            if not low - 1e-6 <= goals[j] <= high + 1e-6:
                raise JobError(f"Target {value} of '{name}' is outside {robot.shown(j, low)}..{robot.shown(j, high)}")
        data.ctrl[motors[j]] = goals[j]
    if not gravity:
        model.opt.gravity[:] = 0
    free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    start = data.qpos.copy()
    steps = max(1, int(round(float(duration) / model.opt.timestep)))
    deadline = time.time() + 120
    joint_dofs = [int(model.jnt_dofadr[j]) for j in robot.joints.values()]
    fastest, stable, done = 0.0, True, 0
    limit_excess = {}
    for done in range(1, steps + 1):
        mujoco.mj_step(model, data)
        if hold_base:
            for j in free:
                q, v = model.jnt_qposadr[j], model.jnt_dofadr[j]
                data.qpos[q:q + 7] = start[q:q + 7]
                data.qvel[v:v + 6] = 0
        # MuJoCo resets the state when it diverges, and counts it as a warning
        if any(data.warning[w].number for w in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
                                                mujoco.mjtWarning.mjWARN_BADQACC)) or not np.isfinite(data.qpos).all():
            stable = False
            break
        fastest = max(fastest, float(abs(data.qvel[joint_dofs]).max(initial=0)))
        for name, j in robot.joints.items():
            if model.jnt_limited[j]:
                low, high = model.jnt_range[j]
                excess = max(low - robot.position(j), robot.position(j) - high)
                if excess > limit_excess.get(name, 0.0):
                    limit_excess[name] = excess
        if time.time() > deadline:
            break
    mujoco.mj_forward(model, data)
    result = {
        "stable": stable, "simulated_s": round(done * model.opt.timestep, 4),
        "finished": done == steps, "gravity": bool(gravity), "base_held": bool(hold_base and free),
        "fastest_joint_speed_rad_s": round(fastest, 4),
    }
    if not stable:
        result["note"] = "The simulation diverged. Check masses, inertia, motor gains and overlapping colliders."
        return result
    if free and not hold_base:
        q = model.jnt_qposadr[free[0]]
        up = np.zeros(9)
        mujoco.mju_quat2Mat(up, data.qpos[q + 3:q + 7])
        result["base"] = {"height_change_m": round(float(data.qpos[q + 2] - start[q + 2]), 4),
                          "tilt_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, float(up[8]))))), 2)}
    result["targets"] = [{"joint": robot.name('JOINT', j), "target": robot.shown(j, q),
                          "reached": robot.shown(j, robot.position(j)),
                          "error": robot.shown(j, robot.position(j) - q)} for j, q in goals.items()]
    result["moved_joints"] = {
        name: robot.shown(j, robot.position(j)) for name, j in robot.joints.items()
        if abs(robot.position(j) - start[model.jnt_qposadr[j]]) > 1e-3}
    result["gear_errors"] = [
        {"follower": robot.name('JOINT', f), "driver": robot.name('JOINT', d),
         "error": robot.shown(f, robot.position(f) - sum(k * robot.position(d) ** i for i, k in enumerate(c)))}
        for f, d, c in robot.gears]
    result["exceeded_limits"] = {name: robot.shown(robot.joints[name], v)
                                 for name, v in limit_excess.items() if v > 1e-2}
    result["self_collisions_at_end"] = [{"parts": list(p), "depth_mm": round(d, 3)}
                                        for p, d in sorted(robot.self_collisions().items())]
    return result


# ── entry point ──────────────────────────────────────────────────────────────

def run_job(job):
    session = Session()
    results = []
    answer = {"status": "ok", "results": results, "messages": session.messages}
    for op in job["ops"]:
        arguments = dict(op)
        name = arguments.pop("op")
        try:
            results.append(globals()[f"op_{name}"](session, **arguments))
        except JobError as e:
            answer.update(status="error", failed_op=name, detail=str(e))
            break
        except ImportError as e:
            answer.update(status="error", failed_op=name,
                          detail=f"{e}. Install the packages of URDF Kitchen for {sys.executable}")
            break
        except Exception as e:
            traceback.print_exc()
            answer.update(status="error", failed_op=name, detail=f"{type(e).__name__}: {e}")
            break
    return answer


def main():
    job_path, result_path = sys.argv[1:3]
    with open(job_path, encoding='utf-8') as f:
        job = json.load(f)
    with contextlib.redirect_stdout(sys.stderr):
        answer = run_job(job)
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(answer, f, ensure_ascii=False)
    sys.stderr.flush()
    os._exit(0)  # Qt and VTK can crash while being torn down without a window


if __name__ == "__main__":
    main()
