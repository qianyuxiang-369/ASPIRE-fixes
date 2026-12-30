"""Local G1 reference IK. Uses the robot URDF, never the simulation scene or its state."""

from collections import Counter
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class Arm:
    def __init__(self, service, side, joint_margin_rad=0.0):
        from g1_model import J4

        self.side = side
        self.posture = None
        self.service = service
        self.names = service.model.arm_joints[side]
        # Use the same URDF as the official solver. Keep fixed TCP frames and skip all meshes.
        tree = ET.parse(service.model.urdf_path).getroot()
        for link in tree.iter("link"):
            for elem in link.findall("visual") + link.findall("collision"):
                link.remove(elem)
        ET.SubElement(ET.SubElement(tree, "mujoco"), "compiler", fusestatic="false")
        self.m = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
        self.d = mj.MjData(self.m)
        self.tip = self.m.body(service.model.tcp_links[side]).id
        self.idx = np.array([self.m.joint(n).qposadr[0] for n in self.names])
        self.lo, self.hi = self.m.jnt_range[self.idx].T.copy()
        # Active branch of g1_execution.check_j4 intersected with the model limits.
        self.lo[3] = max(self.lo[3], J4[side][0])
        self.hi[3] = min(self.hi[3], J4[side][1])
        if not 0 <= joint_margin_rad < (self.hi - self.lo).min() / 2:
            raise ValueError("joint_margin_rad must be nonnegative and leave a valid range")
        self.lo += joint_margin_rad
        self.hi -= joint_margin_rad
        self.jac = np.empty((6, self.m.nv))

    def fk(self, q):
        self.d.qpos[self.idx] = q
        mj.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.tip], self.d.xmat[self.tip].reshape(3, 3)

    def solve(self, q, target):
        p = target["xyz"]
        r = Rotation.from_quat(target["quat"]).as_matrix()
        quat = np.empty(4)
        omega = np.empty(3)

        def residual(a):
            x, rot = self.fk(a)
            # Rotation vector scaled by the same 0.25 m lever arm as the Jacobian.
            mj.mju_mat2Quat(quat, (rot @ r.T).ravel())
            mj.mju_quat2Vel(omega, quat, 4.0)
            return np.concatenate((x - p, omega))

        def derivative(a):
            self.fk(a)
            mj.mj_comPos(self.m, self.d)
            mj.mj_jacBody(self.m, self.d, self.jac[:3], self.jac[3:], self.tip)
            self.jac[3:] *= 0.25
            return self.jac[:, self.idx]

        fit = least_squares(
            residual,
            np.clip(q, self.lo, self.hi),
            jac=derivative,
            bounds=(self.lo, self.hi),
            method="dogbox",
            max_nfev=36,
        )
        # Stay inside simple_backend's early-exit tolerance including its 0.4 rotation weight.
        if np.linalg.norm(fit.fun) < 5e-5:
            return fit.x
        return None

    def initialize(self, state):
        from preflight import nominal_context

        initial = np.asarray(state["joint_positions"])
        if np.any((initial < self.lo - 1e-9) | (initial > self.hi + 1e-9)):
            raise ValueError("Initial state outside active joint range with requested margin")
        if self.posture is not None:
            return initial, self.posture
        fixed, context = nominal_context(self.service, self.side, state)
        if not context["matches_planner"]:
            raise ValueError("Measured TCP incompatible with nominal torso and arm")
        return initial, fixed

    def plan(self, state, paths, clearance=None, free_segments=(), swivel=False):
        from preflight import wrist_envelope

        initial, fixed = self.initialize(state)
        fallback = np.random.default_rng(0).uniform(self.lo, self.hi, (3, len(self.names)))
        reasons, rejection = Counter(), Counter()
        diagnostics = dict(rejected_at=rejection, reasons=reasons)
        # Each label holds the travel cost, input indices and continuous joint branch.
        # Strict paths only extend their own label. A caller can explicitly declare
        # alternatives interchangeable about the tool's X axis at each layer.
        paths = np.asarray(paths, dtype=float)
        live = {}
        last_axes = None
        for j, layer in enumerate(paths.transpose(1, 0, 2)):
            if clearance is not None:
                clearance.select(j)
            rejected = Counter()
            first_block = None
            axes = Rotation.from_quat(layer[:, 3:]).as_matrix()[:, :, 0]
            nxt = {}
            for i, t in enumerate(layer):
                if j == 0:
                    prev = [(0.0, [], [initial], [])]
                elif swivel:
                    prev = [r for k, r in live.items() if last_axes[k] @ axes[i] > 1 - 1e-6]
                else:
                    prev = [live[i]] if i in live else []
                if not prev:
                    continue
                target = dict(xyz=t[:3], quat=t[3:])
                reason = wrist_envelope(self.service, self.side, fixed, target)["reason"]
                if reason is None:
                    for seed in (prev[0][2][-1], (self.lo + self.hi) / 2, *fallback):
                        q = self.solve(seed, target)
                        if q is not None:
                            break
                    else:
                        reason = "no_reference_solution"
                if reason:
                    rejected[reason] += 1
                    rejection[j] += 1
                    continue

                def cost(row):
                    return row[0] + np.linalg.norm(q - row[2][-1])

                # A cheap prefix that hits an obstacle must not erase a clear alternative.
                for prior in sorted(prev, key=cost):
                    start = prior[2][-1]
                    segment = (
                        clearance.connect(start, q, detour=j in free_segments) if clearance else [q]
                    )
                    if segment is None:
                        if first_block is None:
                            first_block = dict(
                                segment=j,
                                detour_allowed=j in free_segments,
                                **clearance.first_contact,
                            )
                            diagnostics.setdefault("first_block", first_block)
                        if clearance.blocked(q):
                            break
                        continue
                    steps = np.linalg.norm(np.diff([start, *segment], axis=0), axis=1)
                    nxt[i] = (
                        prior[0] + steps.sum(),
                        prior[1] + [i],
                        prior[2] + [q],
                        prior[3] + [[pt.tolist() for pt in segment]],
                    )
                    break
                if i not in nxt:
                    diagnostics.setdefault("blocked_at", Counter())[j] += 1
            reasons.update(rejected)
            last_axes = axes
            live = dict(sorted(nxt.items(), key=lambda item: item[1][0]))
            diagnostics.setdefault("reachable", []).append(len(live))
            if not live:
                # An obstacle rejected on an earlier, viable leg need not explain this failure.
                blocked = diagnostics.get("blocked_at", {}).get(j, 0)
                terminal = dict(ik_rejections=dict(rejected), blocked_candidates=blocked)
                if first_block:
                    terminal["example_block"] = first_block
                if not rejected and not blocked:
                    terminal["reason"] = "no_compatible_predecessor"
                diagnostics["exhausted"] = terminal
                break

        diagnostics["feasible"] = len(live)
        if not live:
            return dict(candidate=None, waypoints=[], segments=[], diagnostics=diagnostics)
        _, indices, joints, segments = next(iter(live.values()))
        if swivel:
            diagnostics["indices"] = indices
        return dict(
            candidate=indices[0],
            waypoints=[q.tolist() for q in joints[1:]],
            segments=segments,
            diagnostics=diagnostics,
        )


def gpu_path(arm, request, guard):
    """Screen the entire path before spending any GPU work on a prefix."""
    from preflight import wrist_envelope

    q, posture = arm.initialize(request["state"])
    excluded = Counter()
    info = dict(reach_rejections=excluded, attempted=[])
    paths = request["paths"]
    budget = 8 // len(paths[0])
    for i, path in enumerate(paths):
        for j, pose in enumerate(path):
            target = dict(xyz=pose[:3], quat=pose[3:])
            bound = wrist_envelope(arm.service, arm.side, posture, target)
            if bound.get("reason"):
                excluded[bound["reason"]] += 1
                info.setdefault("first_bound", dict(candidate=i, segment=j, **bound))
                break
        else:
            if len(info["attempted"]) == budget:
                info["resume_index"] = i
                break
            info["attempted"].append(i)
            attempt = _gpu_route(arm, request, guard, path, q, posture)
            if attempt["candidate"] is not None:
                attempt["candidate"] = i
                attempt["diagnostics"].update(info)
                return attempt
            info["last_failure"] = attempt["diagnostics"]
    return dict(candidate=None, waypoints=[], segments=[], diagnostics=info)


def _gpu_route(arm, request, guard, path, q, posture):
    """Check the actual SDK chords on the measured body independently of the GPU."""
    from http.client import HTTPConnection
    import os

    world = request["world"]
    opening = (request["state"] if arm.side == "left" else world["other"])["opening_ratio"]
    segments, timings, info = [], [], []
    diag = dict(planner="cuRobo", legs=info)

    def reject(reason):
        diag.update(failed_segment=len(segments), failure=reason)
        return dict(candidate=None, waypoints=[], segments=[], diagnostics=diag)

    for j, target in enumerate(path):
        guard.select(j)
        if guard.blocked(q):
            guard.clear(q, q)
            return reject(dict(start=guard.contact))
        extra = request["segment_boxes"].get(str(j), [])
        params = dict(
            arm=arm.side,
            posture=posture,
            opening=opening,
            payload=world["payload"],
            boxes=request["boxes"] + extra,
            start=q.tolist(),
            target=target,
        )
        conn = HTTPConnection(
            "127.0.0.1", int(os.environ["ASPIRE_PYROBOT_CUROBO_PORT"]), timeout=75
        )
        try:
            conn.request(
                "POST",
                "/plan",
                json.dumps(params, allow_nan=False),
                {"Content-Type": "application/json"},
            )
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f"cuRobo service error {response.status}")
            reply = json.load(response)
        finally:
            conn.close()
        expected = os.getenv("ASPIRE_PYROBOT_CUROBO_REVISION")
        if expected and reply.get("spheres_sha256") != expected:
            raise ValueError("cuRobo collision model differs from the selected revision")
        if "failure" in reply:
            return reject(reply["failure"])
        points = reply.pop("points")
        durations = reply.pop("durations")
        if not 1 <= len(points) == len(durations) <= 1000 or not all(
            0.2 <= d <= 30 for d in durations
        ):
            return reject("Trajectory timing outside SDK range")
        for dest in np.asarray(points):
            if not np.all((dest >= arm.lo) & (dest <= arm.hi)):
                return reject("Joint outside requested limits")
            if not guard.clear(q, dest, step=0.003):
                return reject(dict(contact=guard.contact))
            q = dest
        x, r = arm.fk(q)
        position = float(np.linalg.norm(x - target[:3]))
        angle = float((Rotation.from_matrix(r).inv() * Rotation.from_quat(target[3:])).magnitude())
        info.append(dict(**reply, position_error_m=position, angle_error_rad=angle))
        if position > 0.0005 or angle > 0.001:
            return reject("Endpoint inconsistent with independent FK")
        segments.append(points)
        timings.append(durations)
    diag["durations_s"] = timings
    return dict(
        candidate=0, waypoints=[leg[-1] for leg in segments], segments=segments, diagnostics=diag
    )


def planning_context(repos, arm, request):
    """Common observation model for reference IK and independent trajectory checks."""
    from clearance import Clearance
    from g1_model import measured_joints

    world = request.get("world")
    options = {}
    if world is not None:
        states = {arm.side: request["state"], world["passive"]: world["other"]}
        arm.posture = measured_joints(arm, states, world["head"])
        options = dict(
            opening=states["left"]["opening_ratio"], payload=world["payload"], labels=world["names"]
        )
    return Clearance(
        repos / "pyrobot-sdk/examples/G1-swap",
        arm,
        request["boxes"],
        request.get("segment_boxes"),
        **options,
    )


if __name__ == "__main__":
    repos = Path(sys.argv[1])
    sys.path[:0] = [
        str(repos / "rosbridge"),
        str(Path(__file__).parent),
        str(Path(__file__).resolve().parents[2] / "scripts"),
    ]
    from preflight import nominal_context, solver

    profile = repos / "pyrobotool_backend/configs/robots/agibot_g1/profile.json"
    request = json.load(sys.stdin)
    service = solver(profile)
    if "head_pose" in request:
        from g1_model import measured_joints

        posture = measured_joints(Arm(service, "left"), request["states"], request["head_pose"])
        json.dump(posture, sys.stdout, allow_nan=False)
        sys.exit()
    if "states" in request:
        json.dump(
            {k: nominal_context(service, k, s)[1] for k, s in request["states"].items()},
            sys.stdout,
            allow_nan=False,
        )
        sys.exit()
    arm = Arm(service, request["arm"], request.get("joint_margin_rad", 0.0))
    guard = planning_context(repos, arm, request)
    if "camera" in request:
        from clearance import look_at

        result = look_at(
            arm, request["state"], request["camera"], request["points"], request["normal"], guard
        )
    elif request.get("curobo"):
        result = gpu_path(arm, request, guard)
    else:
        result = arm.plan(
            request["state"],
            request["paths"],
            guard,
            request.get("free_segments", ()),
            request.get("swivel", False),
        )
    json.dump(result, sys.stdout, allow_nan=False)
