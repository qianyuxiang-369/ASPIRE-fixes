"""Development-only evidence. Keep simulator poses inside the observer."""

from bisect import bisect_right
import math
import time

from .tool import HAND


class Events:
    def __init__(self, robot):
        self.origin = robot.data.time
        self.items = []
        self.previous = {}
        self.grasps = {}
        self.pending = set()
        self.released = {}
        self.seen = set()
        self.active = None
        self.motion = None
        self.clock = []

    def record_step(self, robot):
        """One wall-clock marker per operation, including motion without contact."""
        if robot.active is None:
            return
        if robot.active is not self.motion:
            self.motion = robot.active
            self.clock.append([time.monotonic_ns(), 0.0])
        self.clock[-1][1] = robot.data.time - self.origin

    def intervals(self, activity):
        """Map serial policy calls to the same simulation clock as the recording."""

        def at(t):
            n = bisect_right(self.clock, t, key=lambda tick: tick[0])
            return round(self.clock[n - 1][1], 6) if n else 0.0

        return [[at(call["start_ns"]), at(call["end_ns"])] for call in activity]

    def emit(self, robot, name, kind, **details):
        # A single command can cause many contact bounces on a 2 ms timestep.
        if self.active is not robot.active:
            self.active = robot.active
            self.seen.clear()
        key = name, kind, details.get("link")
        if key in self.seen:
            return
        self.seen.add(key)
        self.items.append(
            dict(
                object=name,
                event=kind,
                sim_s=round(robot.data.time - self.origin, 6),
                wall_ns=time.monotonic_ns(),
                **details,
            )
        )

    def observe(self, robot, name, goal, *, tolerance, supported, links, opposed, raised):
        d = robot.data
        position = d.body(name).xpos
        error = math.dist(position, goal)
        old_support, old_links, old_raised = self.previous.get(name, (supported, set(), False))
        self.previous[name] = supported, links, raised

        def emit(kind, **details):
            self.emit(robot, name, kind, error_m=error, **details)

        for link in sorted(links - old_links):
            emit("contact", link=link, after_release=name in self.released)
        if supported != old_support:
            emit("supported" if supported else "unsupported")
        if raised and not old_raised:
            emit("lift_threshold")
        if opposed:
            # A new opposing grip ends the interval in which the object was left alone.
            self.released.pop(name, None)
            palm = d.body(HAND["link"])
            offset = palm.xmat.reshape(3, 3).T @ (position - palm.xpos)
            if name not in self.grasps:
                self.pending.discard(name)
                self.grasps[name] = offset, 0.0, d.time
                emit("opposing_contact")
            start, peak, _ = self.grasps[name]
            change = math.dist(start, offset)
            if change > peak:
                self.grasps[name] = start, change, d.time
        elif name in self.grasps and (supported or not links):
            _, peak, stamp = self.grasps.pop(name)
            self.pending.add(name)
            emit(
                "grip_ended",
                relative_change_m=peak,
                peak_s=round(stamp - self.origin, 6),
                supported=supported,
            )
        if old_links and not links:
            emit("contact_ended", supported=supported)
        # A released object may land several simulation steps after losing contact.
        if name in self.pending and supported and not links:
            self.pending.remove(name)
            emit("released_on_support")
            self.released[name] = position.copy(), error <= tolerance
        if name in self.released:
            anchor, at_goal = self.released[name]
            drift = math.dist(position, anchor)
            if (at_goal and error > tolerance) or (not at_goal and drift > tolerance):
                emit(
                    "left_goal_after_release" if at_goal else "post_release_drift",
                    displacement_m=drift,
                )
                del self.released[name]

    def report(self, programs):
        calls = []
        for program in programs:
            for item in program.get("activity", []):
                calls.append({"program": program["seq"], **item})
        report = []
        for item in self.items:
            event = item.copy()
            stamp = event.pop("wall_ns")
            call = next((c for c in calls if c["start_ns"] <= stamp <= c["end_ns"]), None)
            if call is not None:
                event.update(program=call["program"], call=call["index"])
            report.append(event)
        return report
