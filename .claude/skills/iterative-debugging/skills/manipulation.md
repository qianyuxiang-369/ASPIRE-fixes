---
name: manipulation
description: Non-pick-and-place manipulation patterns — drawer opening/closing, knob/switch turning, pushing, and other articulated object interactions. Grows through experiment.
---

# Manipulation — Articulated Object Patterns

> This skill covers tasks that are **not** pick-and-place: interacting with drawers, knobs,
> switches, and other articulated objects. Discovered through experiment — add each validated
> pattern as a subsection or bolded principle with its working code snippet (trigger → code →
> evidence), like the *Drawer Interaction* principles below.

---

## Knob / Switch Turning

**General approach**: Localize the knob, approach top-down, close the gripper at the knob
surface, then rotate the wrist through sequential yaw angles using `solve_ik` +
`move_to_joints`.

**Guard every motion** — `solve_ik` and `move_to_pose` return typed results; check `.ok` and
stage the pose (or switch backend explicitly) instead of assuming the far workspace is
reachable:

```python
ik = solve_ik(grasp_pose)
if not ik.ok:
    raise ValueError("IK failed for grasp pose")
move_to_joints(ik.joint_positions, tolerance=0.02, max_steps=max(60, HORIZON // 8))  # see grasp.md §Budgets
```

**Z disambiguation**: When multiple objects match the same prompt, filter candidates by
projected max Z to select the correct one by height.

No validated additional pattern yet — record one here when a task produces evidence
(trigger condition → working snippet → which task/seeds it fixed).

---

## Hinged Door Opening / Closing

**General approach**: Localize the handle, compute hinge geometry from the observed object
center + handle position, then arc-pull (or arc-push) the door via a sequence of staged poses
along the arc (a sweep of small `move_to_pose` steps).

**Critical**: Door/object rotation in the scene affects hinge computation — confirm object
orientation from the scene keyframes before deriving hinge offsets.

No validated additional pattern yet — record one here when a task produces evidence
(trigger condition → working snippet → which task/seeds it fixed).

---

## Button / Switch Press (single-point contact)

**General approach**: localize the button/panel, approach along the panel normal, close the
jaws to a single-point contact, then press with a small overshoot (1–2 cm past the detected
surface) and hold 5–10 ticks before re-observing the panel. A stalled jaw or a failed
`move_to_pose` is NOT evidence the press registered — verify by re-localizing the panel and
comparing its observed state (or the task observation) before and after. Budget the whole
press from the task horizon (`max(60, HORIZON // 8)` per approach move; see grasp.md §Budgets).

---

## Pushing / Sliding

**General approach**: approach the contact point along the surface normal at low speed, staging
the last 5–10 cm in small increments; push in a straight line and stop when the observed point
cloud of the target moves consistently with the push. Verify displacement by re-localizing the
object, not by a stalled gripper or a failed motion result. Keep each push increment small
(1–3 cm) and re-observe between increments; each increment costs a few ticks (a staged push
is several move calls), so budget them against the task horizon.

---

## General Notes

- The wrist joint carries in-place rotation; rotate about the tool axis rather than re-posing
  the whole arm when the grasp is already correct.
- Approach from above or from the front where possible; pure lateral approaches at full
  extension are the usual source of wrist-limit failures in staged moves.
- Contact detection is observational: measured `gripper_positions`, point-cloud displacement,
  and re-observed task state. A motion result's `ok` flag describes execution, not contact.
