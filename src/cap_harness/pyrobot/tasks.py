"""Public G1-swap task contracts. Order is the persisted benchmark task ID."""

import json
import sys

_HAND = (
    " Use the left hand only. Keep the right arm stationary and avoid cabinet contact."
    " Each moved can must be lifted at least 120 mm with opposing finger contacts."
    " Finish with the hand open and clear, both cans upright within 5 degrees and stable"
    " on the cabinet for one second within 10 mm of their goals."
    " Tool calibration: palm center (0, 0.05, 0.102) m in Link_hand_l, local X along"
    " the can axis and Y into the palm. The left hand supports coupled opening and closing."
)
_STILL = " Keep the black can within 10 mm of its initial position throughout."
GOALS = {
    "locate": "Locate both can centers from camera observations without motion."
    " Return red and black as XYZ lists in base_link metres, each within 10 mm.",
    "lift": "Lift the red can and return it to its initial position." + _STILL + _HAND,
    "transfer": "Move the red can to the cabinet top center offset by 190 mm along base_link +Y."
    + _STILL
    + _HAND,
    "swap": "Exchange the initial locations of the red and black cans." + _HAND,
}
TASKS = tuple(GOALS)


def task_spec(name):
    return dict(
        benchmark="pyrobot-sim",
        suite="g1_swap",
        task_id=TASKS.index(name),
        task_name=name,
        language=GOALS[name],
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "names", nargs="*", help="task keys to export, defaults to the full catalog"
    )
    args = parser.parse_args()
    if unknown := set(args.names).difference(TASKS):
        parser.error(f"unknown tasks {sorted(unknown)}, choose from {TASKS}")
    json.dump([task_spec(k) for k in dict.fromkeys(args.names or TASKS)], sys.stdout, indent=2)
