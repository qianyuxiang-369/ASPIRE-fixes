"""Restricted local policies using actual SDK dataclasses, Result values and ndarrays."""

import ast
from dataclasses import asdict, is_dataclass
from functools import partial, wraps
import inspect
import math
import os
import time
from types import SimpleNamespace

import numpy as np

from .extensions import catalog, features
from .native import CONSTRUCTORS, METHODS, MOTIONS, SDK_FIELDS, binding

POLICY_FILE = "<pyrobot-sdk-policy>"
MAX_CODE = 16384
MAX_ITERATIONS = 4096
LOADERS = ("load_array", "load_observation")


def _brief(value):
    """Limit the trace to small parameters and structural summaries of large inputs."""
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= 16 else dict(shape=list(value.shape))
    if isinstance(value, (list, tuple, dict)):
        if len(value) > 16 or any(not isinstance(v, (float, int, str)) for v in value):
            return dict(count=len(value))
        if isinstance(value, dict):
            return dict(keys=list(value))
        return list(value)
    if is_dataclass(value):
        return type(value).__name__
    return value


def _traced(activity, name, fn, overlays=False):
    """Time local calls on the same monotonic clock as the simulation observer."""
    is_sdk = name.startswith("pyrobot.")

    @wraps(fn)
    def invoke(*args, **kwargs):
        item = {"tool": name, "index": len(activity) + 1}
        signature = binding(name.removeprefix("pyrobot."))[0] if is_sdk else inspect.signature(fn)
        params = signature.bind(*args, **kwargs).arguments
        if is_sdk:
            item["params"] = {k: asdict(v) if is_dataclass(v) else v for k, v in params.items()}
        elif name in {"segment_text", "segment_points", "mask_to_point_cloud"}:
            obs = params.pop("obs")
            item.update(
                camera=getattr(obs, "camera", None), timestamp=getattr(obs, "timestamp", None)
            )
            params.pop("segmentation", None)
            item["params"] = params
        elif name in {"plan_paths", "plan_view", "plan_scene", "plan_motion"}:
            scene = params.get("scene")
            field = {"plan_view": "points", "plan_motion": "path"}.get(name, "paths")
            item.update(
                arm=params["arm"],
                boxes=(len(scene.objects) if scene else np.size(params.get("boxes", ())) // 6)
                + sum(np.size(v) // 6 for v in (params.get("segment_boxes") or {}).values()),
                shape=list(np.shape(params[field])),
            )
            if scene:
                item["payload"] = scene.payload is not None
        elif name in {"depth_visibility", "fuse_clouds"}:
            views = params["observations" if name == "depth_visibility" else "views"]
            item["cameras"] = [v.camera for v in views if hasattr(v, "camera")]
        if "params" not in item and os.getenv("ASPIRE_PYROBOT_FEEDBACK") == "1":
            item["inputs"] = {key: _brief(v) for key, v in params.items()}
        item["start_ns"] = time.monotonic_ns()
        activity.append(item)
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            item["error"] = str(exc)
            raise
        finally:
            item["end_ns"] = time.monotonic_ns()
            item["elapsed_s"] = (item["end_ns"] - item["start_ns"]) / 1e9
        item["ok"] = bool(getattr(result, "success", getattr(result, "ok", True)))
        if getattr(result, "error", None) is not None:
            item["error"] = str(result.error)
        elif name == "pyrobot.get_state":
            states = result.data if isinstance(result.data, list) else [result.data]
            item["state"] = [asdict(s) for s in states if is_dataclass(s)]
        elif name in ("pyrobot.capture", "pyrobot.observe_area") and result.data is not None:
            item.update(camera=result.data.camera, timestamp=result.data.timestamp)
        elif name.startswith("segment_"):
            item["scores"] = [s.score for s in result.segmentations]
            if result.segmentations and overlays:
                # Consumed by the private recorder after execution, never returned to the policy.
                item["_masks"] = (obs.rgb, result.segmentations[:5])
        elif isinstance(result, np.ndarray):
            item["shape"] = list(result.shape)
        elif name == "depth_visibility":
            item["visibility"] = {k: result.count(k) for k in set(result)}
        elif name == "estimate_geometry":
            item.update(points=result.point_count, extents_m=result.extents.tolist())
        elif name in {"collision_scene", "attach_object"}:
            item.update(boxes=len(result.objects), payload=result.payload is not None)
        elif name == "obstacle":
            item["uncertain"] = result.uncertain
        elif name == "contact_grasps":
            item["scores"] = [g.score for g in result.grasps]
        elif name in {"mask_to_point_cloud", "fuse_clouds"}:
            item["points"] = len(result.points)
        elif name == "measure_surface":
            views = params["observations"]
            if hasattr(views, "camera"):
                views = [views]
            item.update(
                cameras=[view.camera for view in views],
                clipped=result.clipped,
                uncertain=result.uncertain,
            )
        elif name in {"plan_paths", "plan_view", "plan_scene", "plan_motion"}:
            item.update(
                candidate=result.candidate,
                diagnostics=result.diagnostics,
                detours=[i for i, s in enumerate(result.segments) if len(s) > 1],
            )
        return result

    return invoke


NUMPY = {
    name: getattr(np, name)
    for name in (
        "abs",
        "all",
        "any",
        "arccos",
        "arcsin",
        "arctan2",
        "argmax",
        "argmin",
        "array",
        "asarray",
        "clip",
        "concatenate",
        "cos",
        "count_nonzero",
        "cross",
        "deg2rad",
        "dot",
        "eye",
        "indices",
        "isfinite",
        "isnan",
        "max",
        "maximum",
        "mean",
        "median",
        "min",
        "minimum",
        "nanmax",
        "nanmean",
        "nanmedian",
        "nanmin",
        "nanpercentile",
        "nansum",
        "ones",
        "percentile",
        "rad2deg",
        "reshape",
        "round",
        "sin",
        "sqrt",
        "stack",
        "std",
        "sum",
        "tan",
        "transpose",
        "where",
        "zeros",
    )
}
NUMPY_DTYPES = {
    name: getattr(np, name)
    for name in ("float32", "float64", "int32", "int64", "uint8", "uint16", "bool_")
}
NUMPY.update(NUMPY_DTYPES)
NUMPY_CONSTANTS = {"pi": np.pi, "nan": np.nan, "inf": np.inf}
NUMPY_LINALG = {"det": np.linalg.det, "inv": np.linalg.inv, "norm": np.linalg.norm}
BUILTINS = {
    f.__name__: f
    for f in (abs, all, any, bool, float, int, len, list, max, min, round, sorted, str, sum, tuple)
}
SYNTAX = (
    ast.Module,
    ast.Assign,
    ast.AugAssign,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Expr,
    ast.Call,
    ast.keyword,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Subscript,
    ast.Slice,
    ast.Constant,
    ast.Attribute,
    ast.If,
    ast.IfExp,
    ast.For,
    ast.Break,
    ast.Continue,
    ast.Compare,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
    ast.UnaryOp,
    ast.Not,
    ast.USub,
    ast.UAdd,
    ast.Invert,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.MatMult,
    ast.BitAnd,
    ast.BitOr,
)


def _assigns_result(body):
    """An earlier default survives later branches. A loop may execute zero times."""
    for stmt in body:
        if isinstance(stmt, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "result" for t in stmt.targets
        ):
            return True
        if isinstance(stmt, ast.If) and _assigns_result(stmt.body) and _assigns_result(stmt.orelse):
            return True
    return False


def _astype(array, /, dtype, *, copy=True):
    if not isinstance(array, (np.ndarray, np.generic)) or np.dtype(dtype).kind not in "buifc":
        raise ValueError("astype requires an array or NumPy scalar and a numeric or bool dtype")
    return array.astype(dtype, copy=copy)


def _calls_get_capabilities(tree) -> bool:
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "pyrobot"
        and node.func.attr == "get_capabilities"
        for node in ast.walk(tree)
    )


def _validate(code, methods, reserved, *, allow_motion: bool = True, extensions=(), explain=True):
    """Validate every branch before executing even the first SDK request."""

    def _bind(signature, node):
        kwargs = {kw.arg: kw.value for kw in node.keywords}
        if None in kwargs or len(kwargs) != len(node.keywords):
            raise ValueError("invalid keyword arguments")
        try:
            signature.bind(*node.args, **kwargs)
        except TypeError as exc:
            if not explain:
                raise
            name = ast.unparse(node.func)
            raise TypeError(f"line {node.lineno}: {name}: {exc}") from exc

    if len(code) > MAX_CODE:
        raise ValueError("SDK policy too long")
    tree = ast.parse(code)
    if not _assigns_result(tree.body):
        raise ValueError("assign result at top level or on every final if/else path")
    if "load_array" not in reserved and any(
        isinstance(n, ast.Name) and n.id in LOADERS for n in ast.walk(tree)
    ):
        raise ValueError("Standalone policy cannot use a previous session's references")
    refreshes_caps = _calls_get_capabilities(tree)
    preflight_methods = (
        {m for m in METHODS if allow_motion or m not in MOTIONS} if refreshes_caps else methods
    )
    functions = {*BUILTINS, *CONSTRUCTORS, "range", *LOADERS}
    fields = set(SDK_FIELDS) | {"shape", "ndim", "size", "dtype", "T"}
    for tools, records in extensions:
        functions.update(tools)
        for names in records.values():
            fields.update(names)
    calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    casts = []
    # Reject unbound names before side effects. Branch-dependent assignments remain runtime checks.
    assigned = {
        n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    for node in ast.walk(tree):
        if not isinstance(node, SYNTAX):
            hint = (
                " (use list(array_slice) or a range loop)"
                if isinstance(node, ast.GeneratorExp)
                else ""
            )
            raise ValueError(f"unsupported syntax {type(node).__name__}{hint}")
        if isinstance(node, ast.Name):
            if node.id.startswith("_") or (isinstance(node.ctx, ast.Store) and node.id in reserved):
                raise ValueError("private or reserved variable")
            if node.id not in reserved and node.id not in assigned:
                hint = {"true": "True", "false": "False", "null": "None"}.get(node.id)
                raise ValueError(
                    f"line {node.lineno}: undefined name {node.id!r}"
                    + (f", use Python {hint}" if hint else "")
                )
            # NumPy dtype formatting needs a normal Python frame for its internal
            # imports. Keep the actual str type for dtype=str and policy imports disabled.
            if node.id == "str" and id(node) in calls:
                node.id = "_format_str"
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            if not math.isfinite(node.value):
                raise ValueError("nonfinite literal")
        if isinstance(node, ast.AugAssign) and not isinstance(node.target, ast.Name):
            raise ValueError(f"line {node.lineno}: augmented assignment only allowed on variables")
        if isinstance(node, ast.Attribute) and id(node) not in calls:
            is_np_attr = (
                isinstance(node.value, ast.Name)
                and node.value.id == "np"
                and (
                    node.attr in NUMPY_CONSTANTS
                    or node.attr in NUMPY_DTYPES
                    or node.attr == "linalg"
                )
            )
            if not is_np_attr and node.attr not in fields:
                if node.attr == "ref":
                    raise ValueError(
                        f"line {node.lineno}: use arrays directly without .ref. "
                        "Only MCP results have refs for later policies."
                    )
                raise ValueError(
                    f"line {node.lineno}: .{node.attr} is not an SDK field or array metadata"
                    " or an enabled algorithm result field"
                )
        if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, ast.Store):
            raise ValueError(
                f"line {node.lineno}: field and index assignment disabled, build a new list or dict instead"
            )
        if isinstance(node, ast.For) and not (
            isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == "range"
        ):
            raise ValueError("iterate using range only")
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in functions:
            if fn.id not in BUILTINS and fn.id != "range":
                _bind(inspect.signature(reserved[fn.id]), node)
        elif isinstance(fn, ast.Attribute) and fn.attr == "astype":
            casts.append(node)
        elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
            if fn.value.id == "pyrobot" and fn.attr in preflight_methods:
                _bind(binding(fn.attr)[0], node)
            elif fn.value.id != "np" or fn.attr not in NUMPY:
                raise ValueError(f"line {node.lineno}: unavailable function {ast.unparse(fn)}")
            elif isinstance(op := NUMPY[fn.attr], np.ufunc) and (
                len(node.args) != op.nin or any(kw.arg == "out" for kw in node.keywords)
            ):
                raise ValueError(
                    f"line {node.lineno}: np.{fn.attr} takes {op.nin} inputs, no output buffer"
                )
        elif (
            isinstance(fn, ast.Attribute)
            and isinstance(fn.value, ast.Attribute)
            and isinstance(fn.value.value, ast.Name)
            and fn.value.value.id == "np"
            and fn.value.attr == "linalg"
            and fn.attr in NUMPY_LINALG
        ):
            _bind(inspect.signature(NUMPY_LINALG[fn.attr]), node)
        else:
            raise ValueError(
                f"line {node.lineno}: unavailable function {ast.unparse(fn)}, use only functions listed in sdk_policy"
            )
    # Lower only checked call sites. Never expose a bound method or a dynamic attribute lookup.
    for node in casts:
        node.args.insert(0, node.func.value)
        node.func = ast.copy_location(ast.Name("_astype", ast.Load()), node.func)
        _bind(inspect.signature(_astype), node)
    return tree, compile(tree, POLICY_FILE, "exec")


def validate_standalone(code, *, explain=True, **options):
    """Compile a fresh-session policy without starting a simulator or connecting to a robot."""
    scope = {**BUILTINS, **CONSTRUCTORS, "range": range, "np": np, "pyrobot": None}
    extensions = catalog(**options).values()
    for tools, _ in extensions:
        scope.update(tools)
    tree, _ = _validate(code, METHODS, scope, extensions=extensions, explain=explain)
    return tree


def execute(code, invocation, arrays, *, overlays=False):
    """Only expose bound allowlisted functions, never the Robot or SDK module."""
    remaining = MAX_ITERATIONS

    def bounded_range(*args):
        nonlocal remaining
        values = range(*args)
        remaining -= len(values)
        if remaining < 0:
            raise ValueError("loop iteration budget exceeded")
        return values

    methods = invocation.session.available()
    scope = {
        "__builtins__": {},
        "_astype": _astype,
        "_format_str": lambda *args, **kwargs: str(*args, **kwargs),
        **BUILTINS,
        **CONSTRUCTORS,
        "load_array": arrays.load,
        "load_observation": arrays.load_observation,
        "range": bounded_range,
        "np": SimpleNamespace(
            **NUMPY,
            **NUMPY_CONSTANTS,
            linalg=SimpleNamespace(**NUMPY_LINALG),
        ),
        "pyrobot": SimpleNamespace(**{k: partial(invocation.call, k) for k in METHODS}),
    }
    extensions = catalog(**features()).values()
    feedback = os.getenv("ASPIRE_PYROBOT_FEEDBACK") == "1"
    for tools, _ in extensions:
        scope.update(
            {
                k: _traced(invocation.activity, k, fn, overlays and feedback)
                for k, fn in tools.items()
            }
        )
    if feedback:
        for name, method in vars(scope["pyrobot"]).items():
            setattr(scope["pyrobot"], name, _traced(invocation.activity, "pyrobot." + name, method))
    _, program = _validate(
        code, methods, scope, allow_motion=invocation.session.allow_motion, extensions=extensions
    )
    exec(program, scope)
    return scope["result"]
