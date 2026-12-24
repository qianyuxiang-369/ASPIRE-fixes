"""Restricted local policies using actual SDK dataclasses, Result values and ndarrays."""

import ast
from functools import partial
import inspect
import math
from types import SimpleNamespace

import numpy as np

from .native import CONSTRUCTORS, METHODS, MOTIONS, SDK_FIELDS, binding

MAX_CODE = 16384
MAX_ITERATIONS = 4096
LOADERS = ("load_array", "load_observation")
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
        "mean",
        "median",
        "min",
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


def _bind(signature, node):
    kwargs = {kw.arg: kw.value for kw in node.keywords}
    if None in kwargs or len(kwargs) != len(node.keywords):
        raise ValueError("invalid keyword arguments")
    signature.bind(*node.args, **kwargs)


def _ends_with_result(body):
    """Require a final result assignment on every path, including nested elif chains."""
    if not body:
        return False
    last = body[-1]
    if isinstance(last, ast.If):
        return _ends_with_result(last.body) and _ends_with_result(last.orelse)
    return isinstance(last, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == "result" for t in last.targets
    )


def _calls_get_capabilities(tree) -> bool:
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "pyrobot"
        and node.func.attr == "get_capabilities"
        for node in ast.walk(tree)
    )


def _validate(code, methods, reserved, *, allow_motion: bool = True):
    """Validate every branch before executing even the first SDK request."""
    if len(code) > MAX_CODE:
        raise ValueError("SDK policy too long")
    tree = ast.parse(code)
    if not _ends_with_result(tree.body):
        raise ValueError("finish with result = ... at top level or in every final if/else branch")
    refreshes_caps = _calls_get_capabilities(tree)
    preflight_methods = (
        {m for m in METHODS if allow_motion or m not in MOTIONS} if refreshes_caps else methods
    )
    functions = {*BUILTINS, *CONSTRUCTORS, "range", *LOADERS}
    calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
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
            if not is_np_attr and node.attr not in SDK_FIELDS | {"shape", "ndim", "size", "dtype"}:
                if node.attr == "ref":
                    raise ValueError(
                        f"line {node.lineno}: use arrays directly without .ref. "
                        "Only MCP results have refs for later policies."
                    )
                raise ValueError(
                    f"line {node.lineno}: .{node.attr} is not an SDK field or array metadata"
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
            if fn.id in CONSTRUCTORS or fn.id in LOADERS:
                _bind(inspect.signature(reserved[fn.id]), node)
        elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
            if fn.value.id == "pyrobot" and fn.attr in preflight_methods:
                _bind(binding(fn.attr)[0], node)
            elif fn.value.id != "np" or fn.attr not in NUMPY:
                raise ValueError(f"line {node.lineno}: unavailable function {ast.unparse(fn)}")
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
    return compile(tree, "<pyrobot-sdk-policy>", "exec")


def execute(code, invocation, arrays):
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
    program = _validate(code, methods, scope, allow_motion=invocation.session.allow_motion)
    exec(program, scope)
    return scope["result"]
