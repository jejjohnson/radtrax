"""Claims about numbers, or about arrays of one fixed size, entry by entry.

A claim about a layered atmosphere, a spectrum or a scene holds at the sizes that its
module gives. noether replays the function on the entries, one number at a time.
"""

from __future__ import annotations

import contextlib
import inspect
import math
import operator
from collections.abc import Callable, Iterator
from typing import Any
from unittest import mock

import equinox as eqx
import jax
import jax.numpy as jnp
import jaxtyping
import noether
import numpy as np
from noether import unroll


def _cumsum(x: Any, axis: int, reverse: bool) -> Any:
    """The running sum along one axis, from its end if ``reverse``."""
    if reverse:
        return np.flip(np.add.accumulate(np.flip(x, axis), axis), axis)
    return np.add.accumulate(x, axis)


#: primitives that noether 0.3.1 cannot unroll, on object arrays of scalars
_MORE_PRIMITIVES = {
    "add_any": lambda x, y, **_: unroll._elementwise(jax.lax.add_p, [x, y], {}),
    "cumsum": lambda x, axis, reverse: _cumsum(x, axis, reverse),
    "reduce_and": unroll._reduce(operator.and_),
    "reduce_or": unroll._reduce(operator.or_),
}


def _scan(step: Callable[..., Any], carry: Any, xs: Any) -> tuple[Any, Any]:
    """``jax.lax.scan`` as a Python loop."""
    rows = []
    for i in range(len(xs)):
        carry, row = step(carry, xs[i])
        rows.append(row)
    return carry, jnp.stack(rows)


def _jacfwd(function: Callable[..., Any]) -> Callable[..., Any]:
    """``jax.jacfwd`` in one number, without the ``split`` that it leaves."""

    def slope(x: Any) -> Any:
        if jnp.ndim(x) != 0:
            raise NotImplementedError("only the slope in one number is written out")
        return jax.jvp(function, (x,), (jnp.ones_like(x),))[1]

    return slope


def claim(
    *numbers: str,
    shapes: dict[str, tuple[int, ...]] | None = None,
    positive: tuple[str, ...] = (),
    within: dict[str, tuple[float, float]] | None = None,
    given: tuple[Callable[..., Any], ...] = (),
    never_positive: bool = False,
    false: bool = False,
    example: dict[str, float] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Claim that the decorated function is 0 for every value of its arguments.

    noether collects what the decorator returns from the module's globals, so
    decorate at the top level.

    Args:
        *numbers: The arguments that are one number.
        shapes: The shape of each argument that is an array.
        positive: The numbers that are assumed positive.
        within: The numbers assumed above one bound and at most another.
        given: What else is assumed, each a noether comparison of some of the
            numbers, by name.
        never_positive: Claim that the function is ``<= 0`` instead.
        false: The claim does not hold, and its proof must fail.
        example: Values of the numbers that meet every assumption, for when noether
            finds none itself.

    Returns:
        A decorator for a function of the arguments that returns a scalar.
    """
    every = {number: () for number in numbers} | (shapes or {})
    # one hypothesis per comparison: Lean uses them more readily than a conjunction
    assumed = [_compared(name, noether.gt, 0.0) for name in positive]
    for name, (low, high) in (within or {}).items():
        assumed += [_compared(name, noether.gt, low), _compared(name, noether.le, high)]
    assumed += given

    def register(residual: Callable[..., Any]) -> Callable[..., Any]:
        return _register(residual, every, assumed, never_positive, false, example)

    return register


@contextlib.contextmanager
def _in_exact_arithmetic() -> Iterator[None]:
    """Trace what a function computes, without what serves rounding or callers.

    noether knows neither ``log1p``, which is log(1 + x) but for rounding, nor the
    callbacks of ``eqx.error_if``: what such a check rules out is an assumption of
    the claim. Nor can it unroll the loop of ``lax.scan`` or what ``jacfwd``
    leaves, so both are written out. The shape checks are off because some
    functions annotate NumPy arrays, and a trace passes JAX's.
    """
    checked = jaxtyping.config.jaxtyping_disable
    jaxtyping.config.update("jaxtyping_disable", True)
    try:
        with (
            mock.patch.object(jax, "jacfwd", _jacfwd),
            mock.patch.object(jax.lax, "scan", _scan),
            mock.patch.object(jnp, "log1p", lambda x: jnp.log(1.0 + x)),
            mock.patch.object(eqx, "error_if", lambda x, *_, **__: x),
        ):
            yield
    finally:
        jaxtyping.config.update("jaxtyping_disable", checked)


def _compared(name: str, compare: Callable[..., Any], bound: float) -> Callable:
    """The hypothesis that compares one number with a bound."""

    def hypothesis(**values: Any) -> Any:
        return compare(values[name], bound)

    parameter = inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    hypothesis.__signature__ = inspect.Signature([parameter])
    return hypothesis


def _register(
    residual: Callable[..., Any],
    shapes: dict[str, tuple[int, ...]],
    assumed: list[Callable[..., Any]],
    never_positive: bool,
    false: bool,
    example: dict[str, float] | None,
) -> Callable[..., Any]:
    """Hand noether the scalar form of ``residual``, under its name."""
    name = residual.__name__
    entries = {
        argument: [f"{argument}{i}" for i in range(math.prod(shape))]
        if shape
        else [argument]
        for argument, shape in shapes.items()
    }
    names = [entry for group in entries.values() for entry in group]

    def on_scalars(*values: Any) -> Any:
        value = dict(zip(names, values, strict=True))
        arrays = {
            argument: jnp.stack([value[entry] for entry in entries[argument]]).reshape(
                shape
            )
            for argument, shape in shapes.items()
        }
        with _in_exact_arithmetic():
            return residual(**arrays)

    run = noether.unrolled(on_scalars)

    def kernel(*args: Any, **kwargs: Any) -> Any:
        values = [*args, *(kwargs[entry] for entry in names[len(args) :])]
        with mock.patch.dict(unroll._STRUCTURAL, _MORE_PRIMITIVES):
            return run(*values)

    parameter = inspect.Parameter
    kernel.__name__ = name
    kernel.__signature__ = inspect.Signature(  # noether reads the names
        [parameter(entry, parameter.POSITIONAL_OR_KEYWORD) for entry in names]
    )

    def statement(scalar: Callable[..., Any], /, **scalars: Any) -> Any:
        compare = noether.le if never_positive else noether.eq
        return compare(scalar(**scalars), 0.0)

    key = "never_positive" if never_positive else "is_zero"
    return noether.prove(
        kernel,
        noether.Custom(build=statement, name=key),
        shapes={entry: () for entry in names},
        assume=assumed,
        witness=example or (),
        expect_fail=[f"{name}_{key}"] if false else [],
    )
