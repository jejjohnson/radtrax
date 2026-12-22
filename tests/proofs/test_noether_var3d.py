"""Proofs about the variational cost, for a state of 2 pixels and 2 observations.

The background covariance is diagonal and the forward model is exp(−a x), so the
cost is not quadratic. Each claim holds for any state, data and variances.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import lineax as lx

from radtrax.retrieval.var3d import WhiteningTransform, build_cost_x, build_cost_xi

from ._scalars import claim


PROBLEM = {"variance": (2,), "precision": (2,), "state": (2,), "data": (2,), "a": (2,)}
VARIANCE = ("variance0", "variance1")


def _costs(variance: Any, precision: Any, state: Any, data: Any, a: Any) -> Any:
    """The cost of δx, the cost of ξ, and the transform δx = U ξ between them."""
    background = lx.DiagonalLinearOperator(variance)
    whitening = WhiteningTransform.from_background(background)
    problem = {
        "forward_fn": lambda x: jnp.exp(-a * x)[..., None],
        "obs_inv_variance": precision[None, :, None],
        "background_state": state[None],
        "observation": data[None, :, None],
        "state_shape": (1, 2),
    }
    in_x = build_cost_x(background_op=background, **problem)
    return in_x, build_cost_xi(whitening=whitening, **problem), whitening


@claim(shapes=PROBLEM | {"xi": (2,)}, positive=VARIANCE)
def whitening_keeps_the_cost(xi: Any, **problem: Any) -> Any:
    """J(ξ) = J(δx) at δx = U ξ."""
    in_x, in_xi, whitening = _costs(**problem)
    return in_xi.value(xi) - in_x.value(whitening.apply(xi))


@claim(shapes=PROBLEM | {"xi": (2,), "u": (2,)}, positive=VARIANCE)
def whitening_carries_the_gradient(xi: Any, u: Any, **problem: Any) -> Any:
    """∇J(ξ) = Uᵀ ∇J(δx), so both have the same minimum."""
    in_x, in_xi, whitening = _costs(**problem)
    carried = whitening.project_gradient(in_x.grad(whitening.apply(xi)))
    return u @ (in_xi.grad(xi) - carried)


@claim(shapes={"factor": (3,), "xi": (2,), "gradient": (2,)})
def gradients_go_through_the_transpose(factor: Any, xi: Any, gradient: Any) -> Any:
    """⟨U ξ, g⟩ = ⟨ξ, Uᵀ g⟩ for correlated pixels, where U is not its transpose."""
    lower = jnp.stack([factor[0], jnp.zeros(()), factor[1], factor[2]]).reshape(2, 2)
    whitening = WhiteningTransform(lx.MatrixLinearOperator(lower))
    return whitening.apply(xi) @ gradient - xi @ whitening.project_gradient(gradient)


@claim("variance", positive=("variance",), false=True)
def the_gradients_are_equal(variance: Any) -> Any:
    """Without Uᵀ they are not."""
    flat = {"precision": jnp.zeros(2), "state": jnp.zeros(2), "data": jnp.zeros(2)}
    in_x, in_xi, whitening = _costs(jnp.full(2, variance), a=jnp.zeros(2), **flat)
    xi = jnp.ones(2)
    return (in_xi.grad(xi) - in_x.grad(whitening.apply(xi)))[0]


@claim(shapes={"variance": (2,), "xi": (2,), "u": (2,)}, positive=VARIANCE)
def whitening_undoes_itself(variance: Any, xi: Any, u: Any) -> Any:
    """U⁻¹ U ξ = ξ."""
    background = lx.DiagonalLinearOperator(variance)
    whitening = WhiteningTransform.from_background(background)
    return u @ (whitening.apply_inverse(whitening.apply(xi)) - xi)


@claim(shapes=PROBLEM | {"at": (2,), "u": (2,), "v": (2,)}, positive=VARIANCE)
def the_hessian_is_symmetric(at: Any, u: Any, v: Any, **problem: Any) -> Any:
    """uᵀ H v = vᵀ H u, which conjugate gradients rely on."""
    in_x, _, _ = _costs(**problem)
    return u @ in_x.hvp(at, v) - v @ in_x.hvp(at, u)
