"""Wrap a solver so JAX differentiates its residual instead of its iterations."""

from collections.abc import Callable
from functools import wraps
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.sparse import BCOO
from jax.flatten_util import ravel_pytree

# Name of the jitted region around each solve. Sparsity detection looks for it in
# the jaxpr. The region returns the leaves of ``u``, any auxiliary leaves, then the flat residual,
# so a (possibly vmapped) solve carries its own matching residual. XLA removes the
# residual as dead code when only ``u`` is used.
MARKER = "tacitax_solve"


def implicit(
    solve: Callable[..., Any],
    residual: Callable[..., Any],
    *,
    drdy: Callable[..., Any] | None = None,
    linear_solver: Callable[[Any, jax.Array], jax.Array] | None = None,
    has_aux: bool = False,
) -> Callable[..., Any]:
    """
    Return a version of ``solve`` differentiated by the implicit function theorem.

    Given ``u = solve(*args)`` with ``residual(u, *args) == 0``, tangents satisfy
    ``(dR/du) du = -(dR/dargs) dargs``. One JVP rule covers forward mode, reverse
    mode and higher derivatives.

    Parameters
    ----------
    solve : callable
        ``solve(*args) -> u``. Must be traceable by JAX, but need not be
        differentiable. Arguments and result may be pytrees.
    residual : callable
        ``residual(u, *args) -> r``, with as many entries as ``u``. Everything to be
        differentiated must be passed in ``args``, not closed over.
    drdy : callable, optional
        ``drdy(u, *args) -> A`` returning dR/du over the flattened residual and solution,
        to replace forward-mode AD of the residual. It must be exact: an approximation
        gives wrong derivatives. ``A`` is a dense array or a ``BCOO`` matrix or, with
        ``linear_solver``, anything with ``shape``, ``@`` and ``.T``. Second derivatives
        differentiate it. ``jacobian(residual, u, *args)`` builds one by coloring, in
        whichever mode needs fewer products.
    linear_solver : callable, optional
        ``linear_solver(A, b) -> x`` on flat vectors, also used for the transposed system.
        ``A`` is the matrix from ``drdy`` if given, and otherwise a function computing
        matrix-vector products. If it stops before converging, derivatives are wrong without
        an error, so return NaN in that case. By default the matrix is dense and LU factored
        once per linearization.
    has_aux : bool
        If True, ``solve`` returns ``(u, aux)`` and so does the result. Use it to report
        convergence, for example ``aux = {"converged": ok, "iterations": i}``. ``aux`` is
        any pytree of arrays. It is never differentiated: its tangents are zero.

    Returns
    -------
    callable
        Function with the signature of ``solve``. Its derivatives are only as
        accurate as the solve is converged.
    """

    def solve_and_residual(*args):
        u, aux = solve(*args) if has_aux else (solve(*args), None)
        # The barrier gives ``u`` its own variables even if solve returns an input, and
        # lets sparsity detection tell ``u`` from ``aux``.
        u = jax.lax.optimization_barrier(u)
        r = ravel_pytree(residual(u, *args))[0]
        n_u = sum(leaf.size for leaf in jax.tree.leaves(u))
        if r.size != n_u:
            raise ValueError(f"residual has {r.size} entries but the solution has {n_u}.")
        return u, aux, r

    solve_and_residual.__name__ = solve_and_residual.__qualname__ = MARKER
    marked = jax.jit(solve_and_residual)

    @jax.custom_jvp
    def call(*args):
        return marked(*args)[:2]

    @call.defjvp
    def call_jvp(primals, tangents):
        u, aux = call(*primals)
        u_flat, unravel = ravel_pytree(u)

        def r_of_u(v):
            return ravel_pytree(residual(unravel(v), *primals))[0]

        def r_of_args(*args):
            return ravel_pytree(residual(u, *args))[0]

        b = -jax.jvp(r_of_args, primals, tangents)[1]
        if drdy is not None:
            a = drdy(u, *primals)
            if jnp.ndim(a) == 0:
                a = jnp.reshape(a, (1, 1))
            if a.shape != (b.size, b.size):
                raise ValueError(f"drdy returned shape {a.shape}, expected {(b.size, b.size)}.")
            if linear_solver is not None:
                du = _matrix_solve(linear_solver, a, b)
            else:
                du = _dense_solve(a.todense() if isinstance(a, BCOO) else a, b)
        elif linear_solver is None:
            du = _dense_solve(jax.jacfwd(r_of_u)(u_flat), b)
        else:
            du = jax.lax.custom_linear_solve(
                lambda v: jax.jvp(r_of_u, (u_flat,), (v,))[1],
                b,
                solve=linear_solver,
                transpose_solve=linear_solver,
            )
        return (u, aux), (unravel(du), jax.tree.map(_zero_tangent, aux))

    @wraps(solve)
    def wrapped(*args):
        u, aux = call(*args)
        return (u, aux) if has_aux else u

    return wrapped


def _zero_tangent(value):
    if jnp.issubdtype(value.dtype, jnp.inexact):
        return jnp.zeros_like(value)
    return np.zeros(value.shape, jax.dtypes.float0)


def _matrix_solve(linear_solver, a, b):
    """Solve ``a x = b`` with a user's solver, which is never differentiated itself."""
    fixed = jax.lax.stop_gradient(a)
    return jax.lax.custom_linear_solve(
        lambda v: a @ v,
        b,
        solve=lambda _, rhs: linear_solver(fixed, rhs),
        transpose_solve=lambda _, rhs: linear_solver(fixed.T, rhs),
    )


def _dense_solve(a, b):
    """Solve ``a x = b``, sharing one LU between all right-hand sides and the transpose."""
    # custom_linear_solve differentiates the matvec, never the factorization.
    lu = jax.scipy.linalg.lu_factor(jax.lax.stop_gradient(a))
    return jax.lax.custom_linear_solve(
        lambda v: jnp.dot(a, v),
        b,
        solve=lambda _, rhs: jax.scipy.linalg.lu_solve(lu, rhs),
        transpose_solve=lambda _, rhs: jax.scipy.linalg.lu_solve(lu, rhs, trans=1),
    )
