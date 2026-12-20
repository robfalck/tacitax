"""
Sparsity detection that sees through implicit solves.

asdex propagates patterns through a function's jaxpr, which for a solver means its
iterations. Here each solve made by :func:`tacitax.implicit` is replaced, for
detection only, by a simple function with the same pattern. That pattern is found
structurally from the residual.
"""

import contextlib
import warnings
from collections.abc import Callable
from typing import Any

import asdex
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.sparse import BCOO
from jax.extend.core import ClosedJaxpr, Jaxpr, Literal, jaxpr_as_fun
from jax.flatten_util import ravel_pytree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching

from tacitax._implicit import MARKER

# Variables in more equations than this are shared. See _curvature.
_SHARED_LIMIT = 32

# Call-like primitives whose body can be evaluated inline.
_INLINE = {
    "jit",
    "pjit",
    "closed_call",
    "custom_jvp_call",
    "custom_vjp_call",
    "remat2",
    "checkpoint",
}


def jacobian_sparsity(fn: Callable, x: Any, *args: Any) -> asdex.SparsityPattern:
    """
    Detect the Jacobian sparsity of ``fn`` with respect to ``x``.

    Parameters
    ----------
    fn : callable
        Function ``fn(x, *args)``. May call functions made by ``implicit``, directly or
        under ``jit`` and ``vmap``.
    x : pytree of float arrays
        Example input. Only shapes and dtypes are used.
    *args
        Further arguments. The pattern holds for any value of the floating-point ones.
        Others, such as index arrays, are taken as fixed.

    Returns
    -------
    asdex.SparsityPattern
        Pattern over the flattened output and ``x``.
    """
    flat_fn, z, n = _flatten(fn, x, args)
    pattern = asdex.jacobian_sparsity(_substitute(flat_fn, z, curved=False), z)
    rows, cols = np.asarray(pattern.rows), np.asarray(pattern.cols)
    keep = cols < n
    return asdex.SparsityPattern.from_coo(rows[keep], cols[keep], (pattern.shape[0], n))


def jacobian(
    fn: Callable,
    x: Any,
    *args: Any,
    sparsity: asdex.SparsityPattern | None = None,
    mode: str | None = None,
    output_format: str = "bcoo",
) -> Callable[..., Any]:
    """
    Build a colored Jacobian function for ``fn``.

    Each color costs one JVP or VJP, so one linear solve per implicit solve in ``fn``.

    Parameters
    ----------
    fn : callable
        Function ``fn(x, *args)``, differentiated with respect to ``x``.
    x : pytree of float arrays
        Example input fixing the shapes.
    *args
        Example values of the further arguments. See :func:`jacobian_sparsity`.
    sparsity : asdex.SparsityPattern, optional
        Known pattern. Detected when omitted.
    mode : {"fwd", "rev"}, optional
        Differentiation mode. By default the one needing fewer colors.
    output_format : str
        ``"bcoo"`` (default) for a sparse ``BCOO`` matrix, or ``"dense"`` for an array.

    Returns
    -------
    callable
        ``jac(x, *args)`` returning the Jacobian over the flattened output and ``x``. It can
        be jitted.
    """
    _, unravel = ravel_pytree(x)
    if sparsity is None:
        sparsity = jacobian_sparsity(fn, x, *args)
    coloring = asdex.jacobian_coloring_from_sparsity(sparsity, mode=mode)

    def jac(y, *args):
        # asdex ties a coloring to functions of one argument, so bind the others here.
        flat_jac = asdex.jacobian_from_coloring(
            lambda v: ravel_pytree(fn(unravel(v), *args))[0],
            coloring,
            output_format=output_format,
        )
        return flat_jac(ravel_pytree(y)[0])

    return jac


def hessian_sparsity(fn: Callable, x: Any, *args: Any) -> asdex.SparsityPattern:
    """
    Detect the Hessian sparsity of the scalar function ``fn`` with respect to ``x``.

    Curvature inside an implicit solve is taken from its residual, so solves that are
    linear in their inputs add no nonzeros.

    Parameters
    ----------
    fn : callable
        Scalar function ``fn(x, *args)``. May call functions made by ``implicit``.
    x : pytree of float arrays
        Example input. Only shapes and dtypes are used.
    *args
        Further arguments, such as Lagrange multipliers. The pattern holds for any value
        of the floating-point ones. Others, such as index arrays, are taken as fixed.

    Returns
    -------
    asdex.SparsityPattern
        Symmetric pattern over the flattened ``x``.
    """
    flat_fn, z, n = _flatten(fn, x, args)
    scalar_fn = _substitute(lambda z: jnp.squeeze(flat_fn(z)), z, curved=True)
    pattern = asdex.hessian_sparsity(scalar_fn, z)
    rows, cols = np.asarray(pattern.rows), np.asarray(pattern.cols)
    keep = (rows < n) & (cols < n)
    return asdex.SparsityPattern.from_coo(rows[keep], cols[keep], (n, n))


def hessian(
    fn: Callable,
    x: Any,
    *args: Any,
    sparsity: asdex.SparsityPattern | None = None,
    mode: str | None = None,
    output_format: str = "bcoo",
    tril: bool = False,
) -> Callable[..., Any]:
    """
    Build a colored Hessian function for the scalar function ``fn``.

    For a nonlinear program, let ``fn(x, sigma, lam)`` be the Lagrangian.

    Parameters
    ----------
    fn : callable
        Scalar function ``fn(x, *args)``, differentiated with respect to ``x``.
    x : pytree of float arrays
        Example input fixing the shapes.
    *args
        Example values of the further arguments. See :func:`hessian_sparsity`.
    sparsity : asdex.SparsityPattern, optional
        Known symmetric pattern. Detected when omitted.
    mode : {"fwd_over_rev", "rev_over_fwd", "rev_over_rev"}, optional
        How Hessian-vector products are formed.
    output_format : str
        ``"bcoo"`` (default) for a sparse ``BCOO`` matrix, or ``"dense"`` for an array.
    tril : bool
        If True, return only the lower triangle and diagonal, as IPOPT expects. A BCOO
        result then stores only those entries.

    Returns
    -------
    callable
        ``hess(x, *args)`` returning the symmetric Hessian over the flattened ``x``, or its
        lower triangle. It can be jitted.
    """
    _, unravel = ravel_pytree(x)
    if sparsity is None:
        sparsity = hessian_sparsity(fn, x, *args)
    coloring = asdex.hessian_coloring_from_sparsity(sparsity, mode=mode)
    # asdex stores BCOO entries in the order of the coloring's pattern.
    lower = np.flatnonzero(np.asarray(coloring.sparsity.rows) >= np.asarray(coloring.sparsity.cols))

    def hess(y, *args):
        # asdex ties a coloring to functions of one argument, so bind the others here.
        flat_hess = asdex.hessian_from_coloring(
            lambda v: jnp.squeeze(fn(unravel(v), *args)), coloring, output_format=output_format
        )
        h = flat_hess(ravel_pytree(y)[0])
        if not tril:
            return h
        if output_format == "dense":
            return jnp.tril(h)
        return BCOO(
            (h.data[lower], h.indices[lower]),
            shape=h.shape,
            indices_sorted=h.indices_sorted,
            unique_indices=h.unique_indices,
        )

    return hess


def _flatten(fn, x, args):
    """
    Make ``fn(x, *args)`` a flat function of ``x`` and its float arguments together.

    Detection differentiates with respect to both, and the caller drops what belongs to the
    arguments. Held fixed, an argument whose example value is zero could hide a nonzero.

    Returns
    -------
    tuple
        The flat function, its example input, and the size of ``x``, which comes first.
    """
    leaves, treedef = jax.tree.flatten(args)
    varying = [i for i, v in enumerate(leaves) if jnp.issubdtype(jnp.result_type(v), jnp.inexact)]
    z, unravel = ravel_pytree((x, [leaves[i] for i in varying]))

    def flat_fn(z):
        y, values = unravel(z)
        full = list(leaves)
        for i, value in zip(varying, values, strict=True):
            full[i] = value
        return ravel_pytree(fn(y, *treedef.unflatten(full)))[0]

    return flat_fn, z, ravel_pytree(x)[0].size


def _substitute(fn, x, *, curved):
    """Return ``fn`` of a flat array with its implicit solves replaced by surrogates."""
    closed = jax.make_jaxpr(fn)(x)
    replaced = jax.make_jaxpr(lambda v: _eval(closed.jaxpr, closed.consts, [v], curved)[0])(x)
    call = jaxpr_as_fun(replaced)
    return lambda v: call(v)[0]


def _quiet(detect, fn, n):
    """Run an asdex detection on an internal function, whose density is no news to the user."""
    with warnings.catch_warnings():
        if hasattr(asdex, "DensePatternWarning"):
            warnings.simplefilter("ignore", asdex.DensePatternWarning)
        pattern = detect(fn, np.zeros(n, jnp.result_type(float)))
    return np.asarray(pattern.rows), np.asarray(pattern.cols)


def _is_traced(value):
    return isinstance(value, jax.core.Tracer)


def _is_float(value):
    return jnp.issubdtype(value.dtype, jnp.inexact)


def _eval(jaxpr: Jaxpr, consts, args, curved):
    """Evaluate ``jaxpr``, replacing each marked solve by its surrogate."""
    env = dict(zip(jaxpr.constvars, consts, strict=True))
    env.update(zip(jaxpr.invars, args, strict=True))
    _eval_eqns(jaxpr.eqns, env, curved)
    return [_read(env, v) for v in jaxpr.outvars]


def _read(env, atom):
    return atom.val if isinstance(atom, Literal) else env[atom]


def _eval_eqns(eqns, env, curved):
    for eqn in eqns:
        invals = [_read(env, v) for v in eqn.invars]
        if not any(map(_is_traced, invals)):
            # Keep values that do not depend on x concrete, so index arrays stay known.
            with jax.ensure_compile_time_eval():
                outvals = _bind(eqn, invals)
        elif eqn.params.get("name") == MARKER:
            outvals = _solve_surrogate(*_body(eqn), invals, curved)
        elif _contains_marker(eqn):
            outvals = None
            if eqn.primitive.name in _INLINE:
                outvals = _eval(*_body(eqn), invals, curved)
            elif eqn.primitive.name == "scan":
                # A solve may take an integer that is only known while the loop runs.
                with contextlib.suppress(NotImplementedError):
                    outvals = _scan_surrogate(eqn, invals, curved)
            if outvals is None:
                warnings.warn(
                    f"Implicit solve inside '{eqn.primitive.name}': assuming its outputs "
                    "depend on all of its inputs.",
                    stacklevel=2,
                )
                outvals = _dense_surrogate(eqn, invals, curved)
        else:
            outvals = _bind(eqn, invals)
        env.update(zip(eqn.outvars, outvals, strict=True))


def _bind(eqn, invals):
    out = eqn.primitive.bind(*invals, **eqn.primitive.get_bind_params(eqn.params))
    return out if eqn.primitive.multiple_results else [out]


def _sub_jaxprs(eqn):
    for param in eqn.params.values():
        for item in param if isinstance(param, (tuple, list)) else (param,):
            if isinstance(item, ClosedJaxpr):
                yield item.jaxpr, item.consts
            elif isinstance(item, Jaxpr):
                yield item, []


def _body(eqn):
    return next(_sub_jaxprs(eqn))


def _contains_marker(eqn):
    return any(
        inner.params.get("name") == MARKER or _contains_marker(inner)
        for jaxpr, _ in _sub_jaxprs(eqn)
        for inner in jaxpr.eqns
    )


def _solve_surrogate(jaxpr, consts, invals, curved):
    """
    Stand in for a marked solve with a function of the same sparsity.

    The solution becomes ``v = S x``, with ``S`` the pattern of its Jacobian. When
    ``curved``, products of the variables that each residual equation is curved in are
    added to every unknown that depends on that equation. This follows from
    differentiating the residual twice, which gives
    ``d2u = -(dR/du)^-1 (d2R contracted with (du, dx) twice)``.
    """
    barrier = next(eqn for eqn in jaxpr.eqns if jaxpr.outvars[0] in eqn.outvars)
    u_vars = barrier.outvars
    *aux_vars, r_var = jaxpr.outvars[len(u_vars) :]
    # Constants fed to the solve contribute no columns.
    active = [i for i, v in enumerate(invals) if _is_traced(v)]
    if not all(_is_float(invals[i]) for i in active):
        raise NotImplementedError(
            "An implicit solve takes an integer or boolean argument computed from the "
            "differentiated input, so its sparsity cannot be determined."
        )

    # The equations that compute the residual once u is known.
    needed, eqns = {r_var}, []
    for eqn in reversed(jaxpr.eqns):
        if eqn is not barrier and needed.intersection(eqn.outvars):
            eqns.append(eqn)
            needed.update(v for v in eqn.invars if not isinstance(v, Literal))
    eqns.reverse()

    free = [v.aval for v in u_vars] + [invals[i].aval for i in active]
    offsets = np.cumsum([0, *(int(np.prod(a.shape)) for a in free)])
    n_u, n = int(offsets[len(u_vars)]), int(offsets[-1])

    def residual(z, curved):
        parts = [
            z[lo:hi].reshape(a.shape).astype(a.dtype)
            for lo, hi, a in zip(offsets[:-1], offsets[1:], free, strict=True)
        ]
        args = list(invals)
        for i, part in zip(active, parts[len(u_vars) :], strict=True):
            args[i] = part
        env = dict(zip(jaxpr.constvars, consts, strict=True))
        env.update(zip(jaxpr.invars, args, strict=True))
        env.update(zip(u_vars, parts[: len(u_vars)], strict=True))
        _eval_eqns(eqns, env, curved)
        return _read(env, r_var).ravel()

    with jax.ensure_compile_time_eval():
        rows, cols = _quiet(asdex.jacobian_sparsity, lambda z: residual(z, False), n)
        if curved:
            z = np.zeros(n, jnp.result_type(float))
            replaced = jaxpr_as_fun(jax.make_jaxpr(lambda z: residual(z, True))(z))
            eq, a, b = _curvature(lambda z: replaced(z)[0], rows, cols, n)
    u_rows, x_cols = _solution_pattern(rows, cols, n_u)

    x = jnp.concatenate([invals[i].ravel() for i in active])
    u = jnp.zeros(n_u, x.dtype).at[u_rows].add(x[x_cols])
    if curved and eq.size:
        # Which equations each unknown depends on: the pattern of (dR/du)^-1.
        in_a, diag = cols < n_u, np.arange(n_u)
        t_rows, t_cols = _solution_pattern(
            np.concatenate([rows[in_a], diag]), np.concatenate([cols[in_a], n_u + diag]), n_u
        )
        w = jnp.concatenate([u, x])
        c = jnp.zeros(n_u, x.dtype).at[eq].add(w[a] * w[b])
        u = u.at[t_rows].add(c[t_cols])
    u_parts = [
        u[lo:hi].reshape(v.aval.shape).astype(v.aval.dtype)
        for lo, hi, v in zip(offsets[:-1], offsets[1:], u_vars, strict=False)
    ]
    # Auxiliary outputs have no derivative, but their values must look unknown. Given a
    # constant flag, asdex would drop a branch of ``where(converged, u, nan)``.
    unknown = x.sum() > 0
    aux = [jnp.broadcast_to(unknown, v.aval.shape).astype(v.aval.dtype) for v in aux_vars]
    return [*u_parts, *aux, jnp.zeros(r_var.aval.shape, r_var.aval.dtype)]


def _scan_surrogate(eqn, invals, curved):
    """
    Repeat a ``scan``, which includes ``lax.map``, with the solves in its body replaced.

    asdex follows a scan one iteration at a time, so iterations that share nothing stay apart.
    """
    jaxpr, consts = _body(eqn)
    n_const, n_carry, _ = (len(group) for group in eqn.params["ft_in"].unpack())
    # The same in every iteration. Used directly, so that index arrays stay known.
    fixed = invals[:n_const]

    def body(carry, xs):
        outs = [
            jnp.asarray(out, v.aval.dtype) if isinstance(v, Literal) else out
            for v, out in zip(
                jaxpr.outvars, _eval(jaxpr, consts, [*fixed, *carry, *xs], curved), strict=True
            )
        ]
        return outs[:n_carry], outs[n_carry:]

    carry, ys = jax.lax.scan(
        body,
        invals[n_const : n_const + n_carry],
        invals[n_const + n_carry :],
        length=eqn.params["length"],
        reverse=eqn.params["reverse"],
    )
    return [*carry, *ys]


def _dense_surrogate(eqn, invals, curved):
    total = sum(v.sum() for v in invals if _is_traced(v))
    if curved:
        total = total + total * total
    return [jnp.broadcast_to(total, v.aval.shape).astype(v.aval.dtype) for v in eqn.outvars]


def _curvature(residual, rows, cols, n):
    """
    Find the pairs of variables that each residual equation is curved in.

    asdex gives the Hessian pattern of a scalar, so equations that have no variable in
    common are summed and detected together. Variables in many equations, such as a final
    time, would prevent any grouping and are ignored when forming groups. Pairs of two such
    variables are charged to every equation in the group that contains both, which can
    only overestimate.

    Returns
    -------
    tuple of ndarray
        Equation, first variable and second variable of each pair.
    """
    candidates = np.unique(_quiet(asdex.hessian_sparsity, lambda z: residual(z).sum(), n)[0])
    shared = np.bincount(cols, minlength=n) > _SHARED_LIMIT
    members = {}
    for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
        members.setdefault(r, set()).add(c)
    is_candidate, is_shared = set(candidates.tolist()), set(np.flatnonzero(shared).tolist())

    groups = []  # Each is (equations, owner of each unshared variable).
    for eq, variables in members.items():
        if variables.isdisjoint(is_candidate):
            continue
        own = variables - is_shared
        for equations, owner in groups:  # noqa: B007 (used after the loop)
            if owner.keys().isdisjoint(own):
                break
        else:
            equations, owner = [], {}
            groups.append((equations, owner))
        equations.append(eq)
        owner.update(dict.fromkeys(own, eq))

    found = []
    for equations, owner in groups:
        index = np.array(equations)
        pairs = _quiet(asdex.hessian_sparsity, lambda z, i=index: residual(z)[i].sum(), n)
        for a, b in zip(*(p.tolist() for p in pairs), strict=True):
            eq = owner.get(a, owner.get(b))
            for e in equations if eq is None else (eq,):
                if a in members[e] and b in members[e]:
                    found.append((e, a, b))
    return tuple(np.array(found, dtype=int).reshape(-1, 3).T)


def _solution_pattern(rows, cols, n_u):
    """
    Pattern of ``A^-1 B`` from that of ``[A B]``, with ``A`` square of size ``n_u``.

    Matching every unknown to an equation puts a nonzero on each diagonal of A. Then
    unknown i depends on the columns of B in every equation reachable from i in the
    graph of A. Unknowns in one strongly connected component share a pattern.
    """
    in_a = cols < n_u
    a = csr_matrix((np.ones(in_a.sum()), (rows[in_a], cols[in_a])), shape=(n_u, n_u))
    unknown_of = maximum_bipartite_matching(a, perm_type="column")
    if (unknown_of < 0).any():
        raise ValueError(
            "dR/du is structurally singular: no equation determines some of the unknowns."
        )

    a = a.tocoo()
    graph = csr_matrix((np.ones(a.nnz), (unknown_of[a.row], a.col)), shape=(n_u, n_u))
    n_comp, label = connected_components(graph, directed=True, connection="strong")

    direct = [set() for _ in range(n_comp)]
    for r, c in zip(rows[~in_a], cols[~in_a] - n_u, strict=True):
        direct[label[unknown_of[r]]].add(int(c))
    successors = [set() for _ in range(n_comp)]
    predecessors = [set() for _ in range(n_comp)]
    graph = graph.tocoo()
    for i, j in zip(label[graph.row], label[graph.col], strict=True):
        if i != j:
            successors[i].add(int(j))
            predecessors[j].add(int(i))

    # Visit each component after everything it depends on.
    waiting = [len(s) for s in successors]
    ready = [c for c in range(n_comp) if waiting[c] == 0]
    while ready:
        comp = ready.pop()
        for s in successors[comp]:
            direct[comp] |= direct[s]
        for p in predecessors[comp]:
            waiting[p] -= 1
            if waiting[p] == 0:
                ready.append(p)

    out_rows = [np.full(len(direct[label[i]]), i) for i in range(n_u)]
    out_cols = [np.array(sorted(direct[label[i]]), dtype=int) for i in range(n_u)]
    return np.concatenate(out_rows).astype(int), np.concatenate(out_cols).astype(int)
