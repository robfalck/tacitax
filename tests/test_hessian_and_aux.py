import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

from tacitax import hessian, hessian_sparsity, implicit, jacobian_sparsity

M = jnp.array([[4.0, 1.0, 0.5], [1.0, 5.0, 1.0], [0.2, 2.0, 6.0]])


def newton(residual, n, limit=40, has_aux=False):
    def solve(*args):
        def r(u):
            return residual(u, *args)

        def unfinished(state):
            return (jnp.abs(r(state[0])).max() > 1e-13) & (state[1] < limit)

        def step(state):
            u, i = state
            return u - jnp.linalg.solve(jax.jacfwd(r)(u), r(u)), i + 1

        u, i = jax.lax.while_loop(unfinished, step, (jnp.zeros(n), 0))
        error = jnp.abs(r(u)).max()
        aux = {"converged": error < 1e-10, "iterations": i, "error": error}
        return (u, aux) if has_aux else u

    return implicit(solve, residual, has_aux=has_aux)


def cubic(u, x):
    return M @ u + 0.1 * u**3 - x


linear = newton(lambda u, x: M @ u - x, 3)
curved = newton(cubic, 3)


def as_dense(pattern):
    out = np.zeros(pattern.shape, bool)
    out[np.asarray(pattern.rows), np.asarray(pattern.cols)] = True
    return out


def true_pattern(fn, n, *args):
    """Union of the numerical Hessian patterns at a few random points."""
    rng = np.random.default_rng(0)
    hess = jax.jit(jax.hessian(fn))
    out = np.zeros((n, n), bool)
    for _ in range(3):
        h = np.abs(np.asarray(hess(jnp.asarray(0.3 + 0.5 * rng.random(n)), *args)))
        out |= h > 1e-9 * max(1.0, h.max())
    return out


def brachistochrone(segments, nodes=3):
    """Lagrangian with each Radau segment solved for its node states, and an example point."""
    basis = np.polynomial.legendre.Legendre.basis
    tau = np.concatenate([[-1.0], np.sort((basis(nodes) - basis(nodes - 1)).roots().real)])
    diff = np.zeros((nodes + 1, nodes + 1))
    for j in range(nodes + 1):
        others = np.delete(tau, j)
        diff[:, j] = (np.poly1d(others, r=True) / np.prod(tau[j] - others)).deriv()(tau)
    diff = jnp.asarray(diff[1:])

    def defect(u, start, theta, h):
        states = u.reshape(nodes, 3)
        v = states[:, 2]
        rates = jnp.stack([v * jnp.sin(theta), -v * jnp.cos(theta), 9.8 * jnp.cos(theta)], 1)
        return (diff @ jnp.concatenate([start[None], states]) - 0.5 * h * rates).ravel()

    segment = newton(defect, 3 * nodes)

    def lagrangian(x, lam):
        starts = x[: 3 * segments].reshape(segments, 3)
        theta = x[3 * segments : -1].reshape(segments, nodes)
        u = jax.vmap(segment, (0, 0, None))(starts, theta, x[-1] / segments)
        return x[-1] + lam @ (u[:-1, -3:] - starts[1:]).ravel()

    n = 3 * segments + segments * nodes + 1
    return lagrangian, jnp.linspace(0.3, 0.8, n), jnp.linspace(0.5, 1.5, 3 * (segments - 1))


def test_linear_solves_have_no_curvature():
    def fn(x):
        return jax.vmap(linear)(x.reshape(5, 3)).sum()

    assert not as_dense(hessian_sparsity(fn, jnp.ones(15))).any()


def test_vmapped_curved_solves_do_not_couple():
    def fn(x):
        return jax.jit(jax.vmap(curved))(x.reshape(5, 3)).sum()

    expected = np.kron(np.eye(5), np.ones((3, 3))).astype(bool)
    np.testing.assert_array_equal(as_dense(hessian_sparsity(fn, jnp.ones(15))), expected)


def test_only_the_curved_input_is_curved():
    def residual(u, x):
        return jnp.stack([4 * u[0] + u[1] - x[0], u[0] + 5 * u[1] - x[1] - x[2] ** 2])

    f = newton(residual, 2)
    expected = np.zeros((3, 3), bool)
    expected[2, 2] = True
    np.testing.assert_array_equal(
        as_dense(hessian_sparsity(lambda x: f(x).sum(), jnp.ones(3))), expected
    )


def test_curvature_reaches_dependent_unknowns():
    # u0 is curved in x0 and u1 is linear in u0, so both are curved in x0 alone.
    def residual(u, x):
        return jnp.stack([u[0] - x[0] ** 2, u[1] - u[0] - x[1], u[2] - x[2]])

    f = newton(residual, 3)
    expected = np.zeros((3, 3), bool)
    expected[0, 0] = True
    for i in range(2):
        pattern = as_dense(hessian_sparsity(lambda x, i=i: f(x)[i], jnp.ones(3)))
        np.testing.assert_array_equal(pattern, expected)


def test_nested_solves():
    def residual(u, x):
        return 3 * u + 0.1 * linear(u) - x * jnp.stack([1.0, 1.0, x[0]])

    f = newton(residual, 3)

    def fn(x):
        return f(x).sum()

    expected = np.zeros((3, 3), bool)
    expected[0, 2] = expected[2, 0] = True
    np.testing.assert_array_equal(as_dense(hessian_sparsity(fn, jnp.ones(3))), expected)
    np.testing.assert_array_equal(true_pattern(fn, 3), expected)


def test_curved_solve_nested_in_linear_residual():
    f = newton(lambda u, x: 3 * u - curved(x), 3)
    assert as_dense(hessian_sparsity(lambda x: f(x).sum(), jnp.ones(3))).all()


def test_cond_is_conservative():
    def fn(x):
        return jax.lax.cond(x[0] > 0, linear, lambda x: x, x).sum()

    with pytest.warns(UserWarning, match="cond"):
        pattern = hessian_sparsity(fn, jnp.ones(3))
    assert as_dense(pattern).all()


# Curved in its second input only, through an unknown that the first one uses.
one_way = newton(lambda u, x: jnp.stack([3 * u[0] + u[1] - x[0], 2 * u[1] + u[1] ** 3 - x[1]]), 2)


@pytest.mark.filterwarnings("error:Implicit solve inside")
@pytest.mark.parametrize("solve", [linear, curved, one_way], ids=["linear", "curved", "one_way"])
def test_lax_map_matches_vmap(solve):
    n = 2 if solve is one_way else 3

    def mapped(x, lam):
        return lam @ jax.lax.map(solve, x.reshape(4, n)).ravel()

    def batched(x, lam):
        return lam @ jax.vmap(solve)(x.reshape(4, n)).ravel()

    x, lam = jnp.linspace(0.2, 1.0, 4 * n), jnp.arange(1.0, 4 * n + 1)
    pattern = as_dense(hessian_sparsity(mapped, x, lam))
    np.testing.assert_array_equal(pattern, as_dense(hessian_sparsity(batched, x, lam)))
    np.testing.assert_array_equal(pattern, true_pattern(mapped, 4 * n, lam))


@pytest.mark.filterwarnings("error:Implicit solve inside")
def test_lax_map_with_aux():
    f = newton(cubic, 3, has_aux=True)

    def fn(x):
        u, aux = jax.lax.map(f, x.reshape(4, 3))
        return jnp.where(aux["converged"][:, None], u, jnp.nan).ravel()

    expected = np.kron(np.eye(4), np.ones((3, 3))).astype(bool)
    np.testing.assert_array_equal(as_dense(jacobian_sparsity(fn, jnp.ones(12))), expected)


@pytest.mark.filterwarnings("error:Implicit solve inside")
def test_curvature_of_scan_with_carry():
    def fn(x):
        def step(carry, row):
            carry = one_way(carry + row)
            return carry, carry[0]

        return jax.lax.scan(step, jnp.zeros(2), x.reshape(3, 2))[1].sum()

    missed = true_pattern(fn, 6) & ~as_dense(hessian_sparsity(fn, jnp.ones(6)))
    assert not missed.any()


@pytest.mark.parametrize("seed", range(8))
def test_random_systems_miss_nothing(seed):
    """Random sparse polynomial residuals with shuffled equations and a shared input."""
    rng = np.random.default_rng(seed)
    n_u, n_x = 7, 6
    a = (rng.random((n_u, n_u)) < 0.15) * rng.uniform(0.1, 0.4, (n_u, n_u))
    np.fill_diagonal(a, 4.0)
    b = (rng.random((n_u, n_x)) < 0.3) * rng.uniform(0.5, 1.0, (n_u, n_x))
    terms = [
        (e, *rng.integers(0, n_u + n_x, 2), rng.uniform(0.1, 0.3))
        for e in rng.choice(n_u, 4, replace=False)
    ]
    order = rng.permutation(n_u)
    weights = jnp.asarray((rng.random(n_u) < 0.6) * rng.uniform(0.5, 1.0, n_u))

    def residual(u, x):
        w = jnp.concatenate([u, x])
        r = jnp.asarray(a) @ u - jnp.asarray(b) @ x
        for e, i, j, coef in terms:
            r = r.at[e].add(coef * w[i] * w[j])
        return r[order]

    f = newton(residual, n_u)

    def fn(x):
        return weights @ f(x)

    missed = true_pattern(fn, n_x) & ~as_dense(hessian_sparsity(fn, jnp.ones(n_x)))
    assert not missed.any()


def test_condensed_brachistochrone():
    fn, x, lam = brachistochrone(8)
    found = as_dense(hessian_sparsity(fn, x, lam))
    true = true_pattern(fn, x.size, lam)
    assert not (true & ~found).any()
    assert found.sum() <= 1.2 * true.sum()


def test_shared_variables_stay_sparse():
    # The segment length enters more equations than the sharing limit.
    fn, x, lam = brachistochrone(12)
    found = as_dense(hessian_sparsity(fn, x, lam))
    true = true_pattern(fn, x.size, lam)
    assert not (true & ~found).any()
    assert found.sum() <= 1.2 * true.sum()


def test_pattern_does_not_depend_on_multiplier_values():
    fn, x, lam = brachistochrone(4)
    expected = as_dense(hessian_sparsity(fn, x, lam))
    np.testing.assert_array_equal(as_dense(hessian_sparsity(fn, x, 0 * lam)), expected)


@pytest.mark.parametrize("mode", [None, "fwd_over_rev", "rev_over_fwd", "rev_over_rev"])
def test_colored_hessian(mode):
    fn, x, lam = brachistochrone(6)
    hess = jax.jit(hessian(fn, x, lam, mode=mode, output_format="dense"))
    for scale in (1.0, -2.0):
        expected = jax.hessian(fn)(x, scale * lam)
        np.testing.assert_allclose(hess(x, scale * lam), expected, atol=1e-9)


def test_bcoo_hessian_and_pytree_input():
    def fn(p):
        return (curved(p["a"]) * p["b"]).sum()

    p = {"a": jnp.array([0.3, 0.5, 0.7]), "b": jnp.array([1.0, 2.0, 3.0])}
    result = jax.jit(hessian(fn, p))(p)
    assert isinstance(result, BCOO)
    expected = jax.hessian(lambda z: fn({"a": z[:3], "b": z[3:]}))(
        jnp.concatenate([p["a"], p["b"]])
    )
    np.testing.assert_allclose(result.todense(), expected, atol=1e-11)


@pytest.mark.parametrize("output_format", ["dense", "bcoo"])
def test_lower_triangle(output_format):
    fn, x, lam = brachistochrone(4)
    pattern = hessian_sparsity(fn, x, lam)
    hess = jax.jit(hessian(fn, x, lam, sparsity=pattern, output_format=output_format, tril=True))
    result = hess(x, lam)
    if output_format == "bcoo":
        rows, cols = np.asarray(result.indices).T
        assert (rows >= cols).all()
        assert result.nse == np.tril(as_dense(pattern)).sum()
        result = result.todense()
    np.testing.assert_allclose(result, np.tril(jax.hessian(fn)(x, lam)), atol=1e-11)


def test_converged_flag_is_per_solve_under_jit_and_vmap():
    f = newton(cubic, 3, limit=4, has_aux=True)
    x = jnp.stack([jnp.full(3, 0.1), jnp.full(3, 500.0)])
    u, aux = jax.jit(jax.vmap(f))(x)
    np.testing.assert_array_equal(aux["converged"], [True, False])
    assert aux["iterations"][0] < 4
    assert aux["iterations"][1] == 4
    np.testing.assert_allclose(u[0], curved(x[0]), atol=1e-12)


def test_aux_does_not_change_derivatives():
    f = newton(cubic, 3, has_aux=True)
    x = jnp.array([0.3, 0.8, 1.2])
    for diff in (jax.jacfwd, jax.jacrev):
        jac, aux = diff(f, has_aux=True)(x)
        np.testing.assert_allclose(jac, diff(curved)(x), atol=1e-12)
        assert aux["converged"]
    np.testing.assert_allclose(
        jax.hessian(lambda x: f(x)[0].sum())(x),
        jax.hessian(lambda x: curved(x).sum())(x),
        atol=1e-11,
    )
    batched = jax.vmap(jax.jacfwd(f, has_aux=True))(jnp.stack([x, 2 * x]))[0]
    np.testing.assert_allclose(batched[1], jax.jacfwd(curved)(2 * x), atol=1e-12)


def test_float_aux_has_zero_derivative():
    f = newton(cubic, 3, has_aux=True)
    x = jnp.array([0.3, 0.8, 1.2])
    np.testing.assert_array_equal(jax.jacfwd(lambda x: f(x)[1]["error"])(x), np.zeros(3))


def test_branching_on_converged_keeps_the_pattern():
    f = newton(cubic, 3, has_aux=True)

    def fn(x):
        u, aux = jax.vmap(f)(x.reshape(2, 3))
        ok = aux["converged"][:, None]
        return jnp.where(ok, u, jnp.nan).ravel(), jnp.where(ok, jnp.nan, u).ravel()

    expected = np.kron(np.eye(2), np.ones((3, 3))).astype(bool)
    for i in range(2):
        jac = jacobian_sparsity(lambda x, i=i: fn(x)[i], jnp.ones(6))
        hess = hessian_sparsity(lambda x, i=i: fn(x)[i].sum(), jnp.ones(6))
        np.testing.assert_array_equal(as_dense(jac), expected)
        np.testing.assert_array_equal(as_dense(hess), expected)
