import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.sparse import BCOO

from tacitax import implicit, jacobian, jacobian_sparsity

C = jnp.array([[4.0, 1.0, 0.0], [1.0, 5.0, 1.0], [0.0, 2.0, 6.0]])


def newton(residual):
    """Newton solver for a flat residual, starting from u = 0."""

    def solve(x):
        def step(state):
            u, i = state
            r = residual(u, x)
            return u - jnp.linalg.solve(jax.jacfwd(residual)(u, x), r), i + 1

        def unfinished(state):
            u, i = state
            return (jnp.abs(residual(u, x)).max() > 1e-13) & (i < 30)

        return jax.lax.while_loop(unfinished, step, (jnp.zeros_like(x), 0))[0]

    return solve


def block_residual(u, x):
    return C @ u + 0.1 * u**3 - jnp.sin(x)


def lower_residual(u, x):
    """Each unknown depends on its own input and the previous unknown."""
    return 2 * u + 0.1 * u**3 - x + jnp.concatenate([jnp.zeros(1), u[:-1]])


def finite_difference(fn, x, eps=1e-6):
    cols = [
        (fn(x.at[i].add(eps)) - fn(x.at[i].add(-eps))).ravel() / (2 * eps) for i in range(x.size)
    ]
    return np.stack(cols, axis=1)


def dense_pattern(pattern):
    out = np.zeros(pattern.shape, bool)
    out[np.asarray(pattern.rows), np.asarray(pattern.cols)] = True
    return out


def gmres(matvec, b):
    return jax.scipy.sparse.linalg.gmres(matvec, b, tol=1e-13, atol=1e-13)[0]


block = implicit(newton(block_residual), block_residual)
lower = implicit(newton(lower_residual), lower_residual)
X = jnp.array([0.3, 0.8, 1.2])


@pytest.mark.parametrize("linear_solver", [None, gmres])
@pytest.mark.parametrize("mode", [jax.jacfwd, jax.jacrev])
def test_first_derivatives(mode, linear_solver):
    # C is not symmetric, so a missing transpose would show up in reverse mode.
    f = implicit(newton(block_residual), block_residual, linear_solver=linear_solver)
    np.testing.assert_allclose(mode(f)(X), finite_difference(f, X), atol=1e-8)
    np.testing.assert_allclose(jax.jit(mode(f))(X), mode(f)(X), atol=1e-12)


@pytest.mark.parametrize("linear_solver", [None, gmres])
def test_second_derivatives(linear_solver):
    f = implicit(newton(block_residual), block_residual, linear_solver=linear_solver)

    def objective(x):
        return (f(x) ** 2).sum()

    expected = finite_difference(jax.grad(objective), X)
    np.testing.assert_allclose(jax.hessian(objective)(X), expected, atol=1e-7)
    np.testing.assert_allclose(jax.jacrev(jax.grad(objective))(X), expected, atol=1e-7)


def test_solver_iterations_are_not_differentiated():
    @jax.custom_jvp
    def trap(u):
        return u

    @trap.defjvp
    def trap_jvp(primals, tangents):
        raise AssertionError("differentiated through the solver")

    inner = newton(block_residual)
    f = implicit(lambda x: trap(inner(x)), block_residual)
    jax.jacfwd(f)(X)
    jax.jacrev(f)(X)
    jax.hessian(lambda x: f(x).sum())(X)


def test_pytrees_and_integer_arguments():
    def solve(p, k):
        return {"a": p["x"] / p["y"], "b": p["x"] * k}

    def residual(u, p, k):
        return {"r1": u["a"] * p["y"] - p["x"], "r2": u["b"] - p["x"] * k}

    f = implicit(solve, residual)
    p = {"x": jnp.array([1.0, 2.0]), "y": jnp.array(4.0)}
    grad = jax.grad(lambda p: sum(v.sum() for v in f(p, 3).values()))(p)
    np.testing.assert_allclose(grad["x"], [3.25, 3.25])
    np.testing.assert_allclose(grad["y"], -3.0 / 16)


def test_residual_size_mismatch():
    f = implicit(lambda x: x, lambda u, x: (u - x)[:-1])
    with pytest.raises(ValueError, match="residual has 2 entries"):
        f(X)


@pytest.mark.parametrize("in_axis", [0, 1])
def test_pattern_of_vmapped_blocks(in_axis):
    # As many blocks as states, so the batch axis cannot be inferred from shapes.
    x = jnp.linspace(0.1, 1.5, 9).reshape(3, 3)
    fn = jax.jit(jax.vmap(block, in_axes=in_axis))
    pattern = dense_pattern(jacobian_sparsity(fn, x))
    index = np.arange(9).reshape(3, 3)
    expected = np.zeros((9, 9), bool)
    for k in range(3):
        members = index[k] if in_axis == 0 else index[:, k]
        expected[np.ix_(index[k], members)] = True
    np.testing.assert_array_equal(pattern, expected)


def test_pattern_of_sequential_coupling():
    x = jnp.linspace(0.1, 1.0, 5)
    expected = np.tril(np.ones((5, 5), bool))
    np.testing.assert_array_equal(dense_pattern(jacobian_sparsity(lower, x)), expected)


def test_pattern_needs_row_matching():
    # Equations are listed in the opposite order to the unknowns they determine.
    def residual(u, x):
        return (u - x**2)[::-1]

    f = implicit(lambda x: x**2, residual)
    pattern = dense_pattern(jacobian_sparsity(f, jnp.ones(4)))
    np.testing.assert_array_equal(pattern, np.eye(4, dtype=bool))


def test_pattern_of_nested_solves():
    def outer_residual(u, x):
        return u - jax.vmap(block)(x.reshape(2, 3)).ravel()

    f = implicit(lambda x: jax.vmap(block)(x.reshape(2, 3)).ravel(), outer_residual)
    pattern = dense_pattern(jacobian_sparsity(f, jnp.ones(6)))
    np.testing.assert_array_equal(pattern, np.kron(np.eye(2), np.ones((3, 3))).astype(bool))


def test_pattern_inside_while_loop_is_conservative():
    def fn(x):
        return jax.lax.while_loop(lambda s: s[1] < 2, lambda s: (lower(s[0]), s[1] + 1), (x, 0))[0]

    with pytest.warns(UserWarning, match="while"):
        pattern = jacobian_sparsity(fn, X)
    assert dense_pattern(pattern).all()


@pytest.mark.filterwarnings("error:Implicit solve inside")
@pytest.mark.parametrize("batch_size", [None, 2])
def test_pattern_under_lax_map(batch_size):
    def fn(x):
        return jax.lax.map(lower, x.reshape(5, 3), batch_size=batch_size).ravel()

    x = jnp.linspace(0.1, 1.5, 15)
    expected = np.kron(np.eye(5), np.tril(np.ones((3, 3)))).astype(bool)
    np.testing.assert_array_equal(dense_pattern(jacobian_sparsity(fn, x)), expected)
    jac = jax.jit(jacobian(fn, x, output_format="dense"))
    np.testing.assert_allclose(jac(x), jax.jacfwd(fn)(x), atol=1e-11)


@pytest.mark.filterwarnings("error:Implicit solve inside")
@pytest.mark.parametrize("reverse", [False, True])
def test_pattern_of_scan_with_carry(reverse):
    # Marching: each step's result depends on its own input and on those of earlier steps.
    def fn(x):
        def step(carry, row):
            carry = lower(carry + row)
            return carry, carry

        return jax.lax.scan(step, jnp.zeros(3), x.reshape(4, 3), reverse=reverse)[1].ravel()

    steps = np.tril(np.ones((4, 4)))
    expected = np.kron(steps.T if reverse else steps, np.tril(np.ones((3, 3)))).astype(bool)
    x = jnp.linspace(0.1, 1.5, 12)
    np.testing.assert_array_equal(dense_pattern(jacobian_sparsity(fn, x)), expected)
    np.testing.assert_array_equal(np.abs(np.asarray(jax.jacfwd(fn)(x))) > 1e-12, expected)


@pytest.mark.filterwarnings("error:Implicit solve inside")
def test_fixed_index_array_under_lax_map():
    order = jnp.array([2, 0, 1])
    picked = implicit(lambda x, i: x[i] ** 2, lambda u, x, i: u - x[i] ** 2)
    x = jnp.linspace(0.1, 1.5, 6)
    pattern = jacobian_sparsity(
        lambda x: jax.lax.map(lambda v: picked(v, order), x.reshape(2, 3)).ravel(), x
    )
    expected = np.kron(np.eye(2), np.eye(3)[order]).astype(bool)
    np.testing.assert_array_equal(dense_pattern(pattern), expected)


def test_solve_with_changing_integer_in_scan_is_conservative():
    f = implicit(lambda x, i: x * i, lambda u, x, i: u - x * i)

    def fn(x):
        return jax.lax.map(lambda a: f(*a), (x.reshape(2, 3), jnp.arange(1, 3))).ravel()

    with pytest.warns(UserWarning, match="scan"):
        pattern = jacobian_sparsity(fn, jnp.ones(6))
    assert dense_pattern(pattern).all()


def test_structurally_singular_residual():
    f = implicit(lambda x: x, lambda u, x: jnp.stack([u[0] - x[0], u[0] - x[1]]))
    with pytest.raises(ValueError, match="structurally singular"):
        jacobian_sparsity(f, jnp.ones(2))


def constraint(x):
    """Explicit terms around a batch of implicit solves, like a collocation defect."""
    u = jax.vmap(block)(x.reshape(-1, 3))
    return (u[1:] - u[:-1] * x.reshape(-1, 3)[1:]).ravel()


@pytest.mark.parametrize("mode", [None, "fwd", "rev"])
def test_colored_jacobian(mode):
    x = jnp.linspace(0.1, 1.5, 30)
    exact = jax.jacfwd(constraint)(x)
    covered = dense_pattern(jacobian_sparsity(constraint, x))
    assert not (np.abs(np.asarray(exact)) > 1e-12)[~covered].any()
    jac = jax.jit(jacobian(constraint, x, mode=mode, output_format="dense"))
    np.testing.assert_allclose(jac(x), exact, atol=1e-11)


def scaled(x, scale, shift, index):
    """Constraints with a float array, a pytree and an integer array as parameters."""
    return (scale * constraint(x) + shift["b"])[index]


def test_jacobian_arguments():
    x = jnp.linspace(0.1, 1.5, 12)
    index = jnp.array([4, 0, 7])
    shift = {"b": jnp.zeros(9)}
    jac = jax.jit(jacobian(scaled, x, jnp.zeros(9), shift, index, output_format="dense"))
    for factor in (1.0, -2.5):
        scale = factor * jnp.arange(1.0, 10.0)
        expected = jax.jacfwd(scaled)(x, scale, shift, index)
        np.testing.assert_allclose(jac(x, scale, shift, index), expected, atol=1e-11)


def test_pattern_does_not_depend_on_argument_values():
    x = jnp.linspace(0.1, 1.5, 12)
    shift, index = {"b": jnp.zeros(9)}, jnp.arange(9)
    plain = dense_pattern(jacobian_sparsity(constraint, x))
    for scale in (jnp.zeros(9), jnp.ones(9)):
        pattern = jacobian_sparsity(scaled, x, scale, shift, index)
        np.testing.assert_array_equal(dense_pattern(pattern), plain)


def test_solve_with_parameter_argument():
    def residual(u, x, p):
        return p * u + u**3 - x

    def solve(x, p):
        def step(_, u):
            return u - residual(u, x, p) / (p + 3 * u**2)

        return jax.lax.fori_loop(0, 40, step, x)

    f = implicit(solve, residual)
    assert jacobian_sparsity(f, jnp.ones(5), 0.0).nnz == 5
    np.testing.assert_allclose(
        jacobian(f, jnp.ones(5), 0.0)(jnp.ones(5), 2.0).todense(),
        jax.jacfwd(f)(jnp.ones(5), 2.0),
        atol=1e-12,
    )


def test_bcoo_output():
    x = jnp.linspace(0.1, 1.5, 30)
    result = jax.jit(jacobian(constraint, x))(x)
    assert isinstance(result, BCOO)
    assert result.nse < 30 * 27 / 3
    np.testing.assert_allclose(result.todense(), jax.jacfwd(constraint)(x), atol=1e-11)
