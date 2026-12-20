# Implicit solves

`implicit(solve, residual)` returns a function that behaves like `solve` and is
differentiated through `residual`.

```python
import jax
import jax.numpy as jnp
from tacitax import implicit


def residual(u, x, p):
    return p * u + u**3 - x


def solve(x, p):
    def step(_, u):
        return u - residual(u, x, p) / (p + 3 * u**2)

    return jax.lax.fori_loop(0, 30, step, jnp.zeros_like(x))


f = implicit(solve, residual)
with jax.enable_x64(True):
    x = jnp.linspace(0.1, 1.0, 4)
    jax.grad(lambda p: f(x, p).sum())(2.0).shape  # => ()
```

## The rules

1. **`solve(*args)` returns `u`**, and `residual(u, *args)` takes the same arguments after `u`.
2. **The residual has as many entries as `u`**, and is zero at the solution.
3. **Everything you differentiate with respect to is an argument.** See below.
4. **`solve` must be traceable by JAX.** Use `lax.while_loop` or `lax.fori_loop`. A Python
   `while` that tests an array value raises an error.
5. **The solve must converge.** Derivatives are only as accurate as the solution. Nothing
   warns you otherwise, so [return a flag](#reporting-convergence).

`u` and the arguments can be arrays or any pytree of arrays, such as dictionaries. Integer
arguments are allowed, and have no derivative.

`solve` itself is never differentiated, so it may use operations that have no derivative.

## Pass parameters, don't capture them

**Don't do this.** Here `p` is captured from the surrounding function. `implicit` cannot see it,
so differentiating with respect to `p` fails:

```python
def captured(p):
    g = implicit(lambda x: solve(x, p), lambda u, x: residual(u, x, p))
    return g(x).sum()


with jax.enable_x64(True):
    try:
        jax.grad(captured)(2.0)
    except jax.errors.UnexpectedTracerError:
        print("p must be an argument")
```

**Do this instead.** Make `p` an argument of both the solver and the residual, and pass it in the
call:

```python
def passed(p):
    g = implicit(lambda x, p: solve(x, p), lambda u, x, p: residual(u, x, p))
    return g(x, p).sum()


with jax.enable_x64(True):
    slope = (passed(2.0 + 1e-6) - passed(2.0 - 1e-6)) / 2e-6
    bool(jnp.allclose(jax.grad(passed)(2.0), slope))  # => True
```

The lambdas are only there to show the difference. `solve` and `residual` already take `p`, so
`implicit(solve, residual)` is the same.

Constants that you never differentiate with respect to may be captured.

## Reporting convergence

With `has_aux=True` the solver returns `(u, aux)`, and so does the wrapped function. `aux` can
be any pytree of arrays.

```python
def solve_checked(x, p):
    def unfinished(state):
        u, i = state
        return (jnp.abs(residual(u, x, p)).max() > 1e-12) & (i < 20)

    def step(state):
        u, i = state
        return u - residual(u, x, p) / (p + 3 * u**2), i + 1

    u, i = jax.lax.while_loop(unfinished, step, (jnp.zeros_like(x), 0))
    return u, {"converged": jnp.abs(residual(u, x, p)).max() < 1e-10, "iterations": i}


g = implicit(solve_checked, residual, has_aux=True)
with jax.enable_x64(True):
    u, aux = jax.jit(g)(x, 2.0)
    bool(aux["converged"])  # => True
```

Under `vmap` there is one flag per solve. Compiled code cannot raise an exception based on a
value, so check the flag after the call returns:

```python
with jax.enable_x64(True):
    u, aux = jax.vmap(g, (0, None))(x.reshape(2, 2), 2.0)
    if not aux["converged"].all():
        raise RuntimeError("some solves did not converge")
```

`aux` is never differentiated: its tangents are zero, even for floating-point entries.

When computing a Jacobian directly, use JAX's own `has_aux`:

```python
with jax.enable_x64(True):
    jac, aux = jax.jacfwd(g, has_aux=True)(x, 2.0)
    jac.shape  # => (4, 4)
```

## Starting guesses

A guess is another argument. The residual accepts it and ignores it, so its derivative is
zero:

```python
def solve_from(x, p, guess):
    def step(_, u):
        return u - residual(u, x, p) / (p + 3 * u**2)

    return jax.lax.fori_loop(0, 30, step, guess)


warm = implicit(solve_from, lambda u, x, p, guess: residual(u, x, p))
with jax.enable_x64(True):
    bool((jax.jacfwd(warm, argnums=2)(x, 2.0, x) == 0).all())  # => True
```

## Many small solves

By default the derivative rule forms the residual's Jacobian with respect to `u` as a dense
matrix and factors it once. That suits small systems. If your problem is many independent
blocks, such as one per collocation node, wrap **one** block and `vmap` it. Treating them as a
single large system would factor one large, mostly empty matrix.

## Large systems

Pass `linear_solver` to avoid forming the matrix. It receives a function computing the
matrix-vector product, and a right-hand side. It is also used for the transposed system in
reverse mode.

**An iterative solver that stops early gives wrong derivatives without any error.** JAX's `gmres`
doesn't report whether it converged, so check the result yourself. This one returns NaN if the
error left in the equations is too large:

```python
def gmres(matvec, b):
    v, _ = jax.scipy.sparse.linalg.gmres(matvec, b, tol=1e-12, atol=1e-12)
    converged = jnp.linalg.norm(matvec(v) - b) <= 1e-8 * jnp.linalg.norm(b)
    return jnp.where(converged, v, jnp.nan)


large = implicit(solve, residual, linear_solver=gmres)
with jax.enable_x64(True):
    bool(jnp.allclose(jax.jacrev(large)(x, 2.0), jax.jacrev(f)(x, 2.0)))  # => True
```

These tolerances need 64-bit numbers. Loosen them for 32-bit, or every result may be NaN.

Large systems usually need a preconditioner to converge, which `gmres` takes as `M`. In reverse
mode it has to suit the transposed system too. If you can't find a good one, use a
[sparse direct solver](#sparse-direct-solvers) instead.

This affects derivatives only. How `solve` does its own linear algebra is up to you.

## Supplying dR/du

By default $\partial R/\partial u$ comes from forward-mode AD of the residual, one product per
unknown. Pass `drdy` to provide it yourself, as in ImplicitAD.jl. It takes the same arguments
as the residual:

```python
def drdy(u, x, p):
    return jnp.diag(p + 3 * u**2)


analytic = implicit(solve, residual, drdy=drdy)
with jax.enable_x64(True):
    bool(jnp.allclose(jax.jacrev(analytic)(x, 2.0), jax.jacrev(f)(x, 2.0)))  # => True
```

If the matrix is sparse, `jacobian` can build `drdy` for you, with one product per color:

```python
from tacitax import jacobian

with jax.enable_x64(True):
    colored = implicit(solve, residual, drdy=jacobian(residual, x, x, 2.0))
    bool(jnp.allclose(jax.jacrev(colored)(x, 2.0), jax.jacrev(f)(x, 2.0)))  # => True
```

Combined with `linear_solver`, the solver receives your matrix in place of the matrix-vector
function, and its transpose in reverse mode. That lets you exploit structure:

```python
def diagonal_solve(A, b):
    return b / jnp.diag(A)


fast = implicit(solve, residual, drdy=drdy, linear_solver=diagonal_solve)
with jax.enable_x64(True):
    bool(jnp.allclose(jax.jacrev(fast)(x, 2.0), jax.jacrev(f)(x, 2.0)))  # => True
```

The matrix may then be anything with `shape`, `@` and `.T`. With `drdy=jacobian(...)`, the solver
receives a sparse `BCOO` matrix.

### Sparse direct solvers

A direct solver has no iterations to converge. JAX's own `spsolve` can't be batched, so it fails
under `jax.jacfwd` and `jax.jacrev`. SciPy's works through a callback, which runs on the CPU:

```python
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve


def sparse_direct(A, b):
    def host(data, indices, b):
        matrix = csc_matrix((data, np.asarray(indices).T), shape=(b.size, b.size))
        return spsolve(matrix, np.asarray(b))

    return jax.pure_callback(host, b, A.data, A.indices, b, vmap_method="sequential")


with jax.enable_x64(True):
    direct = implicit(
        solve, residual, drdy=jacobian(residual, x, x, 2.0), linear_solver=sparse_direct
    )
    bool(jnp.allclose(jax.jacrev(direct)(x, 2.0), jax.jacrev(f)(x, 2.0)))  # => True
```

This version factors the matrix again for each right-hand side.

### Forward or reverse?

$\partial R/\partial u$ is square, so without sparsity both modes need one product per unknown,
and forward products are usually cheaper. Reverse wins when a few equations involve many
unknowns, such as a total or a balance. `jacobian` then chooses reverse by itself:

```python
def balance(u, x):
    r = 3 * u + 0.1 * u**3 - x
    return r.at[0].add(0.1 * (u[1:] ** 2).sum())


def solve_balance(x):
    def step(_, u):
        return u - jnp.linalg.solve(jax.jacfwd(balance)(u, x), balance(u, x))

    return jax.lax.fori_loop(0, 15, step, x / 3)


with jax.enable_x64(True):
    y = jnp.linspace(0.1, 1.0, 30)
    h = implicit(solve_balance, balance, drdy=jacobian(balance, y, y))
    jax.jacrev(h)(y).shape  # => (30, 30)
```

Here reverse needs 2 products and forward needs 30. To use reverse without coloring, pass
`drdy=jax.jacrev(residual)`, which works when `u` and the residual are flat arrays.

This choice only affects how the matrix is built. It is separate from how you differentiate
the solve: `jax.grad` and `jax.jacrev` always use one transposed solve per output, followed by
a reverse product through the residual.

### Residuals with a `custom_vjp`

JAX cannot apply forward mode to a function that uses `jax.custom_vjp`. By default a residual
containing one raises a `TypeError` in both modes, because the derivative rule starts in
forward mode. With a reverse-mode `drdy`, reverse mode works and forward mode still fails:

```python
@jax.custom_vjp
def reverse_only(u, x):
    return balance(u, x)


reverse_only.defvjp(
    lambda u, x: (balance(u, x), (u, x)),
    lambda saved, g: jax.vjp(balance, *saved)[1](g),
)

k = implicit(solve_balance, reverse_only, drdy=jax.jacrev(reverse_only))
with jax.enable_x64(True):
    bool(jnp.allclose(jax.jacrev(k)(y), jax.jacrev(h)(y)))  # => True
```

If you can, define the rule with `jax.custom_jvp` instead. It supports both modes and needs no
`drdy`.

Sparsity detection ignores custom rules, which
[can make a pattern wrong](sparse-derivatives.md#custom-derivative-rules-can-be-missed).

### Accuracy

**`drdy` must be exact.** An approximate matrix may be fine inside a solver, but here it gives
wrong derivatives without warning. Second derivatives also differentiate `drdy`, so write it in
JAX.
