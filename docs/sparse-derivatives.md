# Sparse derivatives

| Function | Returns |
|---|---|
| `jacobian_sparsity(fn, x, *args)` | The Jacobian's pattern |
| `jacobian(fn, x, *args)` | A function computing the Jacobian |
| `hessian_sparsity(fn, x, *args)` | The Hessian's pattern, for scalar `fn` |
| `hessian(fn, x, *args)` | A function computing the Hessian |

All of them also work on functions with no implicit solves.

The examples below use 50 independent two-state solves:

```python
import jax
import jax.numpy as jnp
from tacitax import hessian, implicit, jacobian, jacobian_sparsity


def residual(u, x):
    return jnp.array([4 * u[0] + u[1] - x[0], u[0] + 5 * u[1] + u[1] ** 3 - x[1]])


def solve(x):
    def step(_, u):
        return u - jnp.linalg.solve(jax.jacfwd(residual)(u, x), residual(u, x))

    return jax.lax.fori_loop(0, 10, step, jnp.zeros(2))


f = implicit(solve, residual)


def constraints(x):
    u = jax.vmap(f)(x.reshape(50, 2))
    return (u[:-1, 0] - u[1:, 1]) * x[:49]


with jax.enable_x64(True):
    x = jnp.linspace(0.1, 1.0, 100)
```

## Jacobians

```python
with jax.enable_x64(True):
    pattern = jacobian_sparsity(constraints, x)
    pattern.shape  # => (49, 100)

    jac = jax.jit(jacobian(constraints, x, sparsity=pattern))
    jac(x).shape  # => (49, 100)
```

The example `x` supplies only shapes and data types. Detection runs once, when `jacobian` is
called. If you omit `sparsity`, the pattern is detected for you.

`x` can be a pytree. Rows and columns then follow the order of the flattened arrays.

By default `jacobian` chooses forward or reverse mode, whichever needs fewer products. Set
`mode="fwd"` or `mode="rev"` to decide yourself.

## Hessians

`fn` must return a scalar:

```python
def lagrangian(x, sigma, lam):
    return sigma * (x**2).sum() + lam @ constraints(x)


with jax.enable_x64(True):
    lam = jnp.ones(49)
    hess = jax.jit(hessian(lagrangian, x, 1.0, lam))
    hess(x, 1.0, 2 * lam).shape  # => (100, 100)
```

A solve that is linear in its inputs adds no curvature of its own.

Use `tril=True` for only the lower triangle, as IPOPT expects.

## Parameters

Both kinds of derivative are taken with respect to the first argument. Further arguments are
passed through, so one compiled function serves every set of multipliers, as above, or of
model parameters:

```python
def scaled(x, scale):
    return scale * constraints(x)


with jax.enable_x64(True):
    jac = jax.jit(jacobian(scaled, x, 0.0))
    bool(jnp.allclose(jac(x, 3.0).todense(), 3.0 * jax.jacfwd(constraints)(x)))  # => True
```

The pattern holds for every value of the floating-point arguments, even though the example
here is zero. Integer and boolean arguments often define structure, so they are held at their
example values. If you change one, build the function again.

## Output formats

`output_format="bcoo"`, the default, returns a
`jax.experimental.sparse.BCOO` matrix holding only the pattern's entries:

```python
with jax.enable_x64(True):
    jac = jax.jit(jacobian(constraints, x))
    J = jac(x)
    rows, cols = J.indices.T
    J.data.shape == rows.shape  # => True
```

The entries come in the same order on every call, so you can read `rows` and `cols` once and
afterwards copy only `J.data`. It multiplies vectors with `J @ v`, and `J.todense()` gives an
ordinary array.

Use `output_format="dense"` to get an ordinary array directly, which suits small problems and
`jnp.linalg`. The number of products is the same.

## Captured values are part of the pattern

Detection treats captured values as fixed constants. A captured value of **zero** removes the
entries it multiplies, and the pattern is then wrong for any other value:

```python
scale = 0.0
with jax.enable_x64(True):
    jacobian_sparsity(lambda x: scale * x, x).nnz  # => 0
```

Pass such values as [arguments](#parameters) instead, which avoids the problem.

## Custom derivative rules can be missed

**Warning: this can give wrong derivatives without any error.** asdex follows the operations of
a function and ignores rules set with `jax.custom_jvp` or `jax.custom_vjp`. If a rule has a
nonzero derivative where the function's own operations do not, the pattern misses it. This
applies inside a residual as well as outside it.

The usual case is a function given a smooth derivative it doesn't really have, such as rounding:

```python
@jax.custom_jvp
def smooth_round(x):
    return jnp.round(x)


smooth_round.defjvp(lambda primals, tangents: (smooth_round(*primals), tangents[0]))

rounded = implicit(lambda x: smooth_round(x) / 2, lambda u, x: 2 * u - smooth_round(x))
with jax.enable_x64(True):
    y = jnp.array([0.2, 1.7])
    jax.jacfwd(rounded)(y).tolist()  # => [[0.5, 0.0], [0.0, 0.5]]
    jacobian(rounded, y)(y).todense().tolist()  # => [[0.0, 0.0], [0.0, 0.0]]
```

Rules that only compute the true derivative in a better way are safe, because the function's
own operations show the same dependence. Solves wrapped with `implicit` are safe too: tacitax
handles their rule itself.

If you use a custom rule you are unsure of, let asdex check the pattern. It compares products with
random vectors, so it doesn't form the dense matrix. Here it catches the missing entries:

```python
import asdex

with jax.enable_x64(True):
    coloring = asdex.jacobian_coloring_from_sparsity(jacobian_sparsity(rounded, y))
    try:
        asdex.check_jacobian_correctness(rounded, y, coloring)
    except asdex.VerificationError:
        print("The pattern is missing entries")
```

```
The pattern is missing entries
```

asdex's error message asks you to report the problem to asdex. When a custom rule is the cause,
pass the correct pattern yourself with `sparsity` instead:

```python
with jax.enable_x64(True):
    pattern = asdex.SparsityPattern.from_coo([0, 1], [0, 1], (2, 2))
    jacobian(rounded, y, sparsity=pattern)(y).todense().tolist()  # => [[0.5, 0.0], [0.0, 0.5]]
```

Hessians have their own check. Both take a function of one argument, so bind any others. A check
that passes does nothing:

```python
from tacitax import hessian_sparsity

with jax.enable_x64(True):
    coloring = asdex.hessian_coloring_from_sparsity(hessian_sparsity(lagrangian, x, 1.0, lam))
    asdex.check_hessian_correctness(lambda x: lagrangian(x, 1.0, lam), x, coloring)
```

Passing doesn't prove that the derivatives are right:

- **It covers one point.** A missing entry that happens to be zero there goes unnoticed, so use a
  typical, nonzero `x`.
- **It can't tell whether a solve converged, or whether the residual matches its solver.** Both
  sides of the comparison use the same implicit rule, so they agree even when it is wrong. Compare
  with finite differences instead.

This is [asdex issue 194](https://github.com/adrhill/asdex/issues/194).

## When the pattern is denser than you expect

- **The coupling is real.** Marching through a trajectory makes every state depend on all
  earlier inputs. Make segment start states variables with continuity constraints instead.
- **The solve is inside `while_loop` or `cond`.** Its outputs are assumed to depend on
  everything entering the loop, with a warning. `vmap`, `scan` and `lax.map` don't have this
  problem, unless a solve in a `scan` takes an integer that changes between iterations.
- **The solver isn't wrapped.** Without `implicit`, its iterations are traced as they are.
- **The residual uses an operation asdex treats conservatively**, such as a linear solve.

A pattern that is too dense still gives correct derivatives. It only costs more.
