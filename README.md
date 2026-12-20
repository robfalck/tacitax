# tacitax

`tacitax`  _(/ˈtæsɪˌtæks/)_ provides implicit derivatives, and sparse Jacobians and Hessians, for solvers written in JAX.

[optimistix](https://github.com/patrick-kidger/optimistix) provides efficient differentiation
_across_ nonlinear solves in JAX. [asdex](https://github.com/adrhill/asdex) provides structural
Jacobian and Hessian sparsity and coloring, which is useful with sparse optimization tools like
[cyipopt](https://github.com/mechmotum/cyipopt) or [unopy](https://github.com/cvanaret/Uno).
But on its own, `asdex` cannot see the sparsity inside a nonlinear solve, or of many solves batched
with `vmap`, because the solver's iterations appear to couple everything to everything.

Inspired by [ImplicitAD.jl](https://github.com/byuflowlab/ImplicitAD.jl), `tacitax` combines
`asdex` with nonlinear solvers, either your own or those in optimistix, to allow efficient
coloring of Jacobians and Hessians across implicit calculations.

Wrap a solver and its residual with `implicit`, and JAX differentiates the equations instead
of the iterations. Sparse Jacobians and Hessians can then be detected *across* the solve,
including the structure inside it, which tracing the solver cannot do.

```
pip install tacitax
```

```python
import jax
import jax.numpy as jnp
from tacitax import implicit, jacobian


def residual(u, x):
    return jnp.array([4 * u[0] + u[1] - jnp.sin(x[0]), u[0] + 5 * u[1] + u[1] ** 3 - x[1]])


def solve(x):
    def step(_, u):
        return u - jnp.linalg.solve(jax.jacfwd(residual)(u, x), residual(u, x))

    return jax.lax.fori_loop(0, 10, step, jnp.zeros(2))


f = implicit(solve, residual)


def constraints(x):  # 100 independent solves
    return jax.vmap(f)(x.reshape(100, 2)).ravel()


with jax.enable_x64(True):
    x = jnp.linspace(0.0, 1.0, 200)
    jac = jax.jit(jacobian(constraints, x))  # 2 products, not 200
    J = jac(x)
```

## What it finds

asdex can draw the pattern. Here one Newton solver handles ten unknowns at once. The equations fall
into four groups that share nothing, but the solver doesn't know that:

```python
import asdex
from tacitax import jacobian_sparsity


def grouped(u, x):  # ten unknowns, in groups of 4, 3, 2 and 1
    groups = jnp.split(u, [4, 7, 9])
    return jnp.concatenate([4 * v + v**3 + jnp.roll(v, 1) for v in groups]) - x


def solve_grouped(x):
    def step(_, u):
        return u - jnp.linalg.solve(jax.jacfwd(grouped)(u, x), grouped(u, x))

    return jax.lax.fori_loop(0, 10, step, jnp.zeros(10))


h = implicit(solve_grouped, grouped)
with jax.enable_x64(True):
    pattern = jacobian_sparsity(h, jnp.ones(10))
    print(asdex.jacobian_coloring_from_sparsity(pattern))
```

```
ColoredPattern(10×10, nnz=30, sparsity=70.0%, JVP, 4 colors)
  4 JVPs (instead of 10 VJPs or 10 JVPs)
● ● ● ● ⋅ ⋅ ⋅ ⋅ ⋅ ⋅   ● ● ● ●
● ● ● ● ⋅ ⋅ ⋅ ⋅ ⋅ ⋅   ● ● ● ●
● ● ● ● ⋅ ⋅ ⋅ ⋅ ⋅ ⋅   ● ● ● ●
● ● ● ● ⋅ ⋅ ⋅ ⋅ ⋅ ⋅   ● ● ● ●
⋅ ⋅ ⋅ ⋅ ● ● ● ⋅ ⋅ ⋅   ● ● ● ⋅
⋅ ⋅ ⋅ ⋅ ● ● ● ⋅ ⋅ ⋅ → ● ● ● ⋅
⋅ ⋅ ⋅ ⋅ ● ● ● ⋅ ⋅ ⋅   ● ● ● ⋅
⋅ ⋅ ⋅ ⋅ ⋅ ⋅ ⋅ ● ● ⋅   ● ● ⋅ ⋅
⋅ ⋅ ⋅ ⋅ ⋅ ⋅ ⋅ ● ● ⋅   ● ● ⋅ ⋅
⋅ ⋅ ⋅ ⋅ ⋅ ⋅ ⋅ ⋅ ⋅ ●   ● ⋅ ⋅ ⋅
```

On the left is the Jacobian. Each group depends only on its own inputs, so it is block diagonal. On
the right is what gets computed: columns that share no rows are combined, which leaves four. Adding
more groups adds no products, unless one is larger than the rest.

Without tacitax, asdex traces the solver's iterations and has to assume that every output depends
on every input. Nothing can be combined:

```
ColoredPattern(10×10, nnz=100, sparsity=0.0%, JVP, 10 colors)
  10 JVPs (instead of 10 VJPs or 10 JVPs)
● ● ● ● ● ● ● ● ● ●   ● ● ● ● ● ● ● ● ● ●
● ● ● ● ● ● ● ● ● ●   ● ● ● ● ● ● ● ● ● ●
● ● ● ● ● ● ● ● ● ●   ● ● ● ● ● ● ● ● ● ●
● ● ● ● ● ● ● ● ● ●   ● ● ● ● ● ● ● ● ● ●
● ● ● ● ● ● ● ● ● ●   ● ● ● ● ● ● ● ● ● ●
● ● ● ● ● ● ● ● ● ● → ● ● ● ● ● ● ● ● ● ●
● ● ● ● ● ● ● ● ● ●   ● ● ● ● ● ● ● ● ● ●
● ● ● ● ● ● ● ● ● ●   ● ● ● ● ● ● ● ● ● ●
● ● ● ● ● ● ● ● ● ●   ● ● ● ● ● ● ● ● ● ●
● ● ● ● ● ● ● ● ● ●   ● ● ● ● ● ● ● ● ● ●
```

**If your solves are small and independent, you may not need tacitax.** Run them with `jax.lax.map`
instead of `vmap`, and asdex 1.0 finds the blocks by itself. That includes the Sellar chain below.
`lax.map` runs the solves one at a time, but you can use it only to find the pattern, and compute with
`vmap`. asdex still treats each solve as dense inside. tacitax works with `vmap` directly, and also
finds the structure inside each solve.

## Using Newton solvers from Optimistix

You don't need to write the solver. Here optimistix's Newton method solves the same residual,
and returns a flag saying whether it converged:

```python
import optimistix as optx


def solve_newton(x):
    solver = optx.Newton(rtol=1e-10, atol=1e-10)
    sol = optx.root_find(residual, solver, jnp.zeros(2), x, max_steps=50, throw=False)
    return sol.value, sol.result == optx.RESULTS.successful


g = implicit(solve_newton, residual, has_aux=True)
with jax.enable_x64(True):
    u, converged = jax.vmap(g)(x.reshape(100, 2))
    bool(converged.all())  # => True

    jac = jax.jit(jacobian(lambda x: jax.vmap(g)(x.reshape(100, 2))[0].ravel(), x))
    jac(x).shape  # => (200, 200)
```

optimistix differentiates implicitly by itself. Wrapping it adds the sparsity. See
[Solvers](https://github.com/robfalck/tacitax/blob/main/docs/solvers.md) for other methods, Gauss-Seidel and relaxation.

## What sparsity buys in an optimization

[`tacitax.examples.sellar`](https://github.com/robfalck/tacitax/blob/main/tacitax/examples/sellar.py) optimizes a chain of Sellar problems with
[Uno](https://github.com/cvanaret/Uno). Each station is a coupled solve with three design
variables, linked to its neighbors by a constraint. Both versions use the same optimistix
solver and exact first and second derivatives. "Without" uses JAX's own dense derivatives.

Each station solves its own two coupled disciplines. Newton's method adjusts `y1` and `y2`
until both residuals are zero, and `tacitax` wraps that loop.

The optimizer sees a chain of these. The stations don't feed each other, so all the solves run
at once under `vmap`. Only the link, a limit on how much `z1` changes between neighbors, ties
them together. That is why the derivatives are sparse. The
[Sellar demonstration](https://github.com/robfalck/tacitax/blob/main/docs/sellar.md) has diagrams and walks through the code.

| Stations | Variables | Jacobian + Hessian entries, without | Jacobian + Hessian entries, with | Without (CPU) | With (CPU) | With (GPU) |
|---|---|---|---|---|---|---|
| 10 | 30 | 870 + 465 | 78 + 60 | 0.01 s | 0.01 s | 0.24 s |
| 100 | 300 | 89,700 + 45,150 | 798 + 600 | 0.4 s | 0.02 s | 0.24 s |
| 300 | 900 | 809,100 + 405,450 | 2,398 + 1,800 | 12 s | 0.05 s | 0.29 s |
| 3,000 | 9,000 | 80,991,000 + 40,504,500 | 23,998 + 18,000 | not run | 0.4 s | 0.5 s |
| 30,000 | 90,000 | 8,099,910,000 + 4,050,045,000 | 239,998 + 180,000 | not run | 4.3 s | 2.3 s |

The Hessian is counted as its lower triangle, which is what Uno receives. Where both versions ran,
they took the same iterations to the same design. The dense version was not run beyond 300
stations: at 30,000, its two matrices alone would fill about 97 GB.

The sparse Jacobian and Hessian take 3 products each at 100 and 300 stations. Much of the saving
is in the optimizer, which no longer factors dense matrices.

**The GPU pays off only for large problems.** It runs the solves and derivatives, while Uno always
runs on the CPU. Its time hardly changes from 10 to 300 stations, because the fixed cost of each
call dominates. Here it overtakes the CPU somewhere between 3,000 and 30,000 stations.

Times are the median of repeated runs on one desktop (Ryzen 7 7800X3D and RTX 5070 Ti, under
WSL2) and exclude setup. Detecting the sparsity and compiling took 2 to 4 s up to 3,000 stations
and about 24 s at 30,000. The dense version took about 1 s to compile, so for a single small
problem it finishes first.

To run it:

```
python -m tacitax.examples.sellar
```

## Documentation

Start with the [introduction](https://github.com/robfalck/tacitax/blob/main/docs/index.md), which covers installation.

- [Implicit solves](https://github.com/robfalck/tacitax/blob/main/docs/implicit-solves.md)
- [Sparse derivatives](https://github.com/robfalck/tacitax/blob/main/docs/sparse-derivatives.md)
- [Solvers](https://github.com/robfalck/tacitax/blob/main/docs/solvers.md)
- [Optimization](https://github.com/robfalck/tacitax/blob/main/docs/optimization.md)
- [Sellar demonstration](https://github.com/robfalck/tacitax/blob/main/docs/sellar.md)
- [How it works](https://github.com/robfalck/tacitax/blob/main/docs/how-it-works.md)
- [API reference](https://github.com/robfalck/tacitax/blob/main/docs/api.md)
- [Release notes](https://github.com/robfalck/tacitax/blob/main/release_notes.md)

## Development

```
pixi run test
```

The tests run every `python` block in the documentation and check the values shown after
`# =>`. Blocks marked `py` are not run.

## License

[MIT](https://github.com/robfalck/tacitax/blob/main/LICENSE).
