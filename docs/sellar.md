# Demonstration: a chain of Sellar problems

The Sellar problem is a small, standard test of multidisciplinary optimization. Two disciplines
depend on each other's output, so evaluating a design means solving for both at once. This page
links many of them into one optimization, where most of the derivatives are zero.

The complete program is [`tacitax.examples.sellar`](../tacitax/examples/sellar.py). The code
here is its core.

## One station

Each station has three design variables, $z_1$, $z_2$ and $x$. Its two disciplines are coupled
through $y_1$ and $y_2$:

$$y_1 = z_1^2 + z_2 + x - 0.2\,y_2 \qquad\qquad y_2 = \sqrt{y_1} + z_1 + z_2$$

Newton's method adjusts $y_1$ and $y_2$ until both residuals are zero. The converged values go to
the objective, $x^2 + z_2 + y_1 + e^{-y_2}$:

![XDSM of one station: Newton sends y1 and y2 to two disciplines, which return residuals. The converged values go to the objective.](images/sellar_station.svg)

In code, that is a residual and a solver, wrapped with `implicit`:

```python
import jax
import jax.numpy as jnp
import optimistix as optx
from tacitax import hessian, implicit, jacobian


def residual(y, d):
    z1, z2, x = d
    return jnp.array([y[0] - (z1**2 + z2 + x - 0.2 * y[1]), y[1] - (jnp.sqrt(y[0]) + z1 + z2)])


def solve(d):
    solver = optx.Newton(rtol=1e-10, atol=1e-10)
    start = jnp.array([3.0, 3.0])
    sol = optx.root_find(residual, solver, start, d, max_steps=50, throw=False)
    return sol.value, sol.result == optx.RESULTS.successful


station = implicit(solve, residual, has_aux=True)
```

## The chain

The optimizer sees a chain of stations. They don't feed each other, so all the solves run at once
under `vmap`. Only the link, a limit on how much $z_1$ changes between neighbors, ties them
together:

![XDSM of the chain: Uno sends each station its own design variables. Each station returns its constraints and its share of the objective, and a separate link compares z1 between neighbors.](images/sellar_chain.svg)

The objective is the sum over the stations. The constraints are each station's $y_1$ and $y_2$,
then the links:

```python
def coupled(v):
    d = v.reshape(-1, 3)
    y, converged = jax.vmap(station)(d)
    # A failed solve must not look like a valid answer.
    return d, jnp.where(converged[:, None], y, jnp.nan)


def objective(v):
    d, y = coupled(v)
    return (d[:, 2] ** 2 + d[:, 1] + y[:, 0] + jnp.exp(-y[:, 1])).sum()


def constraints(v):
    d, y = coupled(v)
    return jnp.concatenate([y[:, 0], y[:, 1], d[1:, 0] - d[:-1, 0]])


def lagrangian(v, sigma, lam):
    return sigma * objective(v) + lam @ constraints(v)
```

## The derivatives

With 10 stations there are 30 variables and 29 constraints:

```python
with jax.enable_x64(True):
    v = jnp.tile(jnp.array([5.0, 2.0, 1.0]), 10)
    lam = jnp.ones(29)

    jac = jax.jit(jacobian(constraints, v))
    hess = jax.jit(hessian(lagrangian, v, 1.0, lam, tril=True))

    jac(v).shape  # => (29, 30)
    jac(v).nse  # => 78
    hess(v, 1.0, lam).nse  # => 60
```

The Jacobian has 78 nonzeros out of 870 entries: six for each station and two for each link. The
Hessian's lower triangle has 60 out of 465, six for each station. The links are linear, so they
add nothing to it.

## The optimization

The example passes these functions to [Uno](https://github.com/cvanaret/Uno). It requires
$y_1 \ge 3.16$ at the first station, with a limit that varies along the chain, and $y_2 \le 24$
everywhere. Neighboring values of $z_1$ may differ by at most 0.05.

To run it:

```py
from tacitax.examples import sellar

design, result = sellar.optimize(sellar.sparse_derivatives, 10)
z1 = design.reshape(-1, 3)[:, 0]
```

With one station this is the original Sellar problem, whose optimum is 3.18339 at $z_1 = 1.9776$
and $z_2 = x = 0$.

To compare it with JAX's own dense derivatives, run it as a program, with the numbers of stations:

```
python -m tacitax.examples.sellar 10 100
```

Both versions reach the same design. The [README](../README.md) has times for up to 30,000
stations.

## Redrawing the diagrams

The diagrams are [XDSMs](https://github.com/mdolab/pyXDSM). Blocks are on the diagonal. Data enters
a block from above or below and leaves it to the left or right. To draw them again:

```
pixi run python docs/images/sellar_xdsm.py
```
