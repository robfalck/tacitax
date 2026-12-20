# How it works

tacitax does two separate things with a solve and its residual:

- **Derivatives** come from the residual at the solution, by the implicit function theorem. The
  solver's iterations are never differentiated.
- **Sparsity** comes from the structure of the residual. The solver's iterations are never
  inspected.

asdex then uses the pattern to compute the derivatives with fewer products.

## First derivatives

A converged solve satisfies $R(u, x) = 0$. Differentiating gives

$$
\frac{\partial R}{\partial u}\, \dot{u} = -\frac{\partial R}{\partial x}\, \dot{x}.
$$

`implicit` registers this as a JAX `custom_jvp` rule. The linear solve goes through
`lax.custom_linear_solve`, which JAX can transpose, so the one rule also provides reverse
mode. JAX can differentiate the rule itself, which provides second derivatives.

A `custom_vjp` rule would not do. JAX cannot apply forward mode to it, and forward mode is
often the cheaper way to compute a colored Jacobian.

The dense default factors $\partial R / \partial u$ once. All columns of a Jacobian, and the
transposed solves, reuse the factors.

## Why tracing a solver loses the sparsity

asdex finds a pattern by following which inputs reach which outputs through a function's
operations. In a solver, that path runs through a loop and dense linear algebra, where
everything appears to depend on everything. A custom derivative rule doesn't help, because
detection traces the original function, not the rule.

The same happens to independent solves batched with `vmap`, because they run in one loop. With
`jax.lax.map`, asdex 1.0 does keep them apart, but still treats each solve as dense inside.

## The Jacobian pattern

For detection only, tacitax replaces each solve with a simple function that has the right
pattern. It runs asdex on the residual, which contains no iterations, to get the patterns of
$\partial R/\partial u$ and $\partial R/\partial x$. Then it combines them:

1. **Match** each unknown with an equation that contains it. If that is impossible, the system
   is structurally singular and an error is raised.
2. **Build a graph** in which unknown $i$ points to the unknowns in its matched equation.
3. **Follow it.** Unknown $i$ depends on every input in every equation reachable from $i$.

This is the pattern of $(\partial R/\partial u)^{-1}\, \partial R/\partial x$. Independent
blocks stay independent, and sequential coupling gives a triangular pattern.

### A small example

Here the second equation uses the first unknown, and the third stands alone:

```python
import jax
import jax.numpy as jnp
from tacitax import implicit, jacobian_sparsity


def residual(u, x):
    return jnp.array([2 * u[0] - x[0], u[1] + u[1] ** 3 - u[0] * x[1], 3 * u[2] - x[2]])


def solve(x):
    def step(_, u):
        return u - jnp.linalg.solve(jax.jacfwd(residual)(u, x), residual(u, x))

    return jax.lax.fori_loop(0, 20, step, jnp.zeros(3))


f = implicit(solve, residual)
print(jacobian_sparsity(f, jnp.ones(3)))
```

```
SparsityPattern(3×3, nnz=4, sparsity=55.6%)
● ⋅ ⋅
● ● ⋅
⋅ ⋅ ●
```

Each unknown is matched with its own equation. Equation 2 contains unknown 1, so unknown 2 points to
unknown 1 and inherits its input. That gives the second row two entries, although equation 2
never mentions the first input. Nothing leads to or from unknown 3, so it stays independent.

## Finding the solves in a JAX program

JAX can trace a function into a *jaxpr*, a list of the operations it performs. tacitax works on that
list, and has to recognize which part of it is a solve.

So `implicit` puts each solve and its residual inside one jitted function with a special name.
JAX keeps the name in the jaxpr:

```python
"tacitax_solve" in str(jax.make_jaxpr(f)(jnp.ones(3)))  # => True
```

During detection tacitax walks through the jaxpr. At each marked function it takes out the
residual, finds the pattern as above, and puts a simple function with that pattern in place of the
solve. asdex then sees a program with no iterations in it.

Keeping the two together matters because JAX transforms them together. Under `vmap` the solve and
its residual are both batched, so batched solves need no special treatment.

This happens only when a pattern is detected. Ordinary calls run your solver, and the compiler
drops the residual because nothing uses it.

## The Hessian pattern

Differentiating $R(u(x), x) = 0$ twice shows that the curvature of $u$ comes from the curvature
of the residual equations, passed through the same inverse. With $w = (u, x)$:

$$
\ddot{u} = -\left(\frac{\partial R}{\partial u}\right)^{-1}
\left[ \dot{w}^T\, \frac{\partial^2 R}{\partial w^2}\, \dot{w} \right].
$$

So tacitax finds the pairs of variables that each residual equation is curved in. Every
unknown that depends on the equation inherits those pairs. A residual that is linear in $w$
has none, so the solve has no curvature.

Equations that share no variables are analyzed together to save time. Variables that appear in
more than 32 equations, such as a final time, are set aside when grouping.

## What the patterns guarantee

Patterns are **structural**: they hold for any input values, given the
[captured constants](sparse-derivatives.md#captured-values-are-part-of-the-pattern). They are
built never to omit an entry that can be nonzero, provided asdex's own detection is
conservative. The test suite checks this against numerical derivatives of random systems. One
known exception is a function whose
[custom derivative rule](sparse-derivatives.md#custom-derivative-rules-can-be-missed) disagrees
with its operations.

They can contain extra entries:

- entries that cancel numerically, which structure alone cannot reveal
- Hessian entries from solved unknowns that the function never uses
- Hessian pairs where both variables appear in more than 32 equations
- everything entering a `while_loop` or `cond` that contains a solve, or a `scan` where a solve takes
  an integer that changes between iterations

Extra entries cost time, not accuracy.

## Coloring

Columns that share no row can be computed with one product. asdex groups them by graph
coloring, and the number of colors is the number of products. Hessians use their symmetry to
need fewer. For local collocation, the number of colors depends on the size of a segment, not
on how many there are.

## What it relies on in JAX

Derivatives use JAX's public interface. Detection has to read jaxprs, and JAX makes
[no compatibility guarantee](https://docs.jax.dev/en/latest/jep/15856-jex.html) for that part.
asdex depends on JAX's internals too. This is why tacitax accepts only a narrow range of JAX
versions.

If JAX stopped keeping the name, tacitax would not recognize the solves, and asdex would trace
their iterations. The result would be a dense pattern or an error.

Sparse results use JAX's `BCOO` format, which is in `jax.experimental`.
