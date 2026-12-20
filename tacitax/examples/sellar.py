"""
Optimize a chain of Sellar problems with and without tacitax.

Each station is the classic Sellar problem: two coupled disciplines, solved with optimistix's
Newton method, and three design variables. Stations have different constraint levels, and
neighbors are linked by a limit on how fast ``z1`` may change. One station is the original
problem, whose optimum is 3.18339.

Both versions use the same solver, the same optimizer (Uno) and exact derivatives:

- ``sparse`` wraps the solve with tacitax and passes Uno sparse derivatives.
- ``dense`` uses JAX alone. optimistix differentiates implicitly by itself, so this is a fair
  baseline, but nothing reveals the sparsity.

    python -m tacitax.examples.sellar              # 1, 10, 100 and 300 stations
    python -m tacitax.examples.sellar 10 100       # choose the sizes
    python -m tacitax.examples.sellar --help
"""

import argparse
import time
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import unopy

from tacitax import hessian, implicit, jacobian

Z1_STEP = 0.05  # Largest change of z1 between neighbors.


def residual(y, d):
    """Coupling of the two disciplines at one station."""
    z1, z2, x = d
    return jnp.array([y[0] - (z1**2 + z2 + x - 0.2 * y[1]), y[1] - (jnp.sqrt(y[0]) + z1 + z2)])


def solve(d):
    solver = optx.Newton(rtol=1e-10, atol=1e-10)
    start = jnp.array([3.0, 3.0])
    sol = optx.root_find(residual, solver, start, d, max_steps=50, throw=False)
    return sol.value, sol.result == optx.RESULTS.successful


def make_functions(solve):
    """Objective and constraints of the chain. The design is one row per station."""

    def coupled(v):
        d = v.reshape(-1, 3)
        y, converged = jax.vmap(solve)(d)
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

    return objective, constraints, lagrangian


def sparse_derivatives(v, m):
    """Build the problem with tacitax."""
    objective, constraints, lagrangian = make_functions(implicit(solve, residual, has_aux=True))
    jac = jax.jit(jacobian(constraints, v))
    hess = jax.jit(hessian(lagrangian, v, 1.0, jnp.ones(m), tril=True))
    jac_structure = np.asarray(jac(v).indices).T
    hess_structure = np.asarray(hess(v, 1.0, jnp.ones(m)).indices).T
    return (
        (objective, constraints),
        (jac_structure, lambda v: jac(v).data),
        (hess_structure, lambda v, sigma, lam: hess(v, sigma, lam).data),
    )


def dense_derivatives(v, m):
    """Build the problem with JAX alone."""
    objective, constraints, lagrangian = make_functions(solve)
    n = v.size
    tril = np.tril_indices(n)
    jac = jax.jit(lambda v: jax.jacfwd(constraints)(v).ravel())
    hess = jax.jit(lambda v, sigma, lam: jax.hessian(lagrangian)(v, sigma, lam)[tril])
    return (objective, constraints), (np.indices((m, n)).reshape(2, -1), jac), (tril, hess)


VERSIONS = {"sparse": sparse_derivatives, "dense": dense_derivatives}


def optimize(build, stations):
    """Solve the chain. Returns the design and a dictionary of results."""
    # Uno calls the functions below from inside this block, so they all use 64-bit numbers.
    with jax.enable_x64(True):
        n, m = 3 * stations, 3 * stations - 1
        v0 = np.tile([5.0, 2.0, 1.0], stations)
        lower, upper = np.tile([-10.0, 0.0, 0.0], stations), np.full(n, 10.0)
        y1_min = 3.16 * (1 + 0.3 * np.sin(2 * np.pi * np.arange(stations) / 10))
        c_lower = np.concatenate(
            [y1_min, np.full(stations, -np.inf), np.full(stations - 1, -Z1_STEP)]
        )
        c_upper = np.concatenate(
            [np.full(stations, np.inf), np.full(stations, 24.0), np.full(stations - 1, Z1_STEP)]
        )

        start = time.perf_counter()
        functions, (jac_rc, jac), (hess_rc, hess) = build(jnp.asarray(v0), m)
        objective, constraints = map(jax.jit, functions)
        gradient = jax.jit(jax.grad(functions[0]))
        # Compile everything now, so that the optimization is timed on its own. The types must
        # match what Uno passes, or JAX compiles again.
        hess(v0, np.array(1.0), np.ones(m)).block_until_ready()
        for fn in (objective, constraints, gradient, jac):
            fn(v0).block_until_ready()
        setup = time.perf_counter() - start

        def fill(fn):
            def callback(*args):
                *inputs, out, _context = args
                out[:] = np.asarray(fn(*map(np.array, inputs)))

            return callback

        model = unopy.Model(unopy.PROBLEM_NONLINEAR, n, lower, upper)
        model.set_objective(
            unopy.MINIMIZE, lambda v, _context: float(objective(np.array(v))), fill(gradient)
        )
        model.set_constraints(
            m, fill(constraints), c_lower, c_upper, jac_rc[0].size, *jac_rc, fill(jac)
        )
        model.set_lagrangian_sign_convention(unopy.MULTIPLIER_POSITIVE)
        model.set_lagrangian_hessian(hess_rc[0].size, unopy.LOWER_TRIANGLE, *hess_rc, fill(hess))
        model.set_initial_primal_iterate(v0)
        solver = unopy.UnoSolver()
        solver.set_preset("ipopt")
        solver.set_option("logger", "SILENT")

        start = time.perf_counter()
        result = solver.optimize(model)
        return np.array(result.primal_solution)[:n], {
            "objective": float(result.solution_objective),
            "optimal": result.solution_status == unopy.SolutionStatus.FEASIBLE_KKT_POINT,
            "iterations": result.number_iterations,
            "jacobian": jac_rc[0].size,
            "hessian": hess_rc[0].size,
            "setup": setup,
            "solve": time.perf_counter() - start,
        }


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m tacitax.examples.sellar",
        description="Optimize a chain of Sellar problems with and without tacitax.",
    )
    parser.add_argument(
        "stations",
        nargs="*",
        type=int,
        default=[1, 10, 100, 300],
        help="numbers of stations to run (default: 1 10 100 300). The dense version takes far "
        "more time and memory beyond a few hundred",
    )
    parser.add_argument(
        "--only", choices=VERSIONS, help="run one version: sparse uses tacitax, dense does not"
    )
    args = parser.parse_args(argv)
    if min(args.stations) < 1:
        parser.error("the number of stations must be at least 1")
    versions = [args.only] if args.only else list(VERSIONS)

    # One station has no sparsity to find, and asdex would say so.
    warnings.filterwarnings("ignore", message="Detected a fully dense|Coloring used")
    print("stations  version  objective  optimal  iterations  jac nnz  hess nnz  setup s  solve s")
    for stations in args.stations:
        designs = []
        for name in versions:
            design, r = optimize(VERSIONS[name], stations)
            designs.append(design)
            print(
                f"{stations:8d}  {name:7s}  {r['objective']:9.4f}  {r['optimal']!s:7s}  "
                f"{r['iterations']:10d}  {r['jacobian']:7d}  {r['hessian']:8d}  "
                f"{r['setup']:7.2f}  {r['solve']:7.3f}",
                flush=True,
            )
        if len(designs) == 2:
            print(f"          largest design difference: {abs(designs[0] - designs[1]).max():.1e}")


if __name__ == "__main__":
    main()
