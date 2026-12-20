# API reference

Everything is imported from `tacitax`.

## `implicit`

```py
implicit(solve, residual, *, drdy=None, linear_solver=None, has_aux=False)
```

Returns a version of `solve` differentiated through `residual`.

| Argument | Description |
|---|---|
| `solve` | `solve(*args) -> u`, or `(u, aux)` with `has_aux=True`. Must be traceable by JAX. |
| `residual` | `residual(u, *args) -> r`, with as many entries as `u`. |
| `drdy` | `drdy(u, *args) -> A`, the exact residual Jacobian with respect to `u`. By default, forward-mode AD. See [forward or reverse](implicit-solves.md#forward-or-reverse). |
| `linear_solver` | `linear_solver(A, b) -> x` on flat vectors. Also used for the transposed system. `A` is the matrix from `drdy` if given, otherwise a matrix-vector function. If it is iterative, [check that it converged](implicit-solves.md#large-systems). By default the matrix is dense and LU factored. |
| `has_aux` | Whether `solve` also returns auxiliary output. It is not differentiated. |

The returned function raises `ValueError` if the residual and solution differ in size.

## `jacobian_sparsity`

```py
jacobian_sparsity(fn, x, *args)
```

Returns the `asdex.SparsityPattern` of the Jacobian of `fn(x, *args)` with respect to `x`, over
the flattened output and `x`. `x` is an example array or pytree of floats. The pattern holds
for any value of the floating-point `args`. Others are held at their example values.

Useful members of a pattern: `rows`, `cols`, `shape`, `nnz`, `density`, `todense()`, `save()`
and `load()`.

## `jacobian`

```py
jacobian(fn, x, *args, sparsity=None, mode=None, output_format="bcoo")
```

Returns `jac(x, *args)`, which computes the Jacobian of `fn` with respect to `x`.

| Argument | Description |
|---|---|
| `sparsity` | A known pattern. Detected when omitted. |
| `mode` | `"fwd"` or `"rev"`. By default, whichever needs fewer products. |
| `output_format` | `"bcoo"` for a sparse matrix, or `"dense"` for an ordinary array. |

## `hessian_sparsity`

```py
hessian_sparsity(fn, x, *args)
```

Returns the symmetric pattern of the Hessian of the scalar function `fn(x, *args)` with
respect to `x`. `args` are treated as in `jacobian_sparsity`.

## `hessian`

```py
hessian(fn, x, *args, sparsity=None, mode=None, output_format="bcoo", tril=False)
```

Returns `hess(x, *args)`, which computes the Hessian of `fn` with respect to `x`.

| Argument | Description |
|---|---|
| `sparsity` | A known symmetric pattern. Detected when omitted. |
| `mode` | `"fwd_over_rev"`, `"rev_over_fwd"` or `"rev_over_rev"`. |
| `output_format` | `"bcoo"` for a sparse matrix, or `"dense"` for an ordinary array. |
| `tril` | Return only the lower triangle and diagonal. |

## Errors raised during detection

| Error | Cause |
|---|---|
| `ValueError`: dR/du is structurally singular | Some unknown has no equation that can determine it. Check the residual. |
| `NotImplementedError`: an implicit solve takes an integer or boolean argument computed from the differentiated input | An index or flag derived from `x` is passed to a solve. Compute it inside `solve` and `residual` instead. |
