# Test6 source/algebra verification

From `/home/tb263902/projects/alouette`:

```bash
python3 docs/evidence/pore_sloth_alignment/test6_verify/verify.py
```

Requires Python with SymPy, local PoroMigration and SLOTH git object stores,
and the already-extracted matched SLOTH source tree. No compiler, launcher,
build, executable or external source edit is used.

Outputs:

- `sources.json`: exact absolute inspected path, named revision, SHA-256,
  byte-for-byte git-object equality for **21** files.
- `results.json`: **10** Boolean checks and an explicit scope limitation.

Checks:

1. Four test5/test6 law comparisons, including literal expression strings,
   constants and piecewise range metadata (not the differing primary/auxiliary
   declarations).
2. Four symbolic weak-form block-Jacobian identities with accepted capacity
   held fixed and arbitrary trial-function value/gradient variations.
3. Theta's zero second psi derivative and its first psi derivative
   `p rho_v/(k R T)`.

The weak-form probe covers a one-dimensional quadrature-point transcription
on the interior `0<phi<1` branch. It does not test C++ dispatch, code generation,
branch endpoints, FE assembly, boundary elimination, global Newton/Krylov
convergence, MPI, restart or physical trajectories.

Interpretation and exact source citations:
[`DESIGN_PORE_TEST6_DISCRETE_MATCH.md`](../../../DESIGN_PORE_TEST6_DISCRETE_MATCH.md).
