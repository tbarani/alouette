# 10 — Declaring a new free energy (the supported path)

**Teaches:** how to add a model to `alouette` by writing a JSON — the workflow
that makes "adding a free energy is only adding a JSON" true — and where the
declaration stops, which is where example 05 begins.

## The physics

The **same** regular-solution free energy as example 05, so the two paths can be
compared directly:

$$f(\phi) = T\left[\phi\ln\phi + (1-\phi)\ln(1-\phi)\right] + \Omega\,\phi(1-\phi),
\qquad 0 < \phi < 1,$$

with $T = 0.4$, $\Omega = 1.2$ (inline in the declaration — see below), so
$f''(1/2) = 4T - 2\Omega = -0.8 < 0$ (inside the spinodal) and the fastest mode is
$\lambda^\* = 2\pi\sqrt{2\kappa/(2\Omega-4T)} = 7.02$. The evolution is conserved
(Cahn–Hilliard), so the declaration also fixes $\kappa = 0.5$, $M = 1$, $S = 0$.

## What the declaration says

```json
"helmholtz": "0.4*(phi*log(phi) + (1-phi)*log(1-phi)) + 1.2*phi*(1-phi)",
"gradient_coeff": { "phi": "kappa" },
"mobility": { "phi": "M" },
"stabilization": { "phi": "S" }
```

The code generator differentiates `helmholtz` with sympy, emits the kernels
(`linear_symbol`, `explicit_rhs`, `nonlinear_symbol`, `bulk_density`, …), and
regenerates the model registry, so the model becomes selectable **by name**
because it exists.

**What the declaration cannot do:** for a plain declaration the numerics of
$f$ must be written **inline** (only the grand-potential path substitutes
parameter names into `helmholtz`; a plain declaration that mentions `Omega` is
refused: *"'helmholtz' mentions Omega which are not declared fields"*). Named
parameters are one of the things that push you to a hand-written model — that is
the trade this example and example 05 demonstrate between them.

## The workflow

```bash
# 1. validate and see what it would derive (no files written):
python3 tools/codegen_free_energy.py \
    examples/10_new_free_energy/regular_solution_ch.json --check

# 2. adopt it: the build globs free_energies/ (CONFIGURE_DEPENDS), so copying
#    the file in is the whole integration:
cp examples/10_new_free_energy/regular_solution_ch.json free_energies/

# 3. rebuild (the configure step re-globs and regenerates the registry):
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j8

# 4. run it — it is now a model like any other:
./build/src/alouette phase_field_run --model free_energies/regular_solution_ch.json \
    --steps 500 --dt 0.05 --snapshot-every 25 --out out_regsol
# ... or through the data-driven example:
./build/examples/data_driven_run free_energies/regular_solution_ch.json 500
```

Step 1's measured output:

```
OK regular_solution_ch: 1 field(s), 0 nonconserved + 1 conserved
   df/dphi = -2.4*phi + 0.4*log(phi) - 0.4*log(1 - phi) + 1.2
   kappa = [0.5], mobility = [1.0], S = [0.0]
```

and the printed derivative is the hand derivation,
$f' = T\ln\frac{\phi}{1-\phi} + \Omega(1-2\phi)$, evaluated at the declared
numbers — which is the check to make: the generated derivative is the physics,
and `--check` reports it **before** anything is compiled.

## One thing to do in the same commit

The code generator's output is pinned by sha256 in
`tests/reference/codegen_baseline.txt` (ctest `codegen.baseline_identical`).
Adding a model **must** show up as *added lines only* — that is the proof that a
codegen change is additive. After step 3:

```bash
./scripts/check_codegen_baseline.sh            # expect: the new model's two files listed as UNRECORDED
./scripts/check_codegen_baseline.sh --update   # re-record, and SAY WHY in the commit
```

An intended change re-records with a reason; an unintended one is a regression.

## Go deeper

* `README.md` next door is this directory's index; the model *runs* in
  examples 09 (data-driven) and 01 (the CH workflow).
* `tools/codegen_free_energy.py --check` — the refusal list (an undeclared
  symbol, a negative mobility, a bad interpolation) is itself gated by
  `scripts/check_codegen_refusals.sh`.
* `tests/test_codegen_sympy_crosscheck.cxx` — the gated comparison between the
  generated kernels and an independently sympy-computed table.
* `docs/DEVELOPMENT_PLAN.md` §4 — the declaration schema and its rationale.
