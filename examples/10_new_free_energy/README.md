# 10: Declaring a new free energy (the supported path)

**Teaches:** how to add a model to `alouette` by writing a JSON, the workflow
that makes "adding a free energy is only adding a JSON" true, and where the
declaration stops, which is where example 05 begins.

## The physics

The **same** regular-solution free energy as example 05, so the two paths can be
compared directly:

$$f(\phi) = T\left[\phi\ln\phi + (1-\phi)\ln(1-\phi)\right] + \Omega\,\phi(1-\phi),
\qquad 0 < \phi < 1,$$

with $T = 0.4$, $\Omega = 1.2$ (inline in the declaration, see below), so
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
parameters are one of the things that push you to a hand-written model, that is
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
numbers, which is the check to make: the generated derivative is the physics,
and `--check` reports it **before** anything is compiled.

## Python mirror

`new_free_energy.py` is the **consumer** side of the same declaration through
the Python binding, the only side Python can be part of:

```bash
source /tmp/alouette_env.sh          # the spack-env Python (see AGENTS.md)
export PYTHONPATH=$PWD/build/python
OMP_NUM_THREADS=1 python examples/10_new_free_energy/new_free_energy.py 500
```

It reads `regular_solution_ch.json`, prints its declared name, layout and
parameters, and checks it against `alouette.model_names()`, the generated
registry. If the declaration HAS been adopted (steps 2–3 above), the script
runs it in the same seven steps every example uses; if it has NOT, it prints
those two adoption steps and exercises the same consumer path with a model
this build does have. In the tree as shipped the declaration has not been
copied into `free_energies/`, so the second branch is the one you will see.
**Needs the spack-env Python.** `argv[1]` is the step count (default 500).

Adding a NEW free energy is still "drop a JSON in `free_energies/`, rebuild":
**Python defines no models** (M8b, deliberately out of scope). The `--check`
validation, the registry regeneration and the codegen baseline all stay
build-side; what the mirror demonstrates is that once the build has adopted a
declaration, every Python driver can select it **by name** with no further
change.

One seed difference, on purpose: the declaration carries no
`initial_condition` block, and the generic fallback (noise around 0) walks
onto the boundary of the `log(phi)` domain, so the mirror seeds
$\phi = 0.5 \pm 0.05$ explicitly, the same "the IC is physics" rule the
example's own workflow states.

## One thing to do in the same commit

The code generator's output is pinned by sha256 in
`tests/reference/codegen_baseline.txt` (ctest `codegen.baseline_identical`).
Adding a model **must** show up as *added lines only*, that is the proof that a
codegen change is additive. After step 3:

```bash
./scripts/check_codegen_baseline.sh            # expect: the new model's two files listed as UNRECORDED
./scripts/check_codegen_baseline.sh --update   # re-record, and SAY WHY in the commit
```

An intended change re-records with a reason; an unintended one is a regression.

## Go deeper

* `README.md` next door is this directory's index; the model *runs* in
  examples 09 (data-driven) and 01 (the CH workflow).
* `tools/codegen_free_energy.py --check`, the refusal list (an undeclared
  symbol, a negative mobility, a bad interpolation) is itself checked by
  `scripts/check_codegen_refusals.sh`.
* `tests/test_codegen_sympy_crosscheck.cxx`, the checked comparison between the
  generated kernels and an independently sympy-computed table.
* `free_energies/*.json` and `tools/codegen_free_energy.py`, the declaration schema and its rationale.
