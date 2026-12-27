# Building Alouette problems from operators, without breaking SLOTH

**Status: proposed implementation plan, not an API reference or a qualification report.**
Baseline: Alouette `bdbc1f8`, sibling SLOTH `fft` at `623d78cb`, 2026-12-26.
Paths and line numbers refer to those revisions; follow the named symbols if they move.
All `eq.*` tests, example APIs,
version tags and new paths below are proposals. Existing tests are named separately.
Nothing in this plan requires a change to an existing input or to SLOTH to keep it working.

**Decision:** build a small library of mathematical contributions, equation recipes
that expand to those contributions, and backend-specific assembly. Keep the current
FFT solver and its direct installed C++ interface. Do not write a symbolic PDE language,
an FE residual assembler, a second time integrator or a replacement for the cell solvers.

**Non-negotiable: Host and Device are co-primary targets.** From the first
executable spectral equation, implement both from one mathematical definition
and optimize both. A Host-only prototype is work in progress, not a finished
operator. P10 (portability and residency) and P11 (performance) run **inside
each packet**, starting at P0. They are numbered for assignment, not scheduling.
Host remains the default; a CPU-only installation must not need a GPU toolchain.

**First useful result:** an installed C++ consumer can add a state-dependent production
term to a Cahn–Hilliard (CH) equation, run it on Host and Device, measure the
correct mean change and show the cost of each path. On the *same coupling
install* used for its C++ client test, unchanged SLOTH can still evolve its
microstructure and request full-field thermal and mechanical responses. The
coupling and accelerator builds may require distinct MPI stacks; neither
qualifies the other.

### Reading and assigning the work

1. Read §§1–4 before changing APIs. [§5](#5-sloth-is-a-release-constraint-not-a-future-adapter)
   defines what the installed consumer owns.
2. Assign **one** [implementation packet](#7-implementation-packets) at a time per
   writer, with its prerequisites, [oracles](#6-verification-contract-for-every-implementation-agent),
   [commands](#8-reproducible-gates-and-build-separation) and the
   [handoff template](#9-agent-handoff-and-review-rules). Start with **P0**, not a
   directory reorganization.
3. **Current handoff: P4R qualification passed; both review items closed.**
   The §10 results for candidate `952366a` stand. **P5–P8 passed (including full
   CPU-only and CUDA T400 suites for P8).**
   See §10 for qualification limits.
   **P5–P8** add coupled problems and frontends with the same requirements.
   **P9** (FV) and **P12** (SLOTH adoption) are independent extensions. §10 is
   for executed evidence only.

## 1. Assessment: where composition actually stops

| What exists | What to keep | What is missing |
|---|---|---|
| [`EquationTerm`, `ComposedModel`](../include/alouette/physics/ComposedModel.h), especially lines 57–62, 116–244, 252–708 | Field resolution, typed parameters, immutable-after-finalization discipline, existing public term constructors and custom Host hooks | A term can mean a local reaction, one whole equation, or a coupled GP system. There is no independent description of an equation whose parts can be inspected, extended and lowered for another backend. |
| [`ComposedModel::finalize`](../src/physics/ComposedModel.cxx), lines 1736–1921 | Stable field partition, additive linear coefficients, per-field capabilities, compact built-in kernel descriptors | Lines 1818–32 choose **one** nonlinear multiplier per target. Incompatible explicit choices throw. `ReactionSourceTerm` inherits `Any`, so it need not throw: its density can acquire the other term's multiplier. Removing the check is not a solution. |
| `compileExprBinding` in the same file, lines 296–337, 1780–88 | `ScalarExpr`, field/constant binding, checked expression limits | `addDerived` does not give a general chain of derived-to-derived inputs. An output called `mu` is not automatically a differentiable field accessible to every kernel. |
| [`Model`](../include/alouette/models/Model.h), [`computeNhat`](../src/time/StabilizedSemiImplicit.cxx), lines 609–793 | Band-limit state, compute selected derivatives, apply the density multiplier, then add divergence and prescribed sources; SSI and ABM share this stage | Multiple *state-dependent* densities with different multipliers on one target. The separate `source(field, grid, t, out)` has no state argument; ABM can cache it at a given time. It is not a workaround for a reaction. |
| [`SpectralEvolutionProblem`](../src/problems/SpectralEvolutionProblem.cxx), lines 136–145, 203–277 | Existing `setModel`, field transfer, solver selection, `Problem` and coupling lifecycle | It currently reports every bound field as written, copies all of them back, checks local shape and always computes `lyapunov()`. Read-only inputs, layout, optional energy and trial-history rollback need explicit contracts. |
| [`BoundaryEvolutionProblem`](../include/alouette/problems/BoundaryEvolutionProblem.h), [`Problem`](../include/alouette/problems/Problem.h) | 2D mixed-boundary FV diffusion/reaction and independent problem coupling | Share the **intent** for the supported subset, not the numerical stencil, BCs, timestepping or implicit split. |
| [Installed integration](IMPLEMENTATION.md#5-io-checkpoint-python-coupling-in-one-paragraph-each), [historical coupling note](DESIGN_SLOTH_COUPLING.md) | Direct, in-process C++ over MPI; cell APIs as well as evolution | The consumer is not just a CLI user or a microstructure file reader. A clean downstream build and a coupled numerical test must guard the change. The old C ABI is retired. |

Two useful starting points already exist in [`test_composed_model.cxx`](../tests/test_composed_model.cxx):
five-step thermal parity (lines 77–142) and a 441-state unequal-susceptibility check
(lines 144–183). Expand these instead of treating composition as greenfield work.
Keep the current generated and handwritten models as *independent comparators* during
migration. Do not silently route both sides of a parity test through the new code.

### A small example that determines the architecture

For constant `M, κ`, consider

```text
μ = ∂f/∂c − κ Δc
∂t c = div(M grad μ) + r(c,T).
```

In the discrete spectral stage, with `q = |k|²`, `B` the existing band filter,
`u_b = inverse(B û)` and `F` the unnormalized forward transform:

```text
implicit L_c = −M κ q²
explicit N̂_c = (−M q) B F[f_c(c_b,T_b)] + B F[r(c_b,T_b)].
```

At `q=0`, only production survives. Folding both terms into a single CH density
can erase production entirely. At nonzero `q`, even a reaction with zero mean
can get the wrong sign and wavelength dependence. A constant-source test alone
cannot detect both errors. This is why the plan starts with a production test,
not with a long list of new classes.

## 2. Boundaries and direction of dependency

```text
installed C++ caller (including SLOTH)    Python builder    run JSON
                    \                       |               /
                EquationSystem: fields + laws + equations + outputs
                         |  expand recipes, validate, resolve
                         v
             ResolvedSystem: immutable, ordered, no grid storage
                    /                            \
        spectral lowering                    FV lowering (subset)
               |                                      |
       Model + stage description             BoundaryEvolutionProblem
         /                  \                         |
  SSI / ABM directly      SpectralEvolutionProblem     |
  (embedded use)                    \                 /
                              FieldState + existing Coupling

  ThermalCell / MechanicsCell <—— direct external callers, or HomogenizationProblem
  (not forced through the equation builder or through a new simulation driver)
```

* **Contribution:** one signed contribution to one equation, no execution or memory
  ownership. A gradient is a vector-valued operand, not a scalar equation or a solver.
* **Equation:** one evolved target, one time coefficient, an ordered sum on the RHS.
  An equation recipe returns an editable value. Adding a local term after expanding a
  recipe must be as legitimate as constructing the same sum by hand.
* **System:** one simultaneous stage over a shared grid. Each RHS reads the same
  stage snapshot; registration order must not turn it into a staggered solve.
* **Problem:** owns the numerical resolution and the transaction with `FieldState`.
  Several problems with different solvers/clocks or an outer fixed point belong in
  `StaggeredCoupling`/`PicardCoupling`, or in SLOTH's existing driver, **not** in
  the expression graph. No implicit FE↔FFT projection is inferred from equal names.
* **Material law:** maps local state/parameters to values or documented derivatives.
  It does not own transforms or advance another solver. Stateful MGIS updates remain
  with their existing Host owners, not in an arbitrarily repeated RHS evaluation.

### Target construction, illustrated (pseudocode, not current spellings)

```cpp
EquationSystem sys("open_ch");
sys.addField("c", conserved_layout);       // layout is not a conservation promise
sys.addInput("T");                        // supplied by the caller, held for this step
sys.setParameter("rate", 0.02);
auto eq = cahnHilliard("c", mobility, kappa, bulk_law);
eq.add(reaction("rate*(T-c)"));           // identity multiplier, not inside μ
sys.addEquation(eq);

auto resolved = resolve(sys);             // local, no MPI or FFT allocation
auto model = assembleSpectral(resolved);  // owning handle compatible with Model
// execution is ExecutionKind::Host or ExecutionKind::Device. No equation changes.
StabilizedSemiImplicit solver(grid, *model, dt, comm, FftKind::R2C,
                              execution, DeviceTransport::Staged);
// Initialize by the resolved field map on solver.grid(), then advance collectively.
// The handle must outlive solver. No Python, JSON file, JIT or Problem required.
```

Equivalent elementary construction of the CH part: a unit time coefficient,
`−M κ Δ² c` and `+M Δ(bulkDerivative(f,c))`; the reaction is a separate addend.
This pattern is recognized **by construction**, not by simplifying arbitrary strings.
For heat, `heat(T,C,λ)` expands to `C ∂t T = div(λ grad T)`; a subsequently
added `Q` is **also** divided by `C` during spectral normalization. For an
enthalpy formulation the target is `H`, not `T`; see P6.

### Proposed ownership of code (add files only as needed)

| Location | Responsibility | Must not contain |
|---|---|---|
| `include/alouette/equations/{Equation,EquationSystem,Recipes}.h` | Small public value types, typed factories, references by semantic name, inspectable resolved layout | Kokkos launch types, heFFTe, MFEM, pybind11, MPI collectives |
| `src/equations/` | Resolution, law bindings, recipe expansion, versioned serialization, diagnostics | FFT planning or global mutable registries of simulations |
| `include/alouette/assembly/SpectralAssembly.h`, `src/assembly/` | Owning `Model` factory, internal lowering and plan summary; later a separate FV factory | New solver loop, public vendor handles, dependence on CLI or Python |
| `src/physics/`, `src/models/` | Existing kernels, shared bindings and constitutive evaluators extracted where a second consumer needs them | One new `Model` subclass per combination |
| `src/time/` | Bind the plan to the actual local grid, stage evaluation, buffer lifetime, workload and history | Parsing, recipe recognition, branches by model name |
| `src/problems/`, `src/io/` | State transactions, persistence and provenance | A second copy of the equation math |
| `src/cli/`, `src/python/`, `examples/`, `tests/` | Thin adapters, runnable paired examples, contract evidence | Independent lowering logic |

Use the existing `alouette::core` export. Check `src/CMakeLists.txt`, top-level
install rules and `cmake/` for every added source/header. Use the repo's established
naming, license, Doxygen and layering conventions. No mass moves, umbrella include
churn or new mandatory dependencies. One descriptor variant and a few typed
factories are preferable to an inheritance tree of one-line operator subclasses.

## 3. Mathematical contract to freeze before coding

### 3.1 Minimal vocabulary and sign conventions

Use `C_a ∂t u_a = Σ RHS_a`, not an unsigned list of weak residuals.
Define the divergence operand `J` by **`+div J`**. A physical heat flux
`j = −λ grad T` enters as `−div j`; this does not change `ThermalCell::flux()`.
Fields are real scalars initially. Parameters are explicitly named finite constants.
Validate units by documented model convention and dimensional tests; do not promise
a units engine. `q` always means a physical squared wavenumber, never an array index.

| Contribution / recipe | Meaning before division by `C` | First lowering | Gate |
|---|---|---|---|
| Time coefficient | `C ∂t u`, default `C=1`, finite positive constant | Divide **all** RHS channels once; stabilization belongs to the normalized scheme | P1–P2 |
| Self diffusion | `+D Δu`, finite `D≥0` | `L += −D q/C` | P2 |
| Local reaction / signed source | `+r(u,parameters)` including constant production/negative sinks | Filtered density with multiplier `1`, scale by `1/C`; evaluate every stage | P2 |
| Dissipative biharmonic | `−b Δ²u`, `b≥0` | `L += −b q²/C` | P4 |
| Scaled Laplacian of a local law | `+a Δg(u)` | Filtered density with multiplier `−a q/C` | P3–P4 |
| Prescribed forcing | `+s(x,t)`, no state reads | Separate existing prescribed-source path, normalized, same time sampling and filtering policy as legacy | P5 if exposed |
| Conservative transport | `+div(A(u) grad v)` | One gradient per distinct input; sum compatible fluxes before filtered divergence. Optional explicit, documented reference split | P6 |
| Heat, AC, CH | Recipes over the above, with optional energy declaration | Expand before backend selection; no hidden solver | P2, P4 |
| Thermal phase field, GP | Named multi-equation recipes with specialized local laws and split policy | Combine supported primitives; preserve verified constitutive kernels | P6–P7 |

No inferred implicit treatment of arbitrary linear-looking expression strings.
Implicit terms in v1 are diagonal, constant and on the target itself. Reject
cross-field implicit matrices, field-dependent capacities, general tensors,
arbitrary nested spatial derivatives, advection, implicit chemistry and DAEs
until separately designed. Reject requests for variable mobility on the
constant-`M` CH recipe; `M(u) Δμ` is not `div(M(u) grad μ)`. Negative tests
must check the reported target, contribution index, unsupported feature and backend.

### 3.2 Resolution, validation and identity

1. Expand recipes into ordinary ordered descriptors. Resolve defaults explicitly.
   Record origin for diagnostics, not as a second physics definition. Give an
   elementary and a recipe-built system the same identity when their expanded,
   ordered laws and parameters are identical.
2. Declare unique names across fields, inputs, parameters and derived slots.
   Separate **layout** (legacy nonconserved then conserved, stable within each),
   **role** (evolved or frozen input), and **balance** (closed, driven or unspecified).
   Return both name→slot and slot→name. Never infer the balance from the layout;
   reject a local source on a claimed closed equation unless explicitly made driven.
   Default to deriving the balance from the expanded terms. Keep the legacy
   `Model::conservesMass` layout convention for old models. For the new adapter
   report true only for a proven closed evolved balance; consumers needing the
   partition use `nNonconserved()` and the map. Test both notions on driven CH.
3. Exactly one equation per evolved target, none for inputs. Require at least one
   evolved field. Validate coefficients and products after normalization, finite
   stabilizers, law domains, field/phase/expression limits and scalar/vector shape.
   Keep existing bounds such as `ComposedModel::kMaxFields` where its packs are used.
   An absent field, invalid expression or unsupported device is never a zero term.
4. Bind expressions to explicit slots using the existing scalar compiler. Initially
   allow fields and constants only. When derived chains are enabled, sort **local
   definitions** topologically with deterministic tie breaking; reject cycles with a
   path. `r_c(c,T)` and `r_T(c,T)` are legal simultaneous reads, not a cycle.
   A derived scalar has no spatial derivative unless the selected lowering provides it.
5. Propagate derivative needs **to the input**; flux output belongs to the target.
   A frozen field can require a gradient. Compute distinct read/write sets, required
   outputs, energy availability and balance class. Reject unsupported combinations
   before field allocation. Expose a deterministic plan summary for dry-run/tests.
6. Freeze a self-contained snapshot. Builder mutation or destruction cannot change
   it. Keep evolving values and solver scratch out of it. One mutable solver/model
   binding per communicator; no concurrent rebinding of a live model's `setMpiComm`.
7. Give the new path its own formulation tag (proposed `equation_system_v1`).
   Serialize resolved ordered equations, fields/roles/layout, coefficients, law IDs
   and versions, explicit expressions and dependencies, energy convention, splits
   and stabilization. Use `canonicalPhysicsDefinition` and **full** definition
   comparison, not hash equality. Do not reorder floating-point summations in the
   name of canonicalization. Keep machine, grid, rank boxes, temporary IDs and
   pointers out of physics identity. Capture numerical choices in the appropriate
   restart metadata and run manifest. Do not overwrite `composed_model_v1`.
8. Local construction can throw locally. At every collective entry, coordinate those
   failures on the caller's communicator **before** the next FFT/I/O collective.
   Compare complete resolved definitions and collective schedules across ranks
   (including FFT kind, scheme, substeps and relevant options); equal local success
   is insufficient. Ensure the choice of assembled vs legacy route is itself
   agreed at a common entry point before any route-specific collective; use an
   existing setup agreement where possible, not a new check on every step.
   Coordinate local validation/allocation failures in phases, not
   with one `try` around code containing interleaved collectives.

### 3.3 Diagnostics are not implied by an equation

An arbitrary driven system need not possess a Lyapunov functional. Represent
`none`, `diagnostic functional`, and `dissipation test applicable under stated
conditions` separately. Declare bulk energy and each gradient contribution once
per system, **not** once per derivative or equation using the same potential.
Conflicting gradient-energy declarations must fail. Preserve `gradientCoeff`
versus the PDE rate (`κ` is not `Mκ`). For a system without energy, omit the
metric and refuse explicit energy queries clearly, rather than returning a convincing
zero. Preserve legacy behavior for legacy models. Report global means, balances,
time and step even without energy. No automatic monotonicity claim.

**P4R restart compatibility.** The resolver infers `Dissipation` only for
constant-mobility AC/CH pairs whose derivative and gradient terms match the
declared energy for every evolving field. Other compositions with bulk energy
default to `Diagnostic`; requesting unproved `Dissipation` is an error. Without
a bulk law only `None` is supported. A recipe's κ must match the field's
gradient coefficient, including when mobility is zero.

The `equation_system_v1` format is unchanged. Because the resolved energy policy
is part of the physics identity, a system previously misclassified as dissipative
now has a different fingerprint and will refuse its old checkpoint under strict
identity checking. Matching closed AC/CH and driven CH retain their identities.

## 4. Spectral execution contract

### 4.1 Minimal extension, not a parallel engine

Keep the existing `Model` path as the default. Recommended implementation: one
internal assembly adapter implementing `Model`, with a private opt-in grouped-density
interface discovered **once** at solver setup. Share existing descriptor evaluation
helpers; *do not* run a whole `ComposedModel` separately for each group. A concrete
internal adapter or a narrow non-owning interface is sufficient. No new pure virtual
on `Model` or `EquationTerm`. No type tests in a cell loop. No ABI-v1 plugin
payload change. Rebuild consumers on C++ ABI changes regardless.

The private interface is for **directly constructed** assembled models. The
[`PluginModel` proxy](../src/physics/PhysicsPlugin.cxx) forwards a fixed set of
methods, not arbitrary extension interfaces. Keep v1 plugins usable unchanged;
do not advertise grouped models through that proxy or wrap a grouped model in
an object that drops its capabilities. A future plugin extension needs separate
version negotiation, lifetime and capability tests.

* A one-group system may use the ordinary `explicitRhs`/`nonlinearSymbol` path.
  Do not let a multi-group model's legacy density interface silently expose a partial
  RHS: either represent it completely or refuse that unsupported direct query.
  Solver setup must detect the extension **before** making those legacy calls.
* An immutable group descriptor has a target slot, multiplier kind and exact resolved
  scale, ordered local kernels, dependencies, evaluation stage and filter policy.
  Group only exactly compatible descriptors. No fuzzy comparisons, hash-table
  iteration order, or regrouping across different time/cache/derivative policies.
  In v1, combine equal keys in first-appearance order, preserving order within each.
* Bind diagonal coefficients, multiplier data, derivatives, plan slots and scratch
  once against the solver's actual real **and** spectral boxes. Reuse existing
  `nloc_`, `nhat_`, `work_hat_`, `Phat_` where lifetimes permit. Prefer one reusable
  extra workspace over one slab per addend. Avoid a full multiplier slab for
  identity when no multiplication is needed. Track actual allocations.
* Leave legacy `ReactionSourceTerm` behavior and serialized identity alone. Add a
  legacy characterization test and document ambiguous mixtures; the **new** reaction
  always has the identity multiplier. Any future legacy change requires explicit
  migration/versioning, not a silent reinterpretation on restart.

### 4.2 Stage algorithm (one evaluation, not one timestep)

```text
use existing forwardState / current ABM stage spectrum
make filtered real inputs and requested gradients/Laplacians once
evaluate shared local derived slots for THIS state where needed
for each active target:
    initialize Nhat exactly once (zero if no density)
    for each compatible density group in deterministic order:
        clear accumulation slot; evaluate contributions from the same snapshot
        forward -> filter -> group multiplier -> assign/add to Nhat
evaluate summed J from that snapshot
for each active flux target and each global spatial component:
    forward(J_component) -> filter -> multiply by i*k_component -> add to Nhat
add prescribed state-independent forcing using existing time/cache semantics
pass ONE total Nhat per field to the existing update/history machinery
```

Reuse `StepOps` and existing `Field` access/staging. Do not re-filter the entire
state in place, apply `P` to flux or prescribed forcing, overwrite a previous group,
or reuse state-dependent values between ABM predictors/correctors at the same time.
Do not invoke collective diagnostics during a local pointwise callback. For a flux-only
or purely linear equation, explicitly test stale scratch on the **second** step.
For coupled local kernels with several outputs, schedule one evaluation feeding
multiple destination slots when justified; never reevaluate stateful laws per slot.

The SSI update from [`StabilizedMath.h`](../src/time/StabilizedMath.h) remains

```text
û_new = ((1 + h S) û_old + h N̂) / (1 + h (S − L)).
```

`h` is the actual stage step. Do not assume a source moves the mean by `h r`
when `S≠0`. ABM keeps its own history of the **sum** and existing invalidation
rules; no per-group history, no new order claim. Preserve the existing nonlinear
2/3 cut including the edge, normalization, real-input staging for the heFFTe line
case, Hermitian weights and Nyquist conventions. Use the **global** dimension and
offsets, including a 3D slab of local depth one. Reject illegal pencil counts before
planning. See [R2C](DESIGN_R2C.md), [rank limits](HEFFTE_LIMITATION.md) and
[flux transport](DESIGN_THERMAL_FLUX_TRANSPORT.md).

### 4.3 One mathematical plan, two optimized execution plans

Resolve names, laws, dependencies, signs, operation ordering and filter semantics
once on the CPU. At solver construction **bind** that immutable description to
`(execution, residency, FFT kind, transport, communicator, local boxes)`. Do
not encode a GPU ordinal or CPU tuning choice in the equation definition.
Maintain one semantic schedule; allow different tiling, launch grouping, memory
layout and scratch reuse when the arithmetic and dependencies are equivalent.

| Layer | Shared contract | Host specialization | Device specialization |
|---|---|---|---|
| Law and expression | Same pointwise algebra, `double`, typed arguments, no hand-written duplicate derivatives | Inline generated evaluator; contiguous inner loop, vectorization-friendly views | Device-callable evaluator; bounded parameter packs or resident tables, coalesced field access |
| Local operations | One ordered accumulation per compatible destination; deterministic dependencies | Avoid dispatch per voxel, redundant passes and expensive parallel launches for tiny RVEs | Fuse compatible kernels where profitable; watch register spills, occupancy and temporary size |
| Spectral operations | Same physical `q`, derivative convention, filter, normalization, zero mode | Reuse Host plans, buffers and cached mask | Resident `k²`, mask, symbols, history and FFT workspaces; combine mask/scale/add where verified |
| Transfers | Explicit at ownership boundaries only | Avoid repeated copies and NUMA-unfriendly allocation; no GPU initialization in CPU-only build | No full-field staging in an output-free resident step; isolate MPI staging and FE exchange |
| Diagnostics | Same reductions and accepted-step meaning | Thread-local reduction, then correct MPI communicator | Resident reduction, only small status/results to Host unless explicitly exporting data |

Use [`Execution.h`](../include/alouette/core/Execution.h), private
[`dispatchExec`](../src/core/ExecSpace.h), `FieldAccess`, `FieldFft` and
[`StepOpsBase`](../src/time/DeviceStep.h). Separate compile capability, runtime
selection, data location, transform representation and transport. A Device build
must still run explicit Host solves. Keep the `Cuda` compatibility alias. Do not
let raw vendor APIs leak into new public headers or law definitions.

**Critical seam:** `DeviceThermodynamics::density` and `density3` currently
write one density per field, not a list of multiplier groups. A successful direct
Kokkos term call does **not** make an assembled `Model` runnable in the Device
solver. Bind the new adapter before the legacy registry fallback, and supply a
private execution-space-aware group evaluator plus the required symbol, flux,
source, derived and energy operations. Validate actual capabilities rather than
installing dummy callbacks. Keep the ordinary handwritten/generated path intact.
Test the constructor, a complete step, a diagnostic and a restart, not just
standalone kernels.

Build a scratch lifetime table at binding. Cache view descriptors only while
their storage is stable; rebind after field replacement, restart or reallocation.
Reuse storage only after the last reader on the relevant execution stream,
including asynchronous FFT/MPI users. No host strings, virtual dispatch, dynamic
allocation, expression parsing or compilation inside kernels. Keep the high-level
plan independent of Kokkos. Vendor-specific tuning is a private backend decision.

## 5. SLOTH is a release constraint, not a future adapter

### 5.1 What SLOTH actually implements

These are **sibling checkout paths**, not dependencies to add to Alouette. Recheck
them at P0 and before any adoption. The important discovery is that SLOTH already
**implements a `Model`**, not just a client of named Alouette physics.

| SLOTH anchor | Compatibility obligation |
|---|---|
| `kernel/src/FFT/AlouetteSpectralBackend.cpp:503–615,1170–1266` | `SlothSpectralModel final : Model` reorders user fields, binds SLOTH coefficients, validates energy and sources, supplies `L`, `P`, capabilities and density. Keep the **entire existing `Model` vtable and defaults** and `FieldDerivatives` indexing unchanged. Do not require this model to opt into assembly. |
| Same file `:2251–2343` | `AlouetteSpectralEngine` also accepts `compilePhysics`, `loadPhysics`, `makePhysics`, `FissionGas::kimParameters`; it binds the communicator, selects SSI/ABM, checks an auxiliary `makeHeffteBackend` inbox for variational/GP work and uses inclusive local highs. Preserve both native and adapter routes. |
| Same file `:2373–2431` | Mutable Host slabs, user↔model permutations, conversion of initial chemical potential to stored density and export back to chemical potential, invalidation of caches and auxiliary spans. Native/plugin path rejects nonempty auxiliary slabs. Frozen Alouette fields are **not** a drop-in replacement for this protocol. |
| Same file `:2433–2493` | `setDt`, `setSubsteps`, `step`, `stateDiagnostics`, optional `lyapunov` or SLOTH variational functional; save time, fields and `CheckpointHistoryPayload`, use `stageCheckpointHistoryRestore` then `commitStagedCheckpointHistory`. Keep ABM controls and these public methods. |
| `kernel/src/FFT/AlouetteRuntime.cpp:76–184` | `RuntimeGuard`, finalization ordering, registered teardown hooks and `buildInfoJson`. No competing RAII singleton. |
| `kernel/src/FFT/Alouette{Thermal,Mechanics}Backend.cpp`, `AlouetteMgisLaw.cpp` | Preserve reusable cells, gradient/flux and stress/strain access, mixed macro loads, Newton and optional Host MGIS. Do not replace these with phase-field equations. |
| `kernel/CMakeLists.txt:122–141`, `cmake/SlothConfig.cmake.in` | `Sloth` publicly links `alouette::core`. Its build reports `ALOUETTE_{WITH_FFTW,HEFFTE_HAS_FFTW,HOST_FFT_BACKEND,ALLOW_FFTW,WITH_MGIS,WITH_GPU}`. Of these, the installed Sloth config forwards only `SLOTH_ALOUETTE_WITH_FFTW` and `SLOTH_ALOUETTE_WITH_MGIS`; inspect the Alouette package for the rest. |

**Concrete opportunity:** `AlouetteSpectralBackend.cpp:561–592` currently refuses
state-dependent `SourceTerm` on CH and diffusion. Its CH multiplier is `−M q`,
and its diffusion multiplier is zero (`:1235–1259`). Adding production to the
legacy density would differentiate or suppress it. **Keep the refusal.** P4
solves this for a new Alouette construction; only P12 can offer that capability
to SLOTH, and only after proving how its coefficient semantics map. Do not
silently convert arbitrary SLOTH coefficients to scalar expressions.

### 5.2 Independent entry points

| Consumer need | Current route to protect | Additive route after qualification |
|---|---|---|
| Evolve a periodic microstructure | External `SlothSpectralModel` or native/generated/plugin `Model` → SSI/ABM; keep installed `free_energy_registry.h` for direct callers too | `EquationSystem` → `assembleSpectral` → **same** integrator; caller retains loop and field access |
| Solve a cell at an imposed macro state | `ThermalCell`, `MechanicsCell`, direct setters, local full fields and reductions | Keep as is. An optional problem wrapper may call the same cell APIs, never the reverse. |
| Own the outer FE calculation | SLOTH owns its FE mesh, mapping, macro controls, outer clock and convergence | A SLOTH-side factory can opt into a new construction method without changing the map, algorithm or accepted-step policy. |

Do not make SLOTH instantiate an Alouette `Simulation`, load a CLI document, launch a
subprocess, exchange files, initialize Python or link an FE dependency into Alouette.
Do not introduce a SLOTH-specific model in the core. Keep a plain C++ consumer able
to use *only* the cell solvers. Treat the retired C ABI v2, `guepier` and offline
batch design as history, not fallback integration targets.

### 5.3 Contract to pin in an installed test

* **Installation:** `find_package(Alouette CONFIG REQUIRED)`, `alouette::core`,
  existing include paths and generated registry transitively available. Compile
  from a clean directory with no source-tree include hacks. Retain the independent
  [external plugin example](../examples/16_composable_multiphysics/external_consumer/CMakeLists.txt).
  Check [`AlouetteConfigTemplate.cmake`](../cmake/AlouetteConfigTemplate.cmake),
  including the heFFTe FFTW-state mismatch guard. No new required SymPy discovery
  for callers that do not invoke codegen. Promise source compatibility and documented
  numerical behavior, **not** binary compatibility across C++ rebuilds.
* **Lifetime:** work with an already initialized application. Observe the actual
  ownership of MPI, Kokkos and `Runtime`; never initialize/finalize them per cell,
  per assembly or per solve. Destroy all solvers and their views before the
  corresponding model/laws, communicators and runtime. Repeated construction and
  two simultaneous instances with different data must not share mutable scratch.
* **Communicator:** exercise the actual shared `MPI_COMM_WORLD` path on all
  participating ranks. Do not hard-code world inside kernels or assembly. Also
  test `MPI_COMM_SELF` asymmetrically and disjoint split communicators. A rank-local
  FE quadrature loop cannot invoke a distributed FFT an unequal number of times.
  Keep the existing collective call order and caller-provided communicator lifetime.
* **Mapping:** keep global dimensions, lengths, axes, periodicity, units and ordered
  field names explicit. Treat local box bounds/offsets from each actual solver as
  authoritative. Match global coordinates, not local array lengths or rank numbers.
  If layouts differ, reuse a verified transfer or refuse before modifying either
  side. Test an asymmetric ramp and mode; a uniform solution cannot catch transposes.
* **Fields and units:** keep `setMacroGradient`, `updateConductivity`, `flux`,
  `setMacroStrain`, `setReferenceModuli`, `localLow`/`localHigh`, stress/strain
  convention, component order and reduction normalization. Pin true shear with
  `σ_xy=2μ ε_xy`, not just hydrostatic tests. Check a homogeneous conductivity
  and a layered medium, sign of the physical response, local fields and global means.
  Test a second solve with updated properties and macro loading on the same instance.
* **Clock and retries:** `step()` advances the clock; `advance(h,t)` is a stage
  primitive that does not. Do not advance twice when the FE caller retries or
  recomputes a response. Keep accepted state, trial state, time/substeps,
  history, material-law state and post-processing separate. If the current consumer
  is strictly forward-only, preserve that path; do not claim a rollback API until
  tested. Repeated read-only cell evaluations must not advance the phase field.
* **Data ownership:** no arbitrary zero-copy promises. Preserve the existing
  `Field`/Host residency rules. Stage at an explicit boundary; never alias an FE
  buffer past its valid lifetime or pass live mutable data to a destructive transform.
  Coupling diagnostics and failed solves must be distinguishable from accepted data.

### 5.4 SLOTH transfer boundary and accelerator path

Today the inspected SLOTH spectral engine calls the Host constructors and returns
`hostData()` spans. Changing a constructor flag alone is **not** a GPU port.
Keep that path efficient. The new Alouette C++ interface must also be usable
by an already initialized caller selecting Device without touching Host pointers
in the step loop. Test this in the installed consumer independently of SLOTH.

For the optional downstream pilot, define three distinct modes:

1. **Host FE → Host FFT:** preserve the existing slab interface, no compulsory
   staging, install or accelerator dependency.
2. **Host FE → resident Device FFT:** explicitly stage changed inputs at the
   start of the outer trial and requested outputs at the end. Keep microsteps,
   updates, diagnostics reductions and any trial snapshots resident. Track dirty
   versions through retry, rollback and export. Account separately for copies
   required by the FE iteration; never conceal them as FFT timings.
3. **Device FE → Device FFT:** future optimization only after verifying device,
   communicator, local box, stride, dtype, stream ordering and buffer lifetime
   compatibility. Prefer a checked device copy to an unproved borrowed view.
   Do not assume MFEM memory and Kokkos views are interchangeable.

Report both **resident step cost and end-to-end coupled cost**. A small SLOTH
cell may be faster on Host. Leave selection explicit, never migrate it based on
a hidden size threshold. Keep existing Host-only MGIS/Newton contracts explicit.

## 6. Verification contract for every implementation agent

Use the [project verification rules](PHILOSOPHY.md), not a screenshot or just a
pair of matching trajectories. For each packet add the failing assertion first,
then exercise the actual assembled **kernel and time step**. Compare aligned fields,
physical units, grid origin, filter, split, FFT kind, step count, stabilization,
functional and time level. Report maxima globally, and global sums divided by global
cell count for means. Count each global cell once. Seeds depend on global indices.

### 6.1 Independent oracles

| Test to add | Deterministic fixture | Required observation / negative control |
|---|---|---|
| `eq.resolve` | Declare `c` before `phi`, one frozen `T`, parameter `a`; build, copy, mutate builder | Stable canonical map and invariant frozen snapshot. Reject missing/duplicate writers, shadowed names, invalid dependency, nonfinite values, invalid capacities and over-limit packs. |
| `eq.heat_mode` | Periodic `32×24×1`, lengths `2π, 4π`, mode `(2,3)`, `C=2.5`, `D=0.7`, `S=0`, fixed `h=0.01`, constant `Q=0.3` | `q=6.25`; mode gain `1/(1+h D q/C)`, mean shift `h Q/C`. Two half-diffusion blocks match one whole block; no double division, no hidden source on the mode. |
| `eq.group_modes` | Same box; `c=m+A cos(k·x)`, `g=αc`, `r=r₀+βc`, `M=0.6`, `κ=0.15`, `α=0.8`, `β=−0.2`, `m=0.4`, `A=0.05`, `r₀=0.3`, `h=0.01`, `C=1` | Mean shift `h(r₀+βm)/(1+hS)`; gain `(1+hS+h(β−M q α))/(1+h(S+M κ q²))`. Test `S=0` and nonzero, two frequencies, zero-source control, swapped syntax and two equal-key reactions. Intentionally apply `−M q` to `r` in the **test oracle only** and show the test separates the wrong result. |
| `eq.ch_production` | Actual nonquadratic generated bulk law plus state-dependent reaction; nonuniform `c,T` strictly inside resolved band | Compute a small independent discrete Fourier sum with the identical cutoff for a one-step reference, then compare full fields. No production: conserved mean. Production: measured mean follows the filtered state reaction. Changing `T` between steps changes production, never overwrites `T`. |
| `eq.stage_history` | Nonlinear reaction with ≥2 ABM corrections, variable `dt`, substeps, same-time different trial states; split run at a nontrivial history depth | Compare with an independent scalar recurrence for uniform mode and a spatial reference. State-dependent RHS must be recomputed, prescribed forcing may be cached, history invalidates on step-size change; resumed trajectory matches uninterrupted under the documented restart policy. |
| `eq.input_layout` / `eq.collective` | `np=2` uneven partition, local-depth-one 3D later, one rank with bad expression or different valid coefficients; identical local shape with wrong offset | Coordinated identical error before mismatched collectives, finite timeout, no partial write; isolation on disjoint communicators. |
| `eq.restart_identity` | Save then vary one of: law parameter, reaction, role, target order, split, normalization, solver settings | Refuse incompatible restart before publishing fields, clock or history. Successful same-definition restore. No hash-only acceptance. Compare decoded data rather than raw HDF5 bytes. |
| `eq.installed_legacy` / `eq.installed_system` | Same staged install, two small external programs or modes; legacy registry and cells vs new builder | Build and run without source includes, once serial and once distributed. Compare shared observables, runtime teardown and repeated solves. Also run the real SLOTH gate; a synthetic client is necessary but not sufficient. |

For small, well-conditioned double-precision Host one-step tests start with
`max_abs_error ≤ 1e−12 × max(1, max_abs_reference)`; also check the mean
independently. Keep tighter existing pins. For longer runs, conditioning, MPI
reduction order, GPU or different discretizations, justify separate bounds from
roundoff/error analysis, independent convergence data or existing qualified tests
**before** accepting results. Test temporal and spatial refinement separately.
Do not relax gold values, change the filter or regenerate baselines to pass a gate.

### 6.2 Matrix and evidence

* **First:** Host, `Nz=1`, serial, R2C; then C2C on the same real initial state.
  Include even/odd lengths, cutoff edge, zero and Nyquist modes, a line-grid
  input preservation test. Test the actual nonlinearity; the 2/3 rule is not an
  exact projection of arbitrary cubic or non-polynomial products.
* **Same milestone:** repeat the 2D fixture on real Device hardware in both
  representations and Host in the accelerator build. Compare each to the oracle
  and to the CPU-only reference. Run the P10 negative and transfer controls.
* **Next:** legal 2D MPI layouts at two and, where useful, four ranks, with
  `OMP_NUM_THREADS=1`, nonzero offsets and global comparisons. Add `LABELS mpi`
  and a finite timeout. Then 3D serial and MPI with actual z variation. Record
  unsupported/skipped cases distinctly; never exceed [heFFTe bounds](HEFFTE_LIMITATION.md).
* **Compatibility:** legacy and assembled fixtures, direct solver and problem
  wrapper, SSI first then ABM predictor/corrector, checkpoints/retries, generated
  models, custom Host terms and plugin loading. Test source-free, flux-only and
  mixed targets. Every previously unsupported capability must still refuse until gated.
* **Performance:** record plan construction separately from warmed steady steps.
  Count density/flux transforms, derivative inverses, solver-owned bytes, history
  and peak scratch. Verify counters with instrumented execution, not two copies of
  the planner. Legacy paths gain no extra FFTs, grid-sized buffers or per-step
  collectives just for composition. One identity reaction on CH costs one extra
  density forward per evaluation; adding ten compatible reactions does not cost ten.
  No hidden CPU staging on a claimed device path. See P11 for timing policy.
* **Downstream:** for public headers, installs, changes to shared runtime, solver
  stage/scheduling, cells, ABI or promotion decisions, repeat the installed legacy
  gate and the relevant real SLOTH tests. Document unavailable dependencies as
  **blocked**, not downstream success. Do not infer GPU, MGIS, FFTW or scaling
  qualification from a default Host pass.

## 7. Implementation packets

The arrows below are dependencies, not calendar estimates. Each packet has a
specific exit test. Split large packets at the numbered steps; do not land a
public path that silently executes an unfinished branch. Where an optional packet
is skipped, leave its capability explicitly unavailable.

```text
P10: Host + Device architecture, residency and qualification throughout
P11: paired performance baselines, optimization and regression checks throughout
 ↓    ↓    ↓    ↓    ↓        (same gates apply to each subsequent spectral packet)
P0 → P1 → P2 → P3 → P4 → P4R  (remediation and release decision)
                          │
                          └→ P5 → P6 → P7  (transactions, flux/thermal, GP)
                              └→ P8         (frontends; extend as P6/P7 land)
P2 + P5 → P9                          (FV subset, no dependency on GP)
P4R + P5 + P10/P11 gates + downstream approval → P12 (optional SLOTH pilot)
```

### P0 — Characterize the boundary before refactoring

**Owner:** integration/test agent. **Writes:** tests, test-only CMake, evidence;
no production changes or SLOTH edits.

1. Record both SHAs, dirty paths, toolchain, package resolution and configured test
   inventory. Run the focused baseline and clean-install gate in §8 in separate
   environments. Keep old and candidate installs separate. Fix environmental
   ambiguity before measuring deltas; record actual failures without changing pins.
2. Add an out-of-tree fixture under `tests/installed_consumer/` using only installed
   headers. Exercise a small external `Model` subclass like SLOTH's (nontrivial
   field permutation, own `P`, flux, source, caller communicator), a registered
   legacy model, SSI/ABM save–trial–restore–retry, and reusable cell solves.
   Do not copy SLOTH implementation into Alouette. Include runtime teardown and
   validate after a second solve. Run `eq.installed_legacy` before adding the builder.
3. Characterize legacy `ComposedModel` CH + `ReactionSourceTerm` on uniform and
   nonuniform states. Log chosen `P`, local density and observed zero mode;
   distinguish legacy behavior from the desired balance. Add a refusal for two
   incompatible explicit legacy symbols **as a test of the existing check**.
4. Capture transform counts, bytes, transfers and timings on CPU-only Host,
   accelerator-build Host and real Device for existing supported reference cases;
   include a SLOTH Host baseline. Characterize existing composed Device refusal
   separately, not as the performance baseline. Pin a small real downstream
   selection from §8. If unavailable,
   native development may proceed with the installed fixture, but do not promote
   an integration-sensitive milestone as SLOTH-compatible.

**Exit:** a reproducible baseline, failure/skip list and tested consumer, not a
new frontend. A missing external checkout must not break normal Alouette builds.

### P1 — Define the equation values and resolver

**Needs:** P0. **Owner:** C++ construction agent. **Writes:** `equations/` public
headers and sources, corresponding install rules, `tests/test_equation_resolution.cxx`.

1. Implement only field/input descriptors, constants, time coefficient, self
   diffusion, local reaction, ordered equations and a resolved snapshot. Use
   explicit numeric values or parameter references. Keep identifiers stable; do
   not expose private descriptor indices as serialized field names.
2. Implement §3.2 resolution and canonical definition; separate local validation
   from the communicator-bound check. Provide read-only introspection (field map,
   terms, dependencies, diagnostics) and errors with paths such as
   `equations[1].rhs[2].coefficient`. Add the remaining descriptors in their packets.
3. Design the resolved values and their bounded, trivially copyable kernel
   descriptors together. Test safe capacity failures and compile both Host and
   Device launchers against representative packs before freezing the API.
4. Use a test-only factory until the first public recipe lands. Test equality of
   recipe expansion and hand assembly, predictable ordering,
   invalid values, duplicate/incompatible definitions, lifetime and deterministic
   serialization. Compile the public headers from a standalone installed client.

**Exit:** `eq.resolve`, `models.physics_identity`, legacy `wave2.composed_model`.
No solver or schema codegen diff. A fresh process resolves the same descriptor
without initializing a solver or reading a source declaration from disk.

### P2 — First executable slice: constant heat and reaction–diffusion

**Needs:** P1. **Owner:** spectral assembly agent. **Writes:** `assembly/`, minimal
shared evaluator extraction, recipe factories, private P10 device preflight and
dispatch plus focused tests.

1. Add the owning factory and adapter described in §4. Resolve diagonal diffusion
   and one identity group per target through the ordinary `Model` interface.
   Reuse `ScalarExpr` and extract a shared field/parameter binder if necessary.
   Do not alter the legacy POD execution order. Implement explicit absence of
   energy; direct energy queries must fail before expensive work for this path.
2. Add `heat` and `reactionDiffusion` factories. Prove a second field can drive a
   reaction, and two equations can read each other from the same stage. Begin with
   Host SSI, then Device SSI **in this packet**, R2C and C2C; verify input
   preservation, no unnecessary derivatives and documented unsupported requests.
   Implement rank agreement before planning. Prove a warmed resident heat step
   performs no full-field transfers or workspace allocation.
3. Add `eq.heat_mode`, `eq.collective` and a two-field linear coupled-mode matrix
   oracle. With diagonal `L` and explicit off-diagonal `R`, check
   `(I−hL)⁻¹(I+hR)u` for `S=0`, not a sequential field sweep. Repeat after swapping
   registration order and remapping by name.

**Exit:** direct solver from an installed builder on both targets; normalized
source and diffusion, MPI agreement, residency, paired performance and standalone
lifetime verified. No `Problem` mandatory. Do not
start general symbolic manipulation to recognize an arbitrary diffusion expression.

### P3 — Multiple density multipliers and stage accounting

**Needs:** P2. **Owner:** time/FFT agent; sole writer of the shared stage loop.
**Writes:** adapter plan, `src/time/`, minimal private solver state, workload
report, tests. Preserve `Model.h` virtual contract.

1. Add scaled Laplacian-of-local-law and dissipative fourth-order descriptors.
   Verify plan grouping directly: `1, −0.6q, 1` produces two groups, not three
   or one. Different scaled multipliers stay distinct until an explicitly verified
   optimization. Distinguish zero-density, one-group and multi-group targets.
2. Bind once at setup. Modify only the density path around
   [`StabilizedSemiImplicit.cxx:636–665`](../src/time/StabilizedSemiImplicit.cxx);
   adjust constructor symbol binding and scratch accordingly. Implement §4.2.
   Use the existing divergence, forcing and update machinery unchanged. Preserve
   `advance` clock semantics and R2C substep hoisting vs C2C unhoisted order.
3. Update `workloadReport()` (lines 406–486) and `WorkloadReport.h`: legacy
   arithmetic unchanged; assembled density forwards count executed groups, not
   fields or syntax nodes. Report workspace and distinguish per-evaluation counts
   from whole-step counts, including substeps, repeated correctors and cached
   prescribed forcing. Prove measured and declared counts agree for new cases.
4. Run `eq.group_modes`, `eq.stage_history`, `eq.restart_identity` on **direct
   solver checkpoints**. Include a multi-group field next to a single-group and
   a frozen field. Test zeroed scratch and invalid-registration coordination.
   Check [`AdamsBashforthMoulton.cxx`](../src/time/AdamsBashforthMoulton.cxx)
   corrector reentry around lines 390–475. No duplicate stepper.

**Exit:** both FFT kinds, Host and Device SSI/ABM, direct restart and §5 downstream regression
green. Revert the opt-in stage path if legacy arithmetic or counts change. Fusion
of real-space kernels alone does **not** satisfy this packet.

### P4 — AC and CH recipes, thermodynamic laws and the installed milestone

**Needs:** P3. **Owner:** phase-field agent. **Writes:** recipe/law bindings,
fixture(s), installed consumer extension, paired C++ example and theory note.

1. Pick one verified bulk energy per recipe. Start with a supported double well
   and the `spinodal_ch` convention in
   [`free_energies/spinodal_ch.json`](../free_energies/spinodal_ch.json).
   Reuse a verified law or expose a narrow generated local evaluator from existing
   SymPy codegen. Bind energy and derivative together with the law version; **never
   hand-code a new free-energy derivative**. Do not treat a whole generated model's
   RHS as a raw derivative without accounting for signs, mobility and split.
2. Expand `AC: Lφ κ Δφ − Lφ f_φ` and `CH: −Mκ Δ²c + M Δ f_c`. Carry `κ` for
   energy and `S` for time stepping separately. Expose one law shared by multiple
   fields without double-counting energy. Compare actual kernel derivatives to
   independent finite differences and established fixtures on nonuniform samples.
3. Compare closed CH to the generated model with **its actual parameters**,
   then run the explicitly driven version from §2. Verify balance classification
   and `eq.ch_production`; do not test monotonicity on a driven system. Add AC
   relaxation/interface and CH linear-mode, mass, stability and refinement checks.
4. Extend P0's external consumer with `eq.installed_system`; demonstrate adding
   reaction without editing the recipe, constructing two systems concurrently,
   using `solver.grid()` offsets and changing an input between steps. Re-run
   the unchanged legacy consumer and SLOTH suite from precisely the candidate prefix.

**P4 acceptance targets (review at P4R):** a C++ user can build and solve closed and
driven systems on both targets without custom `Model` classes. Legacy usage
remains the default. Publish the supported subset, denied cases, conservation/
energy evidence, P10 parity and residency traces, and P11 cost measurements
for both targets. Do not claim SLOTH itself now accepts driven CH.

### P4R — Remediation and qualification before P5

**Needs:** P4 implementation. **Status:** Qualification passed (2026-12-27,
candidate `952366a`; see §10). Both static review items are closed.
Start with P4R.1. P4R.2 may proceed
independently. Coordinate test registration through one `tests/CMakeLists.txt`
owner. Complete P4R.3–4 before tuning; run P4R.6 on the settled implementation.
Each owner supplies focused tests and §9 evidence. No SLOTH source changes.

1. **P4R.1 — Collective setup (solver owner).** In
   `src/time/StabilizedSemiImplicit.cxx`, agree on assembled vs legacy dispatch
   on the solver communicator **before** route-specific collectives, including
   CPU-only builds. Coordinate local preflight errors and bounds/allocation
   failures in `verifyCollectiveAgreement` before the next broadcast. Avoid
   per-step checks. Extend `tests/test_equation_collective.cxx`: mix legacy
   and assembled models across two ranks, then inject one invalid `dt` on
   one rank. Require a coordinated exception on every rank, not a timeout or
   MPI abort. Set a finite CTest timeout and `mpi` label. Retain matching
   routes and disjoint `MPI_COMM_SELF` solves as positive controls.
2. **P4R.2 — Energy semantics (equations owner).** In
   `src/equations/EquationSystem.cxx` and the recipe declarations, check the
   resolved terms, not recipe names. A declared bulk law and absence of a
   reaction do not prove dissipation. Verify derivative sign, target, law,
   mobility and gradient coefficient against the actual evolution. Use one
   authoritative κ or reject conflicting declarations. Default unproven
   compositions with an energy to `Diagnostic`; reject unsupported explicit
   `Dissipation`. Preserve `None` when no energy is defined. Test uphill
   `+df/dφ`, mismatched derivative fields, added nonvariational terms and
   recipe κ=0.5 vs diagnostic κ=0.1. Retain closed AC/CH, driven CH,
   hand-built equivalence and restart identity checks. Document any identity
   change. Continuous dissipation does not guarantee monotonicity at every `dt`.
3. **P4R.3 — Positive Device tests (accelerator owner).** Register the P10
   `eq.device_*` families in `tests/CMakeLists.txt`. Exercise actual solver
   construction, steps, diagnostics and restart for heat, AC, closed and
   driven CH. Compare CPU-only Host, accelerator-build Host and explicit
   Device against §6 oracles. Cover both FFT kinds, SSI and ABM correctors,
   2D before 3D, then staged MPI. Include the installed client and warmed
   residency checks. A refusal test, portable kernel or skipped run is not
   positive coverage. *(Status 2026-12-26: `build-gpu` compilation and the
   existing GPU/FFT regression suite are now unblocked and passing on this
   CUDA host — see the 2026-12-26 GPU build entry in §10; registering the new
   `eq.device_*` tests and completing the four acceptance checks below remain
   open.)*

   **P4R.3 acceptance checks from the implementation review:**

   * **Multiplier contract.** Reconcile `SpectralAssembly.h` documentation,
     `SpectralModel::nonlinearSymbol` and `fillAssembledSymbols`. The grouped
     solver bypasses the legacy multiplier; its passing tests cannot detect a
     Device placeholder of one. Test frozen and group-less slots (zero),
     identity (one) and CH (`−M q/C`) at zero and nonzero modes. Reject
     single-density access for multiple groups on both targets without
     rejecting grouped solves. If Device setup needs only `L`, separate that
     operation rather than exposing a dummy `P` as a valid multiplier.
   * **Transactional restart.** In `StabilizedSemiImplicit::restoreHostState`,
     validate finite time and every staged field collectively before mutation
     on both targets. Inject NaN/Inf on one rank in a late field, and separately
     test invalid time via direct restore. Exercise corrupted checkpoint input
     too. Require coordinated refusal with fields, clock, metadata and ABM
     history unchanged; compare the next valid step against a clean control.
   * **Staging and accumulation.** Audit `FieldAccess` in `SpectralAssembly.cxx`
     and `DeviceStep.cxx`. `preserve=false` is appropriate for complete
     overwrites, not for reads of a pending Host edit. Test overwrite and
     read-modify-write separately with staged data, first-group assignment,
     subsequent additions and live leases. Verify `markWritten` and avoid
     adding unnecessary uploads to resident steps.
   * **Kernel input bounds.** Before filling the fixed-size pointer pack in
     `evalAssembledDensityGroup`, establish capacity and presence of every
     referenced slot. Test the maximum, one over capacity and missing inputs.
     Validate stable invariants at binding where possible; malformed inputs
     must fail before a kernel launch, not via a device fault.

4. **P4R.4 — Benchmark instrumentation (performance owner).** Replace literal
   thread/transfer claims in `tests/bench_p4_phase_field.cxx` with observed
   configuration and counter deltas around fenced, warmed loops. Compare
   executed FFT counts with `workloadReport()` predictions. Separate estimated
   bytes from measured allocations and peak memory. Validate counters with
   a known transfer outside timing; mark unavailable metrics as unavailable,
   never zero. Require P11 traces and same-target comparisons.
5. **P4R.5 — Compatible local reactions (assembly owner).** Profile one
   `0.1*(T-c)` versus ten `0.01*(T-c)` contributions in the P4 benchmark.
   Try one traversal for compatible terms without changing dependency order,
   filtering or multiplier grouping. Compare fields, mean production, seven
   transforms per step for this fixture, launches, memory and elapsed time on
   each target. Keep the unfused path where faster. Record a measured decision
   even if no optimization is retained.
6. **P4R.6 — Integration (validation owner).** Run §8A–C and P10/P11 on the
   same candidate revision, with separate native, coupling and GPU builds.
   Re-run `fft.r2c_ceiling_2d_np40` with sufficient slots or documented
   oversubscription for correctness only. Verify installed consumers and
   unchanged SLOTH ON/OFF controls. Check individual test names, skips,
   failures and profiler evidence, not just aggregate exit status.
7. **P4R.7 — Release decision (review owner).** Append a dated §10 record
   with revision, exact commands, exit codes, logs, hardware matrix, numerical
   errors, timing distributions and trace locations. Reconcile each item above
   as passed, failed or blocked. Keep historical results separate from reruns.

#### P4R static review — 2026-12-27

The review of `952366a` did not rerun qualification or identify a solver
failure. The focused verification for both items is recorded in §10.

* **P4R.3 — Populated ABM history (closed).** `tests/test_equation_restart.cxx`
  now advances three steps before injecting invalid restores. Each refusal must
  preserve fields, clock and restart metadata, then match the clean continuation.
* **P4R.4 — Missing memory metrics (closed).** The benchmark now distinguishes
  unavailable `VmRSS` and `VmHWM` values from measured zero. See §10.

**Recommended, not a gate:** Extend the Host-only bounds cases in
`tests/test_equation_groups.cxx` to explicit Device execution. Check the
maximum valid pack, one over capacity and missing referenced slots. The
current validation precedes execution dispatch; retain that ordering.

**Exit:** P5 and release-candidate status require reviewed P4R.1–7 evidence,
including real Device execution and P11 measurements. Missing hardware or
unresolved failures leave P4R open; do not waive the gate.

### P5 — Problem transactions, coupling and restart

**Needs:** P4R passed. **Owner:** problems/persistence agent. **Writes:** `src/problems/`,
associated headers, narrowly scoped persistence and coupling tests.

1. Reuse `SpectralEvolutionProblem::setModel`. Bind canonical slots to explicit
   state names, validate geometry/decomposition/communicator and preflight all
   destination fields before copy. Report reads including auxiliary inputs and
   writes excluding frozen fields. On the new path never publish a read-only
   input; compute optional diagnostics only when defined. Keep legacy behavior
   for legacy callers unless independently reviewed.
2. Model a trial explicitly. At the start of `[t,t+dt]`, retain accepted time,
   evolved fields and any non-field history. Each Picard trial recomputes from
   the accepted time-level data with the latest *coupling inputs*; it must not
   integrate a second physical timestep. Commit once on success. On refusal or
   nonconvergence restore fields, solver time, history, caches and law state.
   Reuse staged ABM restore APIs; `FieldState::revert()` alone is insufficient.
   If a mode cannot honor rollback, refuse it before the trial. Post-process once
   after a successful commit, never per rejected iteration.
3. Verify against [`Coupling.cxx`](../src/problems/Coupling.cxx), especially the
   Picard union of `writes()`. Inject a one-rank failure **after** a spectral trial,
   retry and compare the next two accepted steps with a clean trajectory. Include
   changed inputs, an unchanged input hash, nontrivial ABM history and a problem
   with no energy. Check time, residual and output count as well as arrays.
4. Treat [`Checkpoint.cxx`](../src/io/Checkpoint.cxx) solver persistence and
   [`PostProcessing.cxx`](../src/problems/PostProcessing.cxx) `save/loadFieldStateH5`
   as different contracts. For new composed runs, persist a versioned problem and
   mapping identity plus necessary numerical/clock/history data, validated
   collectively **before mutation**. Preserve existing file readers. If initially
   limited to SSI state restart, refuse exact ABM continuation from a state-only
   file. Do not call a cold restart equivalent. Never relax legacy identity gates.

**Exit:** `eq.input_layout`, `eq.trial_retry`, `eq.problem_restart`, existing
`wave3.problems_coupling*`, `checkpoint.integration*`, `phase3.abm_checkpoint_*`
and downstream history replay pass. Unimplemented persistence modes refuse loudly.

### P6 — Derived slots, conservative transport and thermal phase field

**Needs:** P5. **Owner:** transport agent. **Writes:** resolver/assembly and
specialized thermal-law reuse plus tests. Land as three measurable increments.

1. Resolve named local derived chains; add cycle/unknown-dependency tests.
   Materialize once per stage when reused. Separate reported full-state output
   from filtered evaluation inputs. Define gradients only for verified operands:
   a gradient of a sampled nonlinear expression and a pointwise chain rule need
   not match on a truncated grid. Pin the chosen convention in the formulation.
2. Add conservative `div(A grad v)`. First test a prescribed scalar variable
   diffusivity against an independent manufactured field and mean balance. Use
   `FieldCapabilities` to share gradients by input and sum compatible fluxes by
   target. For a numerical reference split `+A_ref Δu` implicit, include exactly
   `−A_ref Δu` explicitly with the established filter convention. No expanded
   product-rule transport. Test high-frequency variable coefficients, zero mean
   divergence, no double reference subtraction, and two targets reading one gradient.
3. Assemble `phi,H` using `H=cp T−S_L h(phi)`, `T=(H+S_L h(phi))/cp`,
   phase driving derivative at **fixed T**, `div(α grad T)` and implicit
   `A ΔH`, **not** `A ΔT`. Preserve the chain-rule flux in
   [`ThermalPhaseField.cxx`](../src/models/ThermalPhaseField.cxx) and
   [latent-sign convention](DESIGN_THERMAL_LATENT_SIGN.md). No extra latent
   source in the enthalpy equation. Add optional signed volumetric `Q` to `H`.

**Derived-slot convention (increment 1).** A slot denotes a pointwise value,
not an evolved field. For example, if `a = u*u` and `b = a+u`, both `b` and
any other consumer of `a` read the same evaluation of `a` within a stage.
With filtered input `v = P(u)`, the stage reads `a = v*v`, not `P(u*u)`.
Reporting `b` on the full state instead gives `u*u+u`. Never reuse a stage
value for reporting or across a predictor, corrector, or retry. A scalar
definition alone does not authorize either `grad(P(u*u))` or `2*u*grad(u)`;
the transport formulation must explicitly choose and verify its gradient.

**Conservative transport (increment 2).** In C++, add `transport("v", "A")`
to the equation for `u`. The first argument names an evolved or frozen field;
the second is a scalar expression and may use local derived slots. With `P`
the stage filter, form `A(P state) grad(P v)`, sum the fluxes for `u`, then
take their filtered spectral divergence. Multiple targets can read the same
gradient. No derivative of the coefficient expression is required.

For self transport, `transport("u", "A", r)` puts `r Δu` in the implicit
operator and subtracts `r Δ(P u)` once from the explicit right-hand side.
For a retained mode with no other terms and unit time coefficient, the SSI
increment is `dt * div_hat / (1 + dt*r*|k|²)`, where `div_hat` is the
physical flux divergence before compensation. The reference changes the
finite-step update, not the physical diffusivity.

**Thermal recipe (increment 3).** `thermalPhaseField(params, Q)` uses a
spatially uniform signed heat source (default zero). In a periodic domain,
one SSI step changes mean `H` by `dt * Q`, even as `phi` evolves. Temperature
is reconstructed for output, not evolved. For the flux, evaluate
`grad T = (grad H + S_L h'(phi) grad phi) / cp` on the filtered stage.
Differentiating a sampled temperature instead would change the discrete
operator. The implicit split acts on `H` with
`A = (alpha_alpha + alpha_beta) / (2 cp)`.

**Exit:** match legacy thermal and composed reference fields and derived `T`,
then independently check enthalpy balance with/without `Q`, latent sign, constant
phase limit and a z-dependent case. Run `thermal.phase_field*`,
`thermal.flux_conservation`, `wave2.composed_model`. Energy here is diagnostic.

**P6 verification (`773048a`, `3ed6357`).** The focused host selection
(`eq.*`, `thermal.phase_field*`, `thermal.flux_conservation`,
`wave2.composed_model`) passed 26/26. The CUDA `eq.device*` selection passed
8/8 on one NVIDIA T400. After five SSI steps, the largest absolute difference
in `phi` or `H` against legacy host thermal evolution was `1.11e-15` across
2D/3D and R2C/C2C. The warmed single-rank residency check recorded no explicit
Field transfers. Two MPI ranks shared that GPU; this does not test multi-GPU
scaling. Signed heating and cooling were checked on the host.

### P7 — Grand potential; decide separately about FissionGas

**Needs:** P6. **Owner:** thermodynamics agent. **Writes:** GP recipe, local
constitutive bindings and tests; specialized production models remain independent.

**First increment — `grandPotential(params)`.** The recipe stores `phi` and
`c` and reports `mu`. For phase `a`, `c_a = c_eq_a + chi_a (mu - mu_eq)`.
The mixture constraint `c = h c_alpha + (1-h) c_beta` determines a single
chemical potential shared by the two equations. The bulk diagnostic is the
interpolated **Helmholtz** energy evaluated at those phase compositions plus
the barrier. The phase force instead uses the difference of grand potentials.

`reference_diffusivity = -1` selects `M/min(chi_alpha, chi_beta)`; zero selects
fully explicit composition transport. A nonnegative override changes the SSI
split, not the physical mobility. Restart requires the same resolved split.
This increment covers one order parameter and constant mobility only.

**Variable mobility (two phases).** Leave `alpha_mobility` unset to retain the
diagonal constant path. Set it to select flux transport, with `mobility` giving
the beta endpoint. Equal endpoints still select the flux discretization. For
`h = h(phi)` and `chi = h chi_alpha + (1-h) chi_beta`, differentiating the
composition constraint gives

```text
M = h M_alpha + (1-h) M_beta
J = M / chi * [grad c - h'(phi) (c_alpha(mu) - c_beta(mu)) grad phi]
```

Use the filtered physical fields and their spectral gradients. Do not take
the gradient of a sampled nonlinear `mu`. These two discrete operations need
not agree on a truncated grid, even at equal endpoint mobilities. Compare the
constant limit on resolved modes, and reject a restart across discretizations.

**Multiple order parameters.** `grandPotential(MultiOpGrandPotentialParams)`
uses one OP per phase (2–16) plus a single conserved composition. This is
the normalized square switch `h_i = eta_i² / sum_j eta_j²`, not the one-OP
cubic or quintic convention. The phase list follows `phi_fields` order.
The common chemical potential satisfies `sum_i h_i c_i(mu) = c`. For the
switch contribution to the phase force, subtract the weighted mean grand
potential from each phase grand potential before multiplying by
`2 eta_i / sum_j eta_j²`. Multi-OP transport uses constant mobility only.
An all-zero OP vector is undefined, including when it occurs only in a
filtered stage. When testing a refusal, put the singularity on just one
rank and check that all ranks can subsequently evaluate a valid state.

1. Start with two phases and one order parameter. Solve for `μ` from stored
   composition using the existing parabolic-law convention. Compare the **executed
   kernel** on 441 nonuniform unequal-`χ` states, not only an output accessor.
   Verify the field export and an actual transport step. Then add multi-OP cases
   with validated phase counts and shared quantities evaluated once per point.
2. Preserve the constant-`M` split `L_c=−D_ref q`, `P_c=−q`,
   `n_c=M μ−D_ref c`. For variable mobility use `div(M(phi) grad μ)` with its
   own reference compensation. Compare constant and variable limiting behavior
   without replacing the pinned constant path. `D_ref` is numerical. Check
   Helmholtz/Lyapunov bookkeeping, not grand potential as a monotone surrogate.
3. Run `m3.coupling`, `m3.thermodynamics`, `m3.reference_split`,
   `m3.transport_conservation`, `m3.mms`, `m3.varmob` and targeted assembled
   equivalents. Include refusal for invalid susceptibility and a changed split
   on restart. Keep [variable-mobility design](DESIGN_M3_VARIABLE_MOBILITY.md).
4. **Decision only:** map `FissionGas` production, guarded-cell collectives,
   `kimParameters()`, barrier and derived outputs to supported primitives. If
   anything is missing or slower without justification, keep the specialized
   model. Migration requires a separate reviewed design, unchanged SLOTH factory,
   baseline, bubble, interface, rank, restart and 3D evidence. No generic rewrite
   to meet a class-count target.

**FissionGas decision: retain the specialized model.** Generic phase fields,
barriers, source terms, and conservative fluxes cover parts of its equations,
but a single-composition GP law does not provide the coupled gas and vacancy
state, separate production and reference coefficients, or the shared guarded
evaluation in `src/models/FissionGas.cxx`. In particular a local derived slot
cannot replace `derivedField`'s collective guarded-cell failure handling.
Keep `kimParameters()`, the Kim barrier and species kernels, derived outputs,
and SLOTH factory unchanged. No migration or performance equivalence is claimed.

**P7 focused verification.** The host selection comprises `eq.*`,
`wave2.composed_model`, and the six `m3` tests in item 3 (28 tests).
`m3.varmob` checks the assembled flux against analytic gradients, while
`wave2.composed_model` checks the constitutive kernels, resolved-mode limit,
Helmholtz energy and multi-OP stepping. The eight CUDA `eq.device*` tests
on one T400 include 2D and 3D R2C/C2C variable-mobility comparisons against
the generated host model (five SSI steps, maximum field error `1.221e-15`).
Host and device restart tests exercise 16 OPs plus composition, reject a
singular switch at one global cell during both energy and stepping, then
restore a valid state and evaluate `mu`, energy and a step. MPI runs use two
ranks sharing the same GPU for CUDA. These checks do not qualify separate
GPUs, HIP/SYCL, multi-OP variable mobility or the CLI/Python recipe frontends.

**Exit:** checked GP subset matrix, explicit deferrals and no FissionGas change
by implication. Alouette's `c`-based GP and a SLOTH chemical-potential-facing
coefficient model are not presumed interchangeable.

### P8 — One construction path for C++, Python and `alouette run`

**Needs:** P5 and each recipe's own gate before exposing it. **Owners:** one
serialization owner first, then CLI and Python agents in disjoint files. The
integration owner registers shared tests, examples and documentation.

**P8a — Schema and conversion.** Use a versioned **runtime equation description**
inside `problems[i].model`, exclusive with named, plugin and `jit_spec` forms.
Do not overload codegen Schema v2 or expose internal PODs. A proposed **fragment**
for a `spectral_evolution` problem (outer `domain`, `fields`, `coupling` omitted):

```json
{
  "kind": "spectral_evolution",
  "name": "driven_transport",
  "model": {
    "equationSystem": {
      "version": 1,
      "name": "open_ch",
      "parameters": {"rate": 0.02},
      "fields": [
        {"name": "c", "role": "evolved", "layout": "conserved"},
        {"name": "T", "role": "input", "layout": "nonconserved"}
      ],
      "equations": [{
        "target": "c",
        "timeCoefficient": 1.0,
        "rhs": [
          {"kind": "cahn_hilliard", "mobility": 0.6, "kappa": 0.15,
           "bulkLaw": {"kind": "symmetric_double_well", "scale": 1.0}},
          {"kind": "reaction", "expr": "rate*(T-c)"}
        ]
      }]
    }
  }
}
```

Here `cahn_hilliard` is shorthand for the **RHS contributions** of one recipe;
it must not add another time term. Define the example bulk law explicitly as
`scale × (c²−1)²/4`. Keep the absolute-scale convention and stabilization explicit
in the expanded form. System field roles do not allocate another state: bind by
name to `config.fields`, which owns initial data/history. Do not silently use JSON
order as model order (`T` precedes `c` internally here). Require an explicit map
for renames. Resolve parameters from one documented scope; reject duplicate
sources of truth. Implement one C++ converter and strict unknown-key/version
errors. Distinguish user input, normalized definition and execution-plan report.
Prove round-trip and equality with the direct builder after expansion.

**P8b — CLI.** Extend [`buildSpectralModel`](../src/cli/sim_run.cxx) around
lines 863–969 and validation at 1526–1591. `--describe composed` currently
advertises terms without a corresponding construction branch. Make discovery
truthful and show the actual new syntax and unsupported combinations. Keep
existing scalar `--set` rules and `--jit` opt-in. `--dry-run` must resolve
names, roles, normalized parameters, capabilities, group count, scheme/BC
compatibility and requested execution without stepping or creating output.
Do not claim allocation-free dry-run if grids or plans are built. Record the
resolved definition, mapping, scheme and FFT stack in the run manifest, not just
a model label. Enforce P5 before `--restart` can mutate state.

**P8c — Python.** Bind the values/factories and resolver, not a second parser or
per-cell callback system. Return an owning `Model`-compatible object. Check
holders in `src/python/{model,problems,solver}.cxx`, especially the borrowed
pointer plus `keep_alive` at `problems.cxx:1010–1025`. Test temporary builder
destruction, `gc.collect()`, solver lifetime, rebinding, communicator lifetime
and session teardown. Maintain SPMD call ordering, release the GIL around
blocking C++ work per existing policy, and preserve `(Nz,Ny,Nx)` arrays.
Do not expose device pointers or enable implicit Python JIT.

**Exit:** one paired example beside [example 16](../examples/16_composable_multiphysics/)
with C++, `.py`, JSON and README, covering elementary heat and a driven recipe.
Compare full canonical definition, initial state, a one-step solution, final
fields and balances across all three frontends. Add `eq.cli`, `eq.python`,
`eq.frontend_parity` and negative tests for unknown keys, missing input, bad
override, mixed plugin modes and restart mismatch. Run `wave4.run_cli`,
`wave5.problems_api`, `examples.python_smoke`, `wave1.*`. Preserve the legacy
`phase_field_run`, `fission_gas_run` and existing example inputs.

**P8 verification (`bd43172`..`7859e8c`).** Delivered P8a strict runtime
equation JSON conversion, normalization and plan reporting (`Runtime.h`/`.cxx`,
`StrictJson.h`), P8b `alouette run` `model.equationSystem` support (truthful
`--describe composed`, `--dry-run` discovery, manifest provenance, P5
identity-checked `--restart`, `outputs.vti.initial`), P8c Python builders,
converter, ownership and P5 checkpoints with unified `"device"` / `.transport()`
reporting across `Solver`, `FieldState`, `SpectralEvolutionProblem`,
`ThermalCell` and `MechanicsCell` (preserving `device="cuda"` as an input
alias), paired `examples/17_composable_equations` (C++, `.py`, `heat.json`,
`driven.json`, `README.md`), `docs/USER_MANUAL.md`, and the 3-arg forwarding
`SpectralModel::explicitRhs` override (eliminating `nvcc #611-D` warnings on
`SpectralAssembly.h`). Full suites on `7859e8c` (`OMP_NUM_THREADS=1`, 0 skips):
- `./scripts/check_docs.sh`: warning-clean (`doxygen 1.9.1`).
- `build-p4r-host` (CPU-only, `alouette` env, 300 tests): serial `186/186`
  passed (`103.98 s`); MPI `113/114` passed (`217.99 s`), with the lone failure
  `fft.r2c_ceiling_2d_np40` (40 OpenMPI slots requested on 24-core host) passing
  on rerun with `OMPI_MCA_rmaps_base_oversubscribe=1` (`0.73 s`).
- `build-gpu` (CUDA T400 `sm_75`, `alouette-gpu` env plus `kokkos@4.7.04`
  `cuda_arch=75` linked via `DT_RPATH`, 390 tests, 0 `Kokkos::Cuda::initialize`
  arch warnings): serial `234/235` passed (`341.32 s`), with the lone failure
  `eq.cli` (`120 s` timeout under 24-way parallel `ctest` contention) passing
  standalone (`18.23 s`); MPI (`ctest -j1 -L mpi`) `154/155` passed
  (`481.08 s`), with `fft.r2c_ceiling_2d_np40` passing on rerun with
  `OMPI_MCA_rmaps_base_oversubscribe=1` (`15.95 s`).

Limits: single NVIDIA T400 (shared GPU for multi-rank CUDA MPI); no
separate-GPU/multi-GPU scaling, no HIP/SYCL hardware qualification, and no
SLOTH rebuild or P11 performance qualification in this pass.

### P9 — Optional second lowering: 2D mixed-boundary FV

**Needs:** P2 + P5. **Owner:** boundary agent. **Writes:** separate FV factory
and boundary tests. No changes to the FFT loop. Bind to frontends after P8.

1. Select the subset `C ∂t u = div(D grad u) + Q`, one scalar target, positive
   constant `C`, nonnegative constant `D` and a source representable by the
   existing `Coefficient` API. Map to `setMassScale(C)`, `setDiffusivity(D)`,
   `setReaction(Q)` and explicit BCs on `BoundaryEvolutionProblem`. Use original,
   **not spectrally normalized**, values. Preserve harmonic faces, the SPD
   contract and PCG tolerances. Keep `SteadyConductionProblem` distinct.
2. Extend to lagged state-dependent coefficients only where `reads()` and
   stage semantics are representable. `setDiffusivityFn` currently takes a
   scalar input; extra read names alone do not supply a general coupled evaluator.
   Refuse unsupported dependencies, CH/fourth-order operators, periodic spectral
   flags, wrong domain, 3D and unqualified device execution. No silent fallback.
3. Use an insulated-domain constant-production balance and a Dirichlet analytic
   profile, then a common manufactured smooth solution with compatible BCs.
   Compare each discretization against its own discrete oracle and refinement
   limit; do **not** demand equality of FFT and FV arrays at fixed resolution.

**Exit:** `eq.boundary_subset`, `wave3.generic_boundary_fv*`, `bc.*`; publish a
capability table. No inference that Alouette is an FE solver or that SLOTH should
route its FE problems through this backend.

### P10 — Mandatory Host/Device work in every spectral packet

**Starts with:** P0, not after P4. **Owner:** each feature author owns the
portable implementation. An accelerator validation owner verifies it on hardware.
Do not fork the physics into `HostEquation` and `CudaEquation` implementations.

| Packet | Required deliverable before closing that packet |
|---|---|
| P0 | Three configurations: native CPU-only; Host selected in a GPU build; explicit Device in that build. Inventory current refusals, linked FFT libraries, memory/transfer counters and profiler availability. |
| P1 | Portable lowered law/field packs, bounded expression tests and execution capability report. Refuse unsupported residency and pack sizes early. |
| P2 | Actual Device solver setup, normalized symbols, identity density, no-energy diagnostics, warmed resident heat step and installed-client smoke. |
| P3 | Resident grouped scratch, correct filter/multiplier/accumulate sequence, SSI/ABM with repeated correctors, restarts and source cache controls. No repeated uploads of a static plan. |
| P4 | Portable bulk derivative and energy kernels; direct CH/AC parity, driven balance, two independent instances, installed consumer and paired benchmarks. |
| P5 | `FieldState` copies preserve residency. Trial retry uses resident state/history snapshots, not a bulk Host checkpoint per iteration. Test rollback after a one-rank failure, staging leases and explicit checkpoint I/O. |
| P6/P7 | Resident derived values, gradients, flux and split compensation, fixed-T thermal force, unequal-χ GP kernel and both mobility paths; verify selective memory and reuse. |
| P8 | C++/CLI/Python select the same backend and expose effective execution/transport. Host remains default. Test device output copies, restart, refusal, SPMD and cleanup. |
| P9/P12 | Keep existing Host paths. A staged FV path or Host FE exchange is not resident computation by definition. Report the exact transfer boundary, execute paired tests for any new accelerator mode and gate it independently. |

**Implementation checks.**

1. Inspect `StabilizedSemiImplicit.cxx:220–258`, private
   [`DeviceThermodynamics.h`](../src/models/DeviceThermodynamics.h),
   `tools/codegen_registry.py` and §4.3. Dispatch by capability/type, never model
   name. Check all needed operations before allocating a partial plan. Legacy
   arbitrary Host callbacks and MGIS remain explicit Host-only cases; a new
   built-in spectral operator cannot use that exemption.
2. Use typed views, `FieldAccess` lease/residency/alias checks and `markWritten`.
   Keep bulk field data and history in their execution space. Stage only at
   declared interfaces. No implicit `hostData()` reads for logging, hidden
   synchronous copies for scalar inspection, or repeated packing of whole fields
   for trial snapshots. Keep the existing `can_fail_locally` coordination and
   complete asynchronous error checks before peers enter a collective.
3. Exercise staged distributed transport first. Qualify `DeviceTransport::Aware`
   only with a verified device-aware MPI installation and device-buffer tests.
   Keep the same decomposition and collective schedule, compare results, record
   rank-to-device map, actual staging and communication time. Shared-GPU
   correctness is not a scaling result. No silent change in transport policy.
4. Run each numerical test with identical inputs on all three configurations.
   Compare complete fields, recovered quantities, diagnostics, time, balances,
   step history and restart continuation. Check every target against an independent
   oracle as well as against its peer. For Host↔Device restart, exercise the
   documented compatible policy or verify a transactional refusal; never silently
   discard history. Preserve explicit no-GPU, bad residency, live lease, missing
   hook and communicator-mismatch negative controls.
5. Add `eq.device_2d_*`, `eq.device_3d_*`, `eq.device_residency_*` and
   `eq.device_mpi_*` with the project's skip/label conventions. Retain the
   generated and handwritten device tests. Gate new kernels with available
   memory/race diagnostics and profiler traces as in [M7](DESIGN_M7_GPU.md).

**Exit:** a capability matrix per operator, FFT kind, scheme, build, execution,
transport and hardware. Without hardware, the feature may be reviewed as a
prototype but its dual-target gate is **blocked**, not waived. Preserve portable
Kokkos implementation for HIP/SYCL; report hardware coverage separately from
source portability. No inferred multi-GPU or SLOTH GPU qualification.

### P11 — Cost audit, selective optimization and promotion

**Starts with:** P0 baselines, P1 construction cost, P2 first paired solves;
repeat for each packet. **Owner:** performance agent, read-only diagnosis first.
The feature owner implements and rechecks tuning before promotion.

1. Compare equivalent physics and normalization, identical accepted time horizon,
   FFT backend/kind, compiler, release flags, MPI binding, threads and diagnostic
   cadence. Use a small embedded cell and a transform-dominated grid (suggested
   `64²`, `512²`, then `64³` if memory allows). Include repeated trials on one
   instance, multiple cells, CH, thermal flux, and driven CH with one vs many
   compatible reaction terms. Compare the latter against an independently
   correct two-transform implementation, not a legacy solve missing production.
2. Measure construction, first step, warmed steps, diagnostics and data transfer
   separately. Record warm-ups, steps, repetitions (at least five paired trials),
   median, range, slowest rank and peak bytes. Alternate baseline/candidate order;
   disclose variability. Use fixed seeds and actual transform/kernel counts.
3. **Proposed review triggers, not measured promises:** any extra FFT or full slab
   for unchanged legacy cases, or reproducible median step slowdown above 5% on
   legacy or 10% on equivalent assembled cases, blocks default promotion pending
   diagnosis or documented approval. If noise masks the comparison, rerun or
   report inconclusive. The intentional additional transform for a different
   physical operator is not a regression. Report plan amortization for short runs.
4. Optimize only measured bottlenecks: remove repeated allocations, reuse derivative
   slots, then fuse compatible pure pointwise kernels. Existing `runExplicitRhs`
   has separate launches per term; fusing is **different** from grouping by `P`.
   Preserve reduction order, cache lifetimes, filtering and failure points. Keep
   the unoptimized evaluator as a test oracle until independently covered.

5. **Optimize Host independently.** Profile small-cell latency vs bandwidth on
   larger fields. Check vectorization reports, cache traffic, temporary reuse,
   OpenMP scheduling and NUMA placement. Benchmark single-thread and a stated,
   well-bound threaded serial-rank case; use one thread per rank for the MPI
   regression matrix. Do not compare only against a deliberately weak CPU run.
6. **Optimize Device independently.** Start from
   [`gpu_step_benchmark.cxx`](../benchmarks/gpu_step_benchmark.cxx). Instrument
   `fieldTransfers()` around the warmed loop, corroborate with a device profiler,
   and fence the measured execution space before and after timing. Inspect
   kernels launched per stage, redundant fences, occupancy, spills, memory traffic,
   FFT and transpose costs. Test fusing mask/multiplier/accumulation and compatible
   local laws separately. Reject a fusion that saves launches but increases
   end-to-end cost. Never use fast math, lower precision or larger `dt` to win.
7. **Hard residency gate:** zero full-field H2D/D2H and no new field or device
   workspace allocations in warmed, output-free, single-rank periodic steps.
   Measure bytes per rank for plans, selective slabs, history and peak restart.
   Report status reductions, distributed FFT staging, explicit I/O and SLOTH
   transfers separately. Trace upstream libraries as well as wrapper counters.
8. **Separate comparisons:** baseline vs candidate on Host, baseline vs candidate
   on Device, and candidate Host vs Device crossover. Apply the review triggers
   to each same-target comparison, never to an average that hides a regression.
   Extend the sweep through `128²–1024²`, then `64³/128³` subject to memory.
   Include small-cell and repeated-coupling cases. Report slower results too.
   A universal GPU speedup is not an acceptance criterion.

**Exit:** cost table and correctness evidence per promoted subset. Leave the old
path available if hard gates fail. No unconditional replacement of hand-tuned
models, no performance claim based on expression count alone.

### P12 — Optional SLOTH adoption, separate permission and review

**Needs:** P4R, P5, P10/P11 gates, real downstream baseline and explicit approval to edit
SLOTH. **Owner:** downstream integration agent. No SLOTH work is required to
ship the Alouette builder as an additive API.

1. In a separate SLOTH change, add an opt-in construction choice at
   `AlouetteSpectralEngine`'s model factory, **not** inside its step loop. Start
   with one constant-parameter AC or closed CH case with known energy and no
   auxiliary slabs. Preserve factory precedence; reject ambiguous combinations
   with `native_model_name`, plugin and JIT. Require capability detection for
   supported Alouette installations. The current adapter remains the default.
2. Translate an explicit whitelist of coefficient kinds and arities to descriptors
   in SLOTH. Preserve origin, scale, user order, boundary variable vs evolved
   variable, diagnostics flags and ownership. Build an explicit two-way permutation
   even when `sloth_model_` is null; today the native path can assume identity.
   Do not treat free energy density, its derivative and a pre-scaled rate as
   interchangeable. For arbitrary callbacks, variational gradients, split-state
   inputs, GP conversion or auxiliary spans, keep the old route or **refuse an
   explicit unsupported selection**. No automatic fallback after starting a step.
3. Run the same case through the old and new factories, with serial and distributed
   remapping, both schemes, trial rejection and continuation, optional energy,
   full fields, mass and macro observables. Then add a distinct supported driven
   CH case using a representable autonomous reaction, with §6 independent oracle.
   Keep the old rejection test. For a case with no energy, request energy-free
   diagnostics or reject the combination; never manufacture a finite energy.
4. Test the Host exchange first, then implement the explicitly staged outer
   exchange in §5.4 for an accelerator-enabled coupling build. Confirm an
   unchanged FE trial loop, all per-step slab accesses, cache invalidation,
   resident rollback and transfer budgets. Compare full trial costs at multiple
   microstep counts. Without a compatible downstream GPU stack, record this
   separate integration gate as blocked; do not rename a Host run as Device.
5. Only after parity add more mappings one at a time. If a SLOTH coefficient
   cannot be represented without linking MFEM into Alouette, stop. Propose a
   separately reviewed typed extension instead. Keep independent SLOTH ON,
   OFF, installed consumer and optional MGIS checks. Never push SLOTH changes.

**Exit:** users can opt in for a documented subset without changing their FE
loop, runtime ownership, mechanics or thermal cell calls. Removal of
`SlothSpectralModel` is **not** a success criterion.

## 8. Reproducible gates and build separation

These are **instructions for the implementing agents**, not commands reported
as run. Use fresh directories, record actual SHAs and installed paths, and inspect
`ctest -N` for each requested family. `--no-tests=error` catches an empty selection,
not a missing member of a larger regex. Discover conditional tests and record
skips. Do not mix the native and coupled Spack environments, even to run a test.

### A. Native Alouette, repository root

```bash
set -eo pipefail
b=build-equations
./configureAlouette.sh "$b"
source ./envAlouette.sh "$b"
export OMP_NUM_THREADS=1
cmake --build "$b" -j8
ctest --test-dir "$b" -N

# P0 and after any installed/runtime change; restrict each lane to relevant gates.
ctest --test-dir "$b" --no-tests=error --output-on-failure -j1 \
  -R '^(advance\.contract|coupling\.cell_api|t\.(communicator_isolation|coordinated_refusal)|wave2\.composed_model|solver\.workload_report)$'
ALOUETTE_MONOTONE_STRICT=1 ctest --test-dir "$b" --no-tests=error \
  --output-on-failure -R '^t\.monotone_schedule$'

# Once registered: select the packet's cases, then the whole family at integration.
ctest --test-dir "$b" --no-tests=error --output-on-failure -j1 -R '^eq\.'
```

Inspect the configured test names in [`tests/CMakeLists.txt`](../tests/CMakeLists.txt).
After adding build targets, reconfigure before building. Keep checks for
`wave0`–`wave5`, FFT/R2C, collective refusal, plugin and Python lifecycle,
workload, thermal/GP, identity, checkpoint and ABM as appropriate. For the
settled release candidate, one integration owner runs:

```bash
cmake --build "$b" --target run-ctest
./scripts/check_docs.sh
./scripts/check_codegen_baseline.sh
./scripts/check_fission_gas_baseline.sh
git diff --check
```

Use the project's two-phase test target, not a fully parallel MPI suite. Codegen
baselines require the pinned toolchain; exit 77 is a skip, not a pass. Never
update reference files automatically. Run optional FFTW and MGIS configurations
in separate builds when affected. The accelerator gate below is required for
spectral work. Default configuration remains FFTW-free; no FFTW
opt-in merely to get a downstream configure to succeed.

### B. Real SLOTH build, new shell, matching coupling environment

Use the **coupling** toolchain for both sides. The inspected historical caches
used GNU C++ and the `alouette-sloth` view (OpenMPI 5 family), not the standalone
Alouette view. Verify compiler, MPI launcher, MFEM, Kokkos, heFFTe and parallel
HDF5 resolution before any run. The native `configureAlouette.sh` activates the
repo view; do not use it to configure the coupled build by accident.

Example template for this checkout, with a working `spack` shell integration
and the matching dependencies installed. Adapt the view and Voro++ location
to the measured environment. Do **not** overwrite the user's existing installs.

```bash
set -eo pipefail
root=$PWD
sloth=$(cd ../SLOTH && pwd)
spack env activate alouette-sloth
view="${SPACK_ENV:?activate the coupling environment first}/.spack-env/view"
export PATH="$view/bin:$PATH" OMP_NUM_THREADS=1
export CMAKE_PREFIX_PATH="$view"
work=$(mktemp -d /tmp/opencode/alouette-equations.XXXXXX)
echo "evidence and builds: $work"
git rev-parse HEAD
git -C "$sloth" rev-parse HEAD
command -v cmake mpiexec mpicxx
mpiexec --version
common=(-DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++
        -DCMAKE_BUILD_TYPE=Release)
cmake -S "$root" -B "$work/a" "${common[@]}" \
  -DCMAKE_INSTALL_PREFIX="$work/prefix" -DCMAKE_INSTALL_LIBDIR=lib \
  -DALOUETTE_BUILD_PYTHON=OFF -DALOUETTE_WITH_GPU=OFF \
  -DALOUETTE_WITH_MGIS=OFF -DALOUETTE_ALLOW_FFTW=OFF
cmake --build "$work/a" -j8
cmake --install "$work/a"
pkg="$work/prefix/lib/cmake/Alouette"
test -f "$pkg/AlouetteConfig.cmake"

# After P0 adds this standalone test project (enable C and CXX for HDF5).
cmake -S "$root/tests/installed_consumer" -B "$work/client" \
  "${common[@]}" -DAlouette_DIR="$pkg"
cmake --build "$work/client" -j4
ctest --test-dir "$work/client" --no-tests=error --output-on-failure -j1

# Use VORO=... if the established coupling environment needs a separate prefix.
cmake -S "$sloth" -B "$work/s" "${common[@]}" -DMFEM_DIR="$view" \
  -DSLOTH_USE_ALOUETTE=ON -DAlouette_DIR="$pkg" -DSLOTH_USE_VORO=ON \
  -DCMAKE_INSTALL_PREFIX="$work/s-prefix"
cmake --build "$work/s" -j8
ctest --test-dir "$work/s" -N
ctest --test-dir "$work/s" --no-tests=error --output-on-failure -j1 \
  -R '^(Unit\.(FFT|ThermalRvePool|AnisotropicFourier|Coefficients)|FFT2D|FissionGas2Dtest2fft)'
# Only after 2D passes, include the full 3D family with its prerequisites.
ctest --test-dir "$work/s" --no-tests=error --output-on-failure -j1 \
  -R '^FissionGas3Dtest3fft'
```

* Confirm `Alouette_DIR`, target include and link lines point to **this**
  prefix. Inspect both CMake caches and linked libraries for mixed MPI/heFFTe
  resolution, including a stale `libfftw3`. Check the package mismatch refusal
  in an isolated negative configure when alternative stacks are available.
* Require the real `FFT2DSpectralAllenCahn`, `FFT2DSpectralCahnHilliard`,
  `FFT2DVariationalSpectralAC`, `FFT2DCoupledCHHeat`, `FFT2DThermalLaminate`,
  `FFT2DMechanicsInclusion`, `FFT2DMultiscaleThermalFE2` and corresponding
  `_np4` coverage in addition to runtime, transfer, local-law and review unit tests.
  Run whole study families, including clean/check/compare dependencies. If
  Voro++ is absent a reduced run is useful but the missing study is **not passed**.
* At P0, before promotion and after packaging edits, stage `cmake --install "$work/s"`
  to its isolated prefix and build a tiny external client with `find_package(Sloth)`
  against the staged Sloth **and** Alouette packages. Repeat a clean SLOTH build
  with `-DSLOTH_USE_ALOUETTE=OFF` and no Alouette prefix, and exercise available
  `^Unit\.(FFT|Anisotropic|Coefficients)` controls. Keep the OFF build independent.
* Optional MGIS gate: separate matched Host TFEL/MGIS build and install, set
  `-DSLOTH_ALOUETTE_BEHAVIOURS_DIR=<that-alouette-build>/behaviours`; verify
  `{Elasticity,J2}/src/libBehaviour.so` and `^Unit\.(FFTMgis|FFTReviewChecks)`.
  Do not point at the native build's binaries. Record unavailable lanes explicitly.
* An external checkout is a release/integration gate, **not** a required path
  in `alouette::core`, the package config or default native CTest. Make a developer
  script or optional CI job take paths as arguments. Run the installed-only
  fixture even on machines without SLOTH. Do not commit machine paths or logs
  containing private environment data.

### C. Required accelerator gate, separate GPU environment and build

Use the [GPU build notes](../AGENTS.md) and [M7 verification protocol](DESIGN_M7_GPU.md).
Check for an actual compatible accelerator, driver, GPU-enabled Kokkos and heFFTe,
MPI and compiler wrapper first. The default CPU Spack view is **not** this
environment. `spack-gpu.yaml` being present does not establish that it is installed.
The helper below assumes a checkout whose active view already resolves the GPU
stack. Otherwise prepare an isolated matching view first; do not repoint the
user's native environment. Never carry the SLOTH MPI environment into this shell.

```bash
set -eo pipefail
g=build-equations-gpu
./configureAlouette.sh "$g" --gpu
source ./envAlouette.sh "$g"
export OMP_NUM_THREADS=1
cmake --build "$g" -j8
ctest --test-dir "$g" -N
ctest --test-dir "$g" --no-tests=error --output-on-failure -j1 \
  -R '^gpu\.(runtime_smoke|host_default|fft_field_contract|step_assembly_2d|abm_2d|thermodynamics_2d)$'
# After adding the new tests, select this packet's 2D cases first.
ctest --test-dir "$g" --no-tests=error --output-on-failure -j1 \
  -R '^eq\.device_(2d|residency_2d|mpi_2d)_'
ctest --test-dir "$g" --no-tests=error --output-on-failure -j1 \
  -R '^(gpu\.(step_assembly_3d|abm_3d|thermodynamics_3d)|eq\.device_(3d|residency_3d|mpi_3d)_)'
cmake --build "$g" --target gpu_step_benchmark
"$g/benchmarks/gpu_step_benchmark"
```

Confirm the benchmark target/output location in the configured tree. The existing
benchmark is a reference, **not** evidence for the new path until extended or
paired with an assembled runner. Repeat the installed C++ client with a separate
GPU prefix and matching toolchain. Select `gpu.restart_transaction_*`,
`gpu.distributed_*`, `gpu.cli_io_*`, `gpu.python_cuda_binding*` and relevant
cell gates as features land. Verify hardware actually executed the selected
tests; `NO_GPU`, compile-only, disabled or skipped results do not close P10.
Record trace filenames and command lines alongside numerical evidence.

## 9. Agent handoff and review rules

### Ready-to-send assignment

```text
Implement P__ [substep __] and its mandatory P10/P11 slice only, per
docs/DESIGN_COMPOSABLE_EQUATIONS.md. First read AGENTS.md, the plan's §§1–6,
your packet, P10/P11 and the applicable §8 gates.
Baseline: <SHA>. Prerequisite evidence: <links>. Allowed write scope: <paths>.
Validation owner: <agent>. Integration owner for shared CMake/docs: <name>.
Recheck the symbols at HEAD. If assumptions conflict with code, report the exact
conflict and propose the smallest correction before changing a public contract.
Start with the discriminating test. Keep old callers working. Do not implement
later packets, edit SLOTH, change baselines, push, or claim unrun qualifications.
Return the §9 evidence record, including refusal/rollback results and gaps.
```

### Parallelism and ownership

* Keep P1–P4 ordered. A separate integration agent may prepare an external fixture
  against a frozen public prototype; it must not modify the stage implementation.
* After P5, independent boundary and frontend work can proceed against a
  frozen descriptor interface. P6/P7 extend the accepted vocabulary only after
  shared descriptor review. Keep only one writer at a time for the solver loop,
  resolver, serialization format, `tests/CMakeLists.txt` and shared example index.
  P10 and P11 changes to kernels must land sequentially, with new measurements.
* Each author runs focused checks. The integration owner inspects the final diff,
  reconfigures, verifies all promised tests were actually registered, runs the
  settled matrix once and reconciles failed or skipped gates before claiming scope.
* **Stop and request a design decision** if a packet needs an incompatible
  `Model`/plugin/registry change, a new runtime dependency for SLOTH, an
  unproven numerical split, a new history format without migration, or a relaxed
  scientific tolerance. Do not silently drop a term, stage on Host, substitute a
  backend, force a new default or rewrite an external consumer to mask a break.
* **Rollback:** revert the smallest opt-in route or leave a capability unexposed.
  Do not delete the baseline path, auto-convert checkpoints, or silently retry
  with legacy physics. Deprecation is a separate proposal after functional,
  performance, restart and downstream evidence and an explicit migration guide.

### Required completion record

```text
Packet / substep, owner, tested SHAs (including SLOTH where applicable):
Changed paths and public/API/schema effects:
Delivered behavior; deliberately unsupported behavior:
Independent oracle, negative control, tolerance and measured errors:
Exact configure/build/test commands, exit codes, log/report paths:
Grid, FFT kind/backend, ranks, threads, device, scheme and step count:
CPU-only / accelerator-build Host / Device results and missing hardware:
Same-target timing deltas, distributions, transfer and allocation traces:
Legacy versus candidate fields, balances, restart/retry and cost:
Installed prefix and actual downstream tests, skipped/blocked cases and reasons:
Remaining risks, rollback, next unblocked packet:
```

## 10. Executed outcome

Append reviewed evidence by packet and revision here or link to a maintained
result record. Distinguish an installed-client pass from a real SLOTH pass and
an additive capability from a default switch. Update the [user manual](USER_MANUAL.md),
[theory guide](THEORY_ALOUETTE.md), [implementation guide](IMPLEMENTATION.md)
and examples only for behavior that has actually landed.

### P0 — Boundary characterization and baseline (2026-12-26)

* **Packet / substep, owner, tested SHAs:** P0 (characterize boundary,
  installed legacy consumer, legacy `ComposedModel` CH + reaction behavior,
  Host baseline costs, and real SLOTH coupling baseline). Branch
  `feat/composable-equations`: design plan committed at `4a6c0a2`, repo Spack
  manifests switched to OpenMPI 5.0.10 at `5b8194a`; base Alouette `main`
  `bdbc1f8`; sibling SLOTH branch `fft` `623d78cb5eb5d9e4b99010f7e4ad646698270303`
  (unmodified). No production code edits.
* **Changed paths and public/API/schema effects:** test/doc only —
  `tests/CMakeLists.txt`, `tests/test_composed_legacy_characterization.cxx`,
  `tests/bench_p0_baseline.cxx`, `tests/installed_consumer/CMakeLists.txt`,
  `tests/installed_consumer/installed_legacy_test.cxx`, `spack.yaml`,
  `spack-fftw.yaml`, and this section. No public API, ABI, schema, or model
  behavior changed.
* **Toolchain and environment:** GCC 11.4.0, CMake 3.28.6, OpenMPI 5.0.10
  (`py-mpi4py` 4.1.2, `numpy` 2.5.4, `sympy` 1.14.0, Python 3.14.5), Kokkos
  4.7.04 (`+openmp ~cuda ~rocm ~sycl`), heFFTe 2.4.1 (`~fftw +avx +avx512`,
  stock backend), HDF5 1.14.6 (`+mpi ~cxx ~fortran`), PocketFFT direct host
  backend (`ALOUETTE_ALLOW_FFTW=OFF`). Profiler available: `/usr/bin/perf`
  (`ncu` and `nsys` absent). `readelf -d` on `alouette` confirms **0
  `libfftw3`** entries in both native and coupling builds. Native test
  inventory: 274 CTest entries (273 existing + `eq.legacy_characterization`).
  Initial OpenMPI 4.1.8 baseline checks were also run prior to the `5b8194a`
  environment switch (6/6 §8A passed, `bench_p0_baseline` passed, native
  installed consumer 2/2 passed).
* **Legacy `ComposedModel` characterization (`eq.legacy_characterization`, PASS 0.09 s):**
  * Uniform CH + constant `ReactionSourceTerm("c", "0.3")` (`16x16x1`, `M=0.6`,
    `kappa=0.15`, `W=1.0`, `dt=0.01`, `S=0`, `c=0.4`, R2C and C2C):
    `P(0,0)=0`, `P(1,0)=-0.6`, `n_c=-0.036`, observed legacy mean shift
    `1.443e-15` (vs desired open-CH `0.003`).
  * Nonuniform mode `(2,3)` (`32x24x1`, `Lx=2*pi`, `Ly=4*pi`, `q=6.25`,
    `m=0.4`, `A=0.05`, `r=0.3 - 0.2*c`, R2C and C2C): with `W=0`,
    `m_obs=0.400000` (vs desired `0.402200`), `A_obs=0.048664151` matches
    single-multiplier formula `(1 - h*M*q*beta)/(1 + h*M*kappa*q^2)` (vs
    desired open-CH `0.048205283`, `delta_A=+4.588679e-04`); with `W=1`,
    `m_obs=0.400000` (`mean_err_vs_desired=-2.200000e-03`, `A_obs=0.049602642`).
  * Refusals: `GrandPotentialTerm` + `CahnHilliardTerm` on `c` and two
    `CahnHilliardTerm`s with `M=0.5` vs `M=0.8` both throw
    `std::invalid_argument` containing `"conflicting nonlinearSymbol"`.
    `AllenCahnTerm` on conserved field `u` throws `"must be non-conserved"`.
  * Device refusal on CPU-only build: both `ComposedModel` and `spinodal_ch`
    throw `std::invalid_argument`:
    `"StabilizedSemiImplicit: CUDA requires ALOUETTE_WITH_GPU=ON"`.
* **Native §8A focused gates (OpenMPI 5.0.10, `OMP_NUM_THREADS=1`, PASS 7/7 in 3.54 s):**
  `solver.workload_report` (0.33 s), `advance.contract` (0.09 s),
  `coupling.cell_api` (0.11 s), `t.communicator_isolation` (2.58 s),
  `t.coordinated_refusal` (0.24 s), `wave2.composed_model` (0.09 s),
  `eq.legacy_characterization` (0.09 s).
* **`t.monotone_schedule` finding (no pins changed):**
  * Non-strict: **PASS** (0.55 s); all `dF_advance_00..19 <= 0`,
    `total_drop_nonpositive=-3.1748338104`, second full pass byte-identical.
  * `ALOUETTE_MONOTONE_STRICT=1`: **MISMATCH** against historical FFTW
    MONO-1 FNV hashes under the default FFTW-free PocketFFT + stock heFFTe
    stack (`ic_fnv1a`: `0x3d81f6d7d83b7500` vs `0xde6827f8c9cb2e93`;
    `archive_fnv1a`: `0x705d89333f073553` vs `0x4170ce4ef95557a7`).
* **P11 Host-only baseline (`bench_p0_baseline`, OpenMPI 5.0.10, 5 trials, `OMP_NUM_THREADS=1`, `h2d=0 d2h=0`):**

| Case | Grid | FFT | `ctor` (ms) | `first` (ms) | `step_med [min,max]` (ms) | `diag_med` (ms) | `xforms/step` | `bytes` |
|---|---|---|---:|---:|---|---:|---:|---:|
| `spinodal_ch` | `64x64x1` | r2c | 0.563 | 0.432 | 0.2740 [0.2737, 0.2746] | 0.1840 | 4 | 333824 |
| `spinodal_ch` | `64x64x1` | c2c | 0.611 | 0.449 | 0.3849 [0.3846, 0.3954] | 0.2312 | 4 | 524288 |
| `spinodal_ch` | `512x512x1` | r2c | 27.087 | 35.608 | 35.7200 [35.1679, 36.4638] | 17.4850 | 4 | 21020672 |
| `spinodal_ch` | `512x512x1` | c2c | 42.659 | 59.995 | 56.9139 [56.7583, 58.5209] | 24.9234 | 4 | 33554432 |
| `spinodal_ch` | `64x64x64` | r2c | 16.205 | 26.021 | 24.5879 [24.2327, 24.9008] | 13.3076 | 4 | 21364736 |
| `ThermalPhaseField` | `64x64x1` | r2c | 0.536 | 0.864 | 0.7586 [0.7582, 0.7614] | 0.1012 | 16 | 862208 |
| `ThermalPhaseField` | `512x512x1` | r2c | 42.918 | 111.859 | 110.7130 [109.6852, 113.5960] | 9.2562 | 16 | 54607872 |

  Paired alternating `thermal_64x64` r2c (`ThermalPhaseField` vs legacy
  `ComposedModel`): `ref_med=0.7628 ms [0.7619, 0.7634]`,
  `composed_med=0.7635 ms [0.7631, 0.7754]`, ratio `1.001`,
  `max_diff=1.110e-15`, both `16` transforms/step and `862208` bytes.
* **Standalone installed consumer (`tests/installed_consumer/`, zero source-tree includes):**
  * Native OpenMPI 5.0.10 staged prefix: `eq.installed_legacy` (np=1, 0.09 s) and
    `eq.installed_legacy_mpi` (np=2, 0.23 s) **PASS 2/2**
    (`direct_fft=POCKETFFT, periodic_fft=heffte-stock`).
  * Coupling `alouette-sloth` OpenMPI 5.0.10 staged prefix:
    `eq.installed_legacy` (np=1, 0.10 s) and `eq.installed_legacy_mpi` (np=2,
    0.24 s) **PASS 2/2**.
* **Real SLOTH §8B baseline (`alouette-sloth`, MFEM 4.10.0, OpenMPI 5.0.10, Voro++ 0.4.6, `SLOTH_USE_ALOUETTE=ON`, 360 tests configured):**
  * `FFT2D*` (18/18, 13.33 s*proc), `FissionGas2Dtest2fft*` (9/9, incl. `_np4`
    and `_mpi_compare`), `Unit.{Coefficients,CoefficientsDebugDevice,FFTTransfer,FFTLocalLaw,FFTRuntime,ThermalRvePool,FFTReviewChecks,AnisotropicFourier}`
    (15/15, 3.86 s), `FissionGas3Dtest3fft*` (9/9, incl. `_np4` and
    `_mpi_compare`, 4.38 s): **51/51 PASS**.
  * Notable Host timing: `FFT2DSpectralCahnHilliard` 0.27 s (np=1), 0.28 s (np=4).
  * Staged install external client (`find_package(Alouette)` +
    `find_package(Sloth)`, linking `Sloth::Sloth`, `#include "Sloth/sloth.hpp"`):
    **PASS**.
  * Independent `SLOTH_USE_ALOUETTE=OFF` build (`Unit.{Coefficients,CoefficientsDebugDevice,FFTTransfer,FFTLocalLaw,AnisotropicFourier}`):
    **9/9 PASS** (2.26 s).
* **Blocked / deferred lanes:**
  * **Accelerator-build Host and real Device (P10):** **BLOCKED** on this host —
    `lspci` lists an NVIDIA TU117GL (T400 4GB), but `/dev/nvidia*`,
    `nvidia-smi`, `/usr/local/cuda*`, and Spack `kokkos+cuda`/`heffte+cuda`
    installs are all absent (`spack-gpu.yaml` is not installed). No GPU runtime
    test is claimed.
  * **Optional MGIS and FFTW lanes:** not run in P0 (default FFTW-free CPU
    stack only).
  * **Packaging note:** `readelf -d` on the installed coupling `alouette`
    binary shows `RUNPATH` contains OpenMPI 5.0.10 libdir but not heFFTe's
    libdir; consumer tests pass inside the Spack view where `libheffte.so.2`
    is on the loader path.
* **Next unblocked packet:** P1 (equation value types, resolver, canonical
  definition, and bounded trivially copyable kernel descriptors).

### P1 — Equation values, resolver, canonical identity, and POD packs (2026-12-26)

* **Packet / substep, owner, base SHA:** P1 (value descriptors, resolver,
  `equation_system_v1` canonical definition, collective agreement, bounded
  trivially-copyable kernel POD packs, and portable Kokkos reaction launcher).
  Built on `feat/composable-equations` at `be36c40` (OpenMPI 5.0.10, GCC 11.4.0,
  FFTW-free PocketFFT + stock heFFTe 2.4.1 AVX-512).
* **Changed paths and public/API/schema effects:** additive only —
  `include/alouette/equations/{Equation,EquationSystem}.h` (pure C++20, zero
  Kokkos/heFFTe/MPI/JSON includes), `src/equations/{KernelDescriptors.h,EquationSystem.cxx}`,
  `src/CMakeLists.txt`, `tests/test_equation_resolution.cxx`, `tests/CMakeLists.txt`,
  `tests/installed_consumer/{CMakeLists.txt,installed_p1_headers_test.cxx}`.
  Zero edits to `src/time/`, `src/models/`, `src/physics/`, `tools/`,
  `free_energies/`, `cmake/`, or SLOTH.
* **Delivered behavior; deliberately unsupported:** `ScalarRef`, `Contribution`
  (`selfDiffusion`, `reaction`, unary `-`, `withOrigin`), `Equation`,
  `EquationSystem`, immutable `ResolvedSystem`, `resolve()`,
  `verifyCollectiveAgreement()`, `ExecutionCapabilityReport`, and bounded
  POD packs (`kMaxEquationFields=16`, `kMaxEquationExprVars=16`,
  `kMaxEquationReactionsPerTarget=16`). Canonical layout orders `Nonconserved`
  before `Conserved`; balance defaults to `Auto` (`Driven` with reaction,
  else `Closed`) and explicit `Closed` refuses reactions. No spectral assembly,
  recipes, fourth-order/flux/derived descriptors, or solver integration yet
  (deferred to P2–P4/P6).
* **Verification (all PASS):**
  * CTest (`OMP_NUM_THREADS=1`): `models.physics_identity` (0.11 s),
    `wave2.composed_model` (0.10 s), `eq.legacy_characterization` (0.09 s),
    `eq.resolve` (0.10 s), `eq.resolve_mpi` (np=2, 0.25 s; identical coordinated
    refusal on both ranks when rank 1 changes parameter `D`:
    `alouette-physics-v1:fnv1a64:32a340cf097e7458`).
  * Codegen baselines: `check_codegen_baseline.sh` PASS (16 declarations),
    `check_fission_gas_baseline.sh` PASS.
  * Standalone installed consumer: `eq.installed_legacy` (0.09 s),
    `eq.installed_legacy_mpi` (0.25 s), `eq.installed_p1_headers` (0.01 s,
    includes only `Equation.h` + `EquationSystem.h`, no MPI/Runtime init) —
    **3/3 PASS**.
  * P11 construction cost (`eq.resolve`, 200 reps): median `54.27 us`
    (`min=53.29 us`, `max=75.33 us`).
  * P10 portability/capacity: `static_assert(std::is_trivially_copyable_v<...>)`
    holds for all 7 POD structs; capacity refusals verified at 17 fields,
    17 vars, and 17 reactions; `evalReactionGroup(Host)` matches analytic sum
    to `<= 1e-15`; `evalReactionGroup(Device)` throws on CPU-only build.
    Device hardware execution remains **BLOCKED** (same host gap as P0).
* **Next unblocked packet:** P2 (spectral assembly adapter, `heat` and
  `reactionDiffusion` recipes, direct Host/Device SSI setup, no-energy refusal,
  and two-field coupled-mode oracle).

### P2 — Spectral assembly, heat/reaction-diffusion recipes, and rank agreement (2026-12-26)

* **Packet / substep, owner, base SHA:** P2 (public `heat` /
  `reactionDiffusion` recipes, `SpectralModel` / `assembleSpectral`, single-source
  Host/Device Kokkos kernels, pre-plan collective rank agreement, early no-energy
  refusal). Built on `feat/composable-equations` at `eb7bf3d` (OpenMPI 5.0.10,
  GCC 11.4.0, FFTW-free PocketFFT + stock heFFTe 2.4.1 AVX-512).
* **Changed paths and public/API/schema effects:** additive public headers
  `include/alouette/equations/Recipes.h`,
  `include/alouette/assembly/SpectralAssembly.h`; private
  `src/assembly/{SpectralDeviceHooks.h,SpectralAssembly.cxx}`; minimal hooks
  in `src/time/DeviceStep.h` (`has_energy{true}`) and
  `src/time/StabilizedSemiImplicit.cxx`; `src/CMakeLists.txt`; tests
  `tests/test_spectral_heat.cxx`, `tests/test_equation_collective.cxx`,
  `tests/CMakeLists.txt`,
  `tests/installed_consumer/{CMakeLists.txt,installed_p2_heat_test.cxx}`. Zero
  edits to `include/alouette/models/Model.h`,
  `include/alouette/time/StabilizedSemiImplicit.h`, `tools/`, `free_energies/`,
  `cmake/`, or SLOTH.
* **Delivered behavior; deliberately unsupported:** `heat()`,
  `reactionDiffusion()`, `SpectralModel`, `assembleSpectral()`, separate
  layout vs `conservesMass()` (true only for evolved `BalanceClass::Closed`),
  no-energy refusal before scratch allocation/FFTs/MPI, pre-plan rank agreement
  over `(Nx, Ny, Nz, FftKind, ExecutionKind, Lx, Ly, Lz, dt)` and canonical
  `physicsDefinition()`, Device hook discovery before legacy fallback.
  Multi-group density multipliers, fourth-order biharmonic terms, and bulk
  energy laws remain deferred to P3–P4.
* **Verification (all PASS):**
  * CTest (`OMP_NUM_THREADS=1`): `eq.heat_mode` (1.25 s; 32x24x1 mode `(2,3)`
    R2C/C2C, split two-half-diffusions, 3-step closed heat, no-energy zero
    scratch refusal, 1D line, odd 25x19x1, 3D 16x12x8 z-variation, frozen input
    drive, 2-field simultaneous matrix oracle in both registration orders, zero
    H2D/D2H and constant storage bytes), `eq.collective` (np=2, 0.24 s; 2D/3D
    distributed mode, coupled+frozen, pre-plan refusals on `D`/`dt`/`FftKind`
    mismatches, disjoint `MPI_COMM_SELF` isolation), plus regressions
    `models.physics_identity`, `solver.workload_report`, `advance.contract`,
    `t.communicator_isolation`, `t.coordinated_refusal`, `wave2.composed_model`,
    `eq.legacy_characterization`, `eq.resolve`, `eq.resolve_mpi` (11/11).
  * Standalone installed consumer: `eq.installed_legacy` (0.10 s),
    `eq.installed_legacy_mpi` (0.25 s), `eq.installed_p1_headers` (0.01 s),
    `eq.installed_p2_heat` (np=1, `max_err=1.221e-15`, 0.09 s),
    `eq.installed_p2_heat_mpi` (np=2, `max_err=1.221e-15`, 0.23 s) — **5/5 PASS**.
  * P11 Host timings (`OMP_NUM_THREADS=1`, `h2d=0 d2h=0`):
    * Assembled `heat` 64x64 r2c: `ctor=0.153 ms`, `first=0.201 ms`,
      `step_med=0.1829 ms [0.1825, 0.1832]`, `xforms/step=4`, `bytes=333824`.
    * Assembled `heat` 512x512 r2c: `ctor=23.645 ms`, `first=28.187 ms`,
      `step_med=26.9293 ms [26.7847, 27.2448]`, `xforms/step=4`, `bytes=21020672`.
    * Legacy `bench_p0_baseline` unchanged (`xforms/step`, `bytes`, `h2d=0`,
      `d2h=0`; `spinodal_ch` 64x64 r2c `0.2749 ms`, 512x512 r2c `35.4520 ms`;
      `ThermalPhaseField` 64x64 r2c `0.7548 ms`, 512x512 r2c `110.2742 ms`).
  * P10 Device hardware execution remains **BLOCKED** on this host (CPU-only
    refusal verified).
* **Next unblocked packet:** P3 (multi-group density multipliers, scaled
  Laplacian-of-local-law and biharmonic descriptors, SSI/ABM stage accounting
  and workload report, and direct checkpoint restart identity).

### P3 — Multiple density multipliers, biharmonic/scaled-Laplacian, and stage accounting (2026-12-26)

* **Packet / substep, owner, base SHA:** P3 (dissipative biharmonic and scaled
  Laplacian-of-local-law descriptors, deterministic exact-key density grouping,
  fused `accumulateFilteredScaled` kernel, grouped SSI/ABM stage path,
  instrumented FFT counts, additive workload accounting, and direct checkpoint
  restart identity). Built on `feat/composable-equations` at `4dfb1d5` (OpenMPI
  5.0.10, GCC 11.4.0, FFTW-free PocketFFT + stock heFFTe 2.4.1 AVX-512).
* **Changed paths and public/API/schema effects:** additive edits to
  `include/alouette/equations/{Equation,EquationSystem}.h`,
  `include/alouette/assembly/SpectralAssembly.h`,
  `include/alouette/time/WorkloadReport.h`; private
  `src/equations/{KernelDescriptors.h,EquationSystem.cxx}`,
  `src/assembly/{SpectralDeviceHooks.h,SpectralAssembly.cxx}`,
  `src/time/{DeviceStep.h,DeviceStep.cxx,StabilizedSemiImplicit.cxx,WorkloadReport.cxx}`;
  tests `tests/{test_equation_groups.cxx,test_equation_stage_history.cxx,test_equation_restart.cxx,CMakeLists.txt}`.
  Zero edits to `include/alouette/models/Model.h`,
  `include/alouette/time/StabilizedSemiImplicit.h`, `tools/`, `free_energies/`,
  `cmake/`, or SLOTH.
* **Delivered behavior; deliberately unsupported:** `biharmonic()`,
  `scaledLaplacian()`, exact-key `DensityGroupInfo` grouping (`1, -0.6q, 1` ->
  2 groups), `SpectralModel` multi-group guards on legacy `nonlinearSymbol` /
  `explicitRhs`, fused `StepOps::accumulateFilteredScaled`, `executedTransformCounts`
  (via private mutex-guarded registry), `SolverWorkload::exactTransformsPerStep()`
  (accounting for R2C substep hoisting, repeated ABM correctors, and source
  caching). Thermodynamic bulk laws and AC/CH recipes remain deferred to P4.
* **Verification (all PASS):**
  * Native CTest (`OMP_NUM_THREADS=1`): **22/22 PASS** (6.86 s) —
    `eq.group_modes` (0.09 s), `eq.group_modes_mpi` (np=2, 0.25 s),
    `eq.stage_history` (0.10 s; nonlinear AB3/AM3 scalar oracle with dt-change
    reset, 2D R2C/C2C split/resume, exact FFT counts), `eq.restart_identity`
    (0.08 s), `eq.restart_identity_mpi` (np=2, 0.25 s; transactional refusals on
    biharmonic, reaction, role, `C`, `dt`, `substeps`, scheme, ABM order),
    `eq.heat_mode`, `eq.collective`, `eq.resolve*`, `eq.legacy_characterization`,
    `solver.workload_report`, `advance.contract`, `coupling.cell_api`,
    `t.communicator_isolation`, `t.coordinated_refusal`, `wave2.composed_model`,
    `models.physics_identity*`, `checkpoint.integration*`,
    `phase3.abm_checkpoint*`.
  * Legacy `bench_p0_baseline`: unchanged (`xforms/step`, `bytes`, `h2d=0`,
    `d2h=0`; `spinodal_ch` 64x64 r2c `0.2730 ms`, 512x512 r2c `35.0868 ms`;
    `ThermalPhaseField` 64x64 r2c `0.7510 ms`, 512x512 r2c `112.0538 ms`).
  * Standalone installed consumer: **5/5 PASS** (0.66 s).
  * Incremental real SLOTH check (`alouette-sloth`, OpenMPI 5.0.10): **10/10 PASS**
    (2.99 s — `Unit.FFTRuntime`, `Unit.FFTReviewChecks`,
    `FFT2DSpectralAllenCahn`, `FFT2DSpectralCahnHilliard`, `FFT2DCoupledCHHeat`,
    incl. `_np4`).
  * P10 Device hardware execution remains **BLOCKED** on this host.
* **Next unblocked packet:** P4 (thermodynamic bulk-energy laws, AC and CH
  recipes, driven CH `eq.ch_production`, installed `eq.installed_system`,
  paired C++ example, and first release-candidate evidence).

### P4 — Bulk-energy laws, AC/CH recipes and driven CH: Host baseline (2026-12-26)

* **Packet / substep, owner, tested SHAs:** P4 (verified thermodynamic bulk
  energy laws, `allenCahn` / `cahnHilliard` recipes, driven Cahn–Hilliard
  `eq.ch_production`, installed `eq.installed_system`, paired C++ Example 17,
  theory note, and full §8A + §8B release-candidate verification). Built on
  `feat/composable-equations` at `0442659`; unmodified sibling `../SLOTH` at
  `623d78cb5eb5d9e4b99010f7e4ad646698270303`.
* **Changed paths and public/API/schema effects:** additive edits to
  `include/alouette/equations/{Equation,EquationSystem,Recipes}.h` (pure C++20,
  zero Kokkos/heFFTe/MPI/JSON includes),
  `include/alouette/assembly/SpectralAssembly.h` (doc update),
  `src/equations/{KernelDescriptors.h,EquationSystem.cxx}`,
  `src/assembly/{SpectralDeviceHooks.h,SpectralAssembly.cxx}`, minimal private
  hooks in `src/time/{DeviceStep.h,StabilizedSemiImplicit.cxx}`,
  `tests/{test_equation_phase_field.cxx,bench_p4_phase_field.cxx,CMakeLists.txt}`,
  `tests/installed_consumer/{installed_p4_system_test.cxx,CMakeLists.txt}`,
  `examples/17_composable_equations/{composable_equations.cxx,README.md}`,
  `examples/{CMakeLists.txt,README.md}`, `docs/THEORY_ALOUETTE.md`, and this
  section. Zero edits to `include/alouette/models/Model.h`,
  `include/alouette/time/StabilizedSemiImplicit.h`, `tools/`, `free_energies/`,
  `cmake/`, or `../SLOTH`.
* **Delivered behavior (supported subset):**
  * `BulkEnergyKind` (`DoubleWellZeroOne`, `DoubleWellSymmetric`,
    `MultiPhaseBarrier`) and `BulkEnergyLaw` (`doubleWellZeroOne`,
    `doubleWellSymmetric`, `multiPhaseBarrier`), declared once per system and
    backed by `MaterialLaw.h`'s `DoubleWell` and `MultiPhaseBarrier`
    (`MultiPhaseBarrier(scale, 1, 0.0)` for the `spinodal_ch` symmetric well;
    zero hand-coded free-energy derivatives).
  * `BulkDerivative` / `ScaledLaplacianBulkDerivative`, factored
    `selfDiffusion(mobility, kappa)` and `biharmonic(mobility, kappa)`,
    `EquationSystem::addBulkEnergy` / `setGradientEnergy`.
  * Editable recipes `allenCahn(...)` and `cahnHilliard(...)` — appending
    `.add(reaction("rate * (T - c)"))` creates a driven CH system in its own
    identity multiplier group without editing the recipe.
  * Automatic `EnergyPolicy` defaults (`Dissipation` for closed bulk-law
    systems, `Diagnostic` when any local reaction/source is present, `None` when
    no bulk law is declared).
* **Denied / deliberately unsupported cases (verified):**
  * Conflicting `setGradientEnergy` vs `addField(..., kappa)`.
  * Field-dependent / variable mobility passed to constant-`M` CH recipe.
  * Negative mobility / diffusivity / kappa / scale.
  * Explicit `EnergyPolicy::Dissipation` on driven systems.
  * Explicit `BalanceClass::Closed` on AC (`BulkDerivative`).
  * Explicit `EnergyPolicy::None` on `solver.lyapunov()` (throws
    `std::logic_error` before scratch allocation or FFTs).
  * SLOTH itself does **not** yet accept driven CH (only Alouette's new C++
    equation API does; P12 pilot remains unstarted).
* **Conservation, energy, and oracle evidence (`eq.ch_production`, `eq.ch_production_mpi`):**
  * Kernel bulk energies and derivatives verified on 256 nonuniform samples vs
    `DoubleWell`, `MultiPhaseBarrier`, generated `spinodal_ch`, and central
    finite differences (`eps = 1e-6`).
  * Recipe vs hand-assembled CH share byte-identical `equation_system_v1`
    canonical physics definitions; `kappa`, `-M*kappa`, and `S` remain separate.
  * Closed CH 10-step parity vs generated `spinodal_ch` (`kappa=0.125, M=1.0,
    S=2.0, dt=0.05`) in 2D R2C/C2C (`16x12x1`) and 3D R2C (`12x12x8`), serial
    and `np=2`: fields and `lyapunov()` agree within `<= 1e-12`, `dF <= 0`,
    mass conserved within `<= 1e-14`, `4` exact FFTs/step matching
    `executedTransformCounts`.
  * Driven CH (`rate * (T - c)` with frozen `T`, `16x12x1`, R2C/C2C, serial &
    `np=2`): 1-step full-field match vs independent 2D discrete Fourier sum
    reference with identical 2/3 cutoff (`<= 1e-12`), zero-production control
    conserves mean (`<= 1e-14`), driven `conservesMass == false` while layout
    `nConserved() == 1`, mean shift matches `h * mean_filtered_r / (1 + h*S)`
    (`<= 1e-13`), frozen `T` never overwritten and updating `T` between steps
    shifts production, 1 reaction and 10 compatible reactions both execute `7`
    FFTs/step (matching `workloadReport().exactTransformsPerStep() == 7`).
  * Shared 2-field `MultiPhaseBarrier` AC verifies single energy evaluation (no
    double-counting, `<= 1e-13`) and Lyapunov dissipation; diffuse-interface
    energy matches `2 * sigma * Ly` (`sigma = sqrt(2*kappa*W)/6`, `0.843274`);
    non-equilibrium AC relaxation strictly decreases energy; CH linear-mode
    dispersion matches analytic spinodal growth (`c0=0`) and binodal decay
    (`c0=1`) within `1e-7`; separate temporal (`rate > 0.85`) and spatial
    refinement pass.
* **Native verification (`build-equations`, OpenMPI 5.0.10, GCC 11.4.0, FFTW-free PocketFFT + stock heFFTe 2.4.1 AVX-512):**
  * `ctest -R "eq\."`: **12/12 PASS** (`2.87 s`, incl. `eq.ch_production`,
    `eq.ch_production_mpi`).
  * Example 17 (`composable_equations`): PASS (`closed_mean=+0.050000`,
    `F: 62.473748 -> 62.122072`, `driven_mean: +0.050000 -> +0.091656 -> +0.175432`).
  * `./scripts/check_docs.sh`: PASS (Doxygen 1.9.1 warning-clean).
  * `./scripts/check_codegen_baseline.sh`: PASS (16 declarations byte-identical).
  * `./scripts/check_fission_gas_baseline.sh`: PASS (byte-identical).
  * Full two-phase `run-ctest`: Phase 1 serial **176/176 PASS** (`115.05 s`);
    Phase 2 MPI **108/109 PASS** (`194.99 s`). The sole failure is pre-existing
    `fft.r2c_ceiling_2d_np40` (OpenMPI 5 PRRTE slot limit: 40 slots requested
    without `--oversubscribe` on this 24-core host; unrelated to P4, pins
    unchanged).
* **P10 status:** Single-source portable Kokkos kernels (`BulkLawPod` and
  `LocalReactionPod` trivially copyable, per-term captures `< 900 B` for GPU
  argument limits). **Device hardware execution remains BLOCKED** on this host
  (no `/dev/nvidia*`, `nvidia-smi`, CUDA toolkit, or installed `spack-gpu`
  environment). No GPU runtime test is claimed.
* **P11 Host-only benchmark (`OMP_NUM_THREADS=1`, 5 trials, `h2d=0 d2h=0`):**
  * Paired closed assembled CH vs generated `spinodal_ch`:

| Case | `gen_med` (ms) | `asm_med` (ms) | `ratio (asm/gen)` | `xforms/step` |
|---|---:|---:|---:|---:|
| `ch_64x64_r2c` | 0.2713 | 0.1965 | 0.724 | 4 |
| `ch_64x64_c2c` | 0.3855 | 0.3137 | 0.814 | 4 |
| `ch_512x512_r2c` | 35.0984 | 27.6441 | 0.788 | 4 |
| `ch_64x64x64_r2c` | 24.5708 | 18.9091 | 0.770 | 4 |

  * Assembled P4 standalone cases:
    * `driven_ch_1rx` (`64²`/`512²` r2c): `0.4269 ms` / `51.8418 ms` (`xforms=7`, `bytes=600064` / `37830656`).
    * `driven_ch_10rx` (`64²`/`512²` r2c): `1.1887 ms` / `94.2760 ms` (`xforms=7`, identical bytes; 10 sequential `ScalarExpr` passes on Host — fusion left as a future optimization).
    * `ac_dw_64` (`64²` r2c): `0.1884 ms` (`xforms=4`, `bytes=333824`).
    * `ac_barrier_2f_64` (`64²` r2c): `0.4002 ms` (`xforms=8`, `bytes=600064`).
  * Legacy `bench_p0_baseline`: unchanged transform counts, bytes, `h2d=0`,
    `d2h=0` (`spinodal_ch` `64²` r2c `0.2766 ms`, `512²` r2c `35.2199 ms`,
    `ThermalPhaseField` `64²` r2c `0.7624 ms`, `512²` r2c `111.8428 ms`).
* **Standalone installed consumer & full §8B real SLOTH release-candidate gate:**
  * Native prefix (`/tmp/alouette-p4-rc-prefix`): **7/7 PASS** (`1.00 s` —
    `eq.installed_legacy*`, `eq.installed_p1_headers`, `eq.installed_p2_heat*`,
    `eq.installed_system*`).
  * `alouette-sloth` prefix (`/tmp/alouette-p4-sloth/prefix`, OpenMPI 5.0.10,
    FFTW-free: `libfftw3 count: 0`): standalone installed consumer **7/7 PASS**
    (`0.98 s`).
  * Unmodified `../SLOTH` (`SLOTH_USE_ALOUETTE=ON`, `SLOTH_USE_VORO=ON`):
    `FFT2D*` (**18/18**), `FissionGas3Dtest3fft*` (**9/9**),
    `FissionGas2Dtest2fft*` (**9/9**), `Unit.*` (**15/15**) — **51/51 PASS**.
  * External `find_package(Alouette)` + `find_package(Sloth)` client
    (`Sloth::Sloth`, `#include "Sloth/sloth.hpp"`): **PASS**.
  * Independent `SLOTH_USE_ALOUETTE=OFF` control: **9/9 PASS** (`2.30 s`).
* **Review status:** P4 implementation recorded; release qualification is
  incomplete. The reported MPI failure, missing Device runs and unmeasured
  transfer claims remain open. **Next: P4R.1, not P5.** No P4R checks are
  recorded as executed here.

### GPU build unblocked & baseline GPU suite (2026-12-26)

* **Base revision:** `5c50725` + uncommitted working-tree fixes (and pre-existing
  uncommitted `envAlouette.sh` edits untouched).
* **Environment & hardware:** `alouette-gpu` Spack environment
  (`nvcc_wrapper`, CUDA Toolkit `12.9.86`, Kokkos 4 `OPENMP;CUDA` with
  `SKX;VOLTA70`, `heffte@2.4.1 ~fftw +cuda +avx +avx512`, `SHARED CUDA GPUAWARE`,
  SymPy `1.14.0`, OpenMPI `4.1.8`). Observed runtime notice: `sm_70` kernels
  running on a compute capability `7.5` device.
* **Fixes applied to unblock `build-gpu` and follow repo style:**
  * `src/core/Field.cxx`: replaced stale `impl_->cuda<T>()` with
    `impl_->deviceStorage<T>()` inside `Field<T>::releaseHostStaging()`.
  * `src/assembly/SpectralAssembly.cxx`: added explicit
    `AssembledDeviceParams(ResolvedSystem)` constructor and constructed it
    directly in `std::make_shared`.
  * `src/physics/ComposedModel.cxx`: replaced namespace-scope `kZero`/`kOne`
    arguments to `Kokkos::complex<double>(...)` inside `KOKKOS_LAMBDA` with
    literals `0.0`/`1.0`.
  * `src/fft/FieldFftHostPlan.{h,cxx}`, `src/fft/FieldFft.cxx`,
    `src/CMakeLists.txt`: isolated host heFFTe stock plan instantiation into a
    `<Kokkos_Core.hpp>`-free TU compiled with `--host-only` alongside
    `fft/HeffteBackend.cxx` under `nvcc_wrapper`; guarded `<heffte.h>` against
    `heffte_backend_stock.h` under `__NVCC__` in
    `include/alouette/fft/HeffteBackend.h`, `src/fft/PencilBoxes.h`, and
    `tests/test_gpu_fft_complex.cxx`. Expanded short `if`/destructor blocks in
    `FieldFft.cxx` and `FieldFftHostPlan.cxx` to match `.clang-format`.
  * `tools/codegen_free_energy.py`, `tools/codegen_registry.py`,
    `tests/reference/codegen_baseline.txt`: renamed generated device companion
    factories to `lowerCamelCase` (`device<Pascal>()`/`cuda<Pascal>()`,
    `tryDeviceThermodynamics()`) to match `tests/test_cuda_thermodynamics.cxx`
    (`cudaM7Unequal()`); re-recorded 32 baseline hashes.
  * `tests/test_track_a_regressions.cxx`: fixed `checkField` → `check_field`
    calls to match the local lambda definition.
  * `tests/CMakeLists.txt`: updated stale `snake_case` keys in
    `gpu_cli_fission_gas.json` (`barrier_coeff` → `barrierCoeff`,
    `atomic_volume` → `atomicVolume`, `initial_condition` → `initialCondition`).
* **Executed commands & results (with `alouette-gpu` view first on `PATH`):**
  * `cmake build-gpu` & `cmake --build build-gpu -j32`: **100% built, EXIT=0**
    (including `alouette_core`, `alouette`, `alouette_py`,
    `test_cuda_thermodynamics`, `bench_p4_phase_field`,
    `test_equation_phase_field`).
  * `ALOUETTE_PYTHON=<gpu-view>/bin/python3 ./scripts/check_codegen_baseline.sh`:
    **PASS** (16 declarations byte-identical, 32 hashes recorded).
  * `./scripts/check_docs.sh`: **PASS** (Doxygen `1.9.1` warning-clean).
  * Serial `OMP_NUM_THREADS=1 ctest --test-dir build-gpu -R "gpu|fft\.|composed|spectral|p4\.|track_a" -LE mpi -j8 --output-on-failure`:
    **57/58 PASS** on first run (sole failure `gpu.cli_fission_gas` due to the
    stale JSON keys above); after updating `tests/CMakeLists.txt` and
    reconfiguring `build-gpu`, `ctest -R '^gpu\.cli_fission_gas$'` **PASS**
    (`0.78 s`), so **58/58** serial tests passed.
  * MPI `OMP_NUM_THREADS=1 ctest --test-dir build-gpu -R "gpu|fft\.|composed|spectral|p4\.|track_a" -L mpi -j1 --output-on-failure`:
    **38/39 PASS** (`127.85 s`), including **34/34** `gpu`-labelled MPI tests
    (`gpu.homogenization_*_np2`, `gpu.distributed_*`, `gpu.thermal_distributed_*`,
    `gpu.python_cuda_*`, `gpu.bc_*`, `track_a.gpu_mpi_np2`,
    `track_b.gpu_mpi_np2`). Sole failure: pre-existing
    `fft.r2c_ceiling_2d_np40` (OpenMPI slot limit: 40 slots requested without
    `--oversubscribe` on this host).
* **Scope boundary:** `build-gpu` compilation and existing GPU/FFT regression
  tests are now green and Device hardware execution is no longer blocked on
  this host. **P4R.1–P4R.7 remain open** — in particular, the new
  `eq.device_*` test families, the four P4R.3 acceptance checks (multiplier
  contract, transactional restart, staging/accumulation, kernel input bounds),
  and P11 GPU benchmarks have not yet been executed.

### 2026-12-27 — P4R numerical matrix and instrumented P4 subset

Candidate `9d3fbbc` (includes `6d645d4`, `d667cc4`), Release, GNU 11.4,
Spack `alouette` and `alouette-gpu` views, PocketFFT/heFFTe stock on Host,
CUDA 12.9/cuFFT on **one NVIDIA T400 4 GB**. Kokkos warns about sm_70 code
on sm_75 hardware. Both MPI ranks used ordinal 0, staged transport. This is
not separate-device scaling. Logs and traces below are local to `/tmp/opencode/`.

**P4R.3:** The native Host, CUDA-build Host and Device used the same explicit
full-complex DFT oracle for heat, AC, closed and driven CH, R2C/C2C, SSI and
ABM(2,2) with two corrections. Six steps, restart after three, both directions
across execution spaces. Maximum absolute field errors including continuation
were 8.882e-15 native and 8.993e-15 CUDA build (limit 2e-11). Global means,
clock, history, energy or its refusal and closed energy decay passed. The
installed Device heat and CH tests gave 1.110e-15 and 3.886e-16 respectively.
The multiplier, staging, bounds and transactional restart regressions also ran.

Commands after rebuilding the selected targets (all final exits 0, no skips):

```sh
export OMP_NUM_THREADS=1 OMPI_MCA_rmaps_base_oversubscribe=1
# Native view only; oversubscription for correctness, not timing.
ctest --test-dir build-p4r-host -R '^(eq\.|fft.r2c_ceiling_2d_np40$|field.residency|runtime.host_default|t.communicator_isolation)' -V
# GPU view only
ctest --test-dir build-gpu -R '^(eq\.|field.residency|runtime.host_default|t.communicator_isolation|gpu\.(periodic_physics|restart_transaction|thermodynamics|step_assembly|abm_|fft_field_contract))' -V
ctest --test-dir build-gpu -R '^gpu.host_default$' --output-on-failure
# Freshly installed package clients (GPU client compiled with nvcc_wrapper).
ctest --test-dir /tmp/opencode/client-cpu -V
LD_LIBRARY_PATH=$(dirname $(readlink -f $(which nvcc)))/../lib64:$LD_LIBRARY_PATH ctest --test-dir /tmp/opencode/client-gpu -V
```

`native-settled.log`: 18/18 plus 7/7 installed; `gpu-settled.log`: 39/39
plus 11/11 installed; separate GPU Host-default test 1/1. The CUDA client
initially failed to locate libcudart without the above library path.
Compute Sanitizer initially reported OpenMPI CUDA pointer probes on Host
collectives (`p4-memcheck.log`, exit 9). With CUDA-aware MPI disabled,
`OMPI_MCA_opal_cuda_support=0 compute-sanitizer --tool $tool --error-exitcode 9 build-gpu/tests/test_equation_device_matrix 2d 1`
returned 0 for both `memcheck` and `racecheck`: zero errors/hazards
(`p4-staged-{memcheck,racecheck}.log`). No aware-transport claim.

**P4R.4–5:** `OMP_PLACES=cores OMP_PROC_BIND=close`, one rank, five
alternating trials, two warm-ups. `build-p4r-host/tests/bench_p4_phase_field --host`
with `OMP_NUM_THREADS=1` and `4` (`native-{1,4}.log`); GPU view with
`OMP_NUM_THREADS=1 OMPI_MCA_opal_cuda_support=0`, `build-gpu/tests/bench_p4_phase_field --both`
and `mpiexec -np 2 build-gpu/tests/bench_p4_phase_field --device`
(`p4-both.log`, `p4-mpi.log`), exits 0. Paired fields differed by at most
1.12e-15. Driven mean uses the SSI stabilization denominator. Executed FFTs
matched predictions, including 4 forward + 3 inverse per driven step.
The Device counter control measured one 2048-byte copy in each direction
and one D2D. Payload snapshots are not process peaks.

| Case | Native 1 / 4 threads, median ms | CUDA Host / Device, median ms | Device range ms | Device candidate / baseline median |
|---|---:|---:|---:|---:|
| Assembled vs generated CH 64² R2C | .217 / .195 | .198 / .250 | .248–.390 | 1.095 |
| CH 64² C2C | .376 / .297 | .308 / .274 | .273–.276 | 1.084 |
| CH 512² R2C | 27.27 / 24.03 | 24.76 / 5.98 | 5.96–6.05 | 1.016 |
| CH 64³ R2C | 18.69 / 15.95 | 17.64 / 9.61 | 9.56–9.96 | 1.023 |
| Ten vs one reaction 64² | .466 / .348 | .428 / .397 | .393–.537 | 1.002 |
| Ten vs one reaction 512² | 52.68 / 44.49 | 49.53 / 11.94 | 11.93–13.56 | .998 |

Retain one evaluation with ordered repeated additions only for identical
local expressions, bindings and signs. Mixed groups keep per-term kernels.
Before fusion, ten/one ratios were 2.954 and 1.860 native (binding unset),
1.868 and 2.479 Device (`native-bench.log`, `gpu-base.log`). After fusion
native single-thread ratios were 1.051 and 1.006. Compare within each run;
the runs are not a controlled absolute speedup measurement.

Separate profiler runs used `KOKKOS_TOOLS_LIBS=/tmp/opencode/p4trace.so`
(local Kokkos Tools push/pop to NVTX bridge `p4trace.cxx`, allocation and
parallel-for callbacks) with the same Device environment:

```sh
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-memory-usage=true -o /tmp/opencode/p4-settled build-gpu/tests/bench_p4_phase_field --device
nsys profile --trace=cuda,nvtx,mpi --mpi-impl=openmpi --sample=none --cpuctxsw=none -o /tmp/opencode/p4-staged-mpi mpiexec -np 2 build-gpu/tests/bench_p4_phase_field --device
```

Both exited 0. SQLite exports `settled.sqlite` and `staged-mpi.sqlite`:
70 single-rank `p4/warmed/` ranges, no CUDA allocation events or D2H,
H2D only 792/952/968-byte copies, no full slabs. CUDA tracked device
allocation high-water mark over the entire run was 110,071,296 bytes
(not total GPU usage). Both driven variants launched 31 CUDA kernels per step
including FFTs; seven Kokkos parallel-for calls, one repeated evaluation
for the ten-term case. `native-trace.log` likewise showed no warmed Kokkos
allocations. In contrast, the first two-rank 64² ten-term trial (20 steps)
copied 4,802,560 and 4,659,200 bytes per rank **each way** in transfers
≥16 KiB, with 5.49 and 34.31 ms summed MPI collective time. These backend
copies are not captured by Field counters.

**Decision:** P4R remains open. These are focused numerical and performance
results, not the full P11 size/coupling sweep, peak restart audit or §8
integration rerun. Real SLOTH ON/OFF and the final release review remain
outstanding; do not start P5 from this evidence alone.

### 2026-12-27 — P4R final qualification, P11 sweep, restart-memory audit and release decision

* **Candidate & downstream SHAs:** Alouette `feat/composable-equations` locked
  at `952366a3853a1a475cae084aa43f01f052007009` (library code unchanged from
  `9d3fbbc`; `952366a` extends only `tests/bench_p4_phase_field.cxx`). Sibling
  SLOTH branch `fft` unmodified at `623d78cb5eb5d9e4b99010f7e4ad646698270303`.
* **Changed paths (since `b480f74`):** `tests/bench_p4_phase_field.cxx`
  (`--sweep`, `--restart-audit`, `--all` modes) and this §10 record plus P4R
  status lines. Zero library, public API, ABI, schema, or SLOTH edits.
* **Hardware, toolchain & FFTW-free verification:** `pleiades1238`, 2× Intel
  Xeon Gold 6226R (32 physical cores / 64 threads), 251 GiB RAM, 1× NVIDIA
  T400 4 GB (`sm_75`, running Kokkos `sm_70` PTX). GCC 11.4.0, CMake 3.28.6,
  OpenMPI 4.1.8, Kokkos 4.7.04, `local.heffte@2.4.1 ~fftw +avx +avx512`,
  PocketFFT direct host backend, HDF5 1.14.6 (`+mpi`), SymPy 1.14.0, CUDA
  12.9.86 (`alouette-gpu`). Isolated `alouette-sloth` Spack env adds
  `mfem@4.9.0 +mpi +exceptions ~mumps ^hypre@3.1.0 +shared`, `catch2@3.8.0`,
  `voropp@0.4.6` (`voro++.hh`). `readelf -d` confirms **`0` `libfftw3`**
  entries in native, GPU, and §8B Alouette binaries. Profiler host limits:
  `RmProfilingAdminOnly: 1` (`ncu` returns `ERR_NVGPUCTRPERM`) and
  `perf_event_paranoid: 4` (`perf stat` blocked). Logs and traces reside in
  `/tmp/opencode/p4r-final/`.

#### P11 uncontended sweeps & Host/Device crossover (`952366a`, 5 alternating trials, 2 warm-ups)

Commands (run sequentially with zero background load, `OMP_PLACES=cores OMP_PROC_BIND=close`,
all exit 0):

```sh
OMP_NUM_THREADS=1 build-p4r-host/tests/bench_p4_phase_field --host --sweep
OMP_NUM_THREADS=4 build-p4r-host/tests/bench_p4_phase_field --host --sweep
OMP_NUM_THREADS=1 build-p4r-host/tests/bench_p0_baseline
OMP_NUM_THREADS=1 OMPI_MCA_opal_cuda_support=0 build-gpu/tests/bench_p4_phase_field --both --sweep
OMP_NUM_THREADS=1 OMPI_MCA_opal_cuda_support=0 build-gpu/benchmarks/gpu_step_benchmark
```

| Case (R2C unless noted) | Native 1t `asm` / `asm÷gen` | Native 4t `asm` / `asm÷gen` | CUDA Host 1t `asm` / `asm÷gen` | CUDA Device `base` / `cand` (`ms`) | Device `cand÷base` | Host 1t ÷ Device (`cand`) |
|---|---:|---:|---:|---:|---:|---:|
| CH `64²` R2C | `0.1742` / `0.679` | `0.1967` / `0.877` | `0.1859` / `0.728` | `0.4882` / `0.5178` | `1.061` | `0.34×` (Host faster) |
| CH `128²` R2C | `0.9910` / `0.795` | `1.0312` / `0.922` | `1.0271` / `0.790` | `0.7931` / `0.8321` | `1.049` | `1.19×` |
| CH `256²` R2C | `3.4016` / `0.755` | `3.3145` / `0.900` | `3.4969` / `0.744` | `1.3714` / `1.4292` | `1.042` | `2.38×` |
| CH `512²` R2C | `24.1532` / `0.793` | `23.6903` / `0.926` | `24.4249` / `0.808` | `5.8048` / `5.9772` | `1.030` | `4.04×` |
| CH `1024²` R2C | `100.1217` / `0.731` | `96.2266` / `0.835` | `101.3425` / `0.750` | `24.8695` / `25.4861` | `1.025` | `3.93×` |
| CH `64³` R2C | `16.4207` / `0.745` | `15.5331` / `0.930` | `16.7597` / `0.770` | `9.3957` / `9.5672` | `1.018` | `1.72×` |
| CH `128³` R2C | `239.7730` / `0.763` | `232.6102` / `0.876` | `241.1353` / `0.763` | `51.8158` / `53.0264` | `1.023` | `4.52×` |
| CH `64²` C2C | `0.2706` / `0.787` | `0.2915` / `0.941` | `0.2919` / `0.807` | `0.2093` / `0.2320` | **`1.108`** | `1.17×` |
| CH `256²` C2C | `7.3990` / `0.871` | `7.1615` / `0.952` | `7.3465` / `0.845` | `1.9716` / `2.0086` | `1.019` | `3.68×` |
| Driven CH `10` vs `1` `64²` | `0.3754` / `1.030` | `0.3456` / `1.012` | `0.4072` / `1.059` | `0.3914` / `0.3923` | `1.002` | `0.96×` (Host faster) |
| Driven CH `10` vs `1` `256²` | `6.9700` / `1.020` | `6.0735` / `0.993` | `7.4245` / `1.046` | `2.7711` / `2.7735` | `1.001` | `2.51×` |
| Driven CH `10` vs `1` `512²` | `47.0209` / `1.027` | `43.0556` / `1.006` | `48.7034` / `1.036` | `11.9281` / `11.9383` | `1.001` | `3.94×` |
| Driven CH `10` vs `1` `1024²` | `184.9132` / `1.013` | `177.6811` / `1.019` | `192.2829` / `1.026` | `50.5355` / `50.5060` | `0.999` | `3.66×` |
| Driven CH `10` vs `1` `64³` | `33.0846` / `1.032` | `29.3399` / `1.036` | `34.9467` / `1.052` | `18.2293` / `18.2185` | `0.999` | `1.82×` |
| `ThermalPhaseField` `64²` | `0.6630` (`1.025` vs Comp.) | `0.7406` (`1.031`) | `0.7523` (`1.071`) | `0.7777` | — | `0.85×` (Host faster) |
| `ThermalPhaseField` `512²` | `100.4757` (`1.017` vs Comp.) | `100.3270` (`1.023`) | `102.3308` (`1.050`) | `24.8260` | — | `4.05×` |

All paired checks passed (`max_field_error` `~2e-16` CH/driven, `<= 1e-12`
thermal; exact FFT counts `4` closed CH, `7` driven CH, `16` thermal; `0`
warmed single-rank H2D/D2H transfers; `128³` fit on 4 GB T400 without OOM).

* **P11.3 review note (`64²` C2C Device `1.108`):** exceeds the 10% assembled
  review trigger on this tiny launch-latency-bound grid (`0.2320` vs `0.2093 ms`,
  `+22.7 µs` absolute from the extra `zeroDensity` + `accumulateFilteredScaled`
  launches vs generated `spinodal_ch`'s single density kernel). Ratio drops to
  `1.019` at `256²` C2C and `1.018–1.049` on `128²–128³` R2C. Retained as a
  documented optimization candidate (fusing `zeroDensity` + single-law
  `bulkDerivative`), with legacy remaining default and library code unchanged.
* **Legacy `bench_p0_baseline` (quiet, 1t, `h2d=0 d2h=0`):** `spinodal_ch`
  `64²` r2c `0.2411 ms`, c2c `0.3398 ms`, `512²` r2c `30.4706 ms`, c2c
  `51.3484 ms`, `64³` r2c `21.4388 ms`; `ThermalPhaseField` `64²` r2c
  `0.6598 ms`, `512²` r2c `100.6410 ms`; paired `thermal_64x64` ratio `1.007`
  (`0.6635` vs `0.6679 ms`, `max_diff=1.110e-15`, `xforms=16`, `bytes=862208`).
* **Multi-cell (`2×` concurrent `64²` driven CH, independent `c0,T`):**
  Native 1t `0.3640` / `0.3676 ms`; Native 4t `0.3502` / `0.3507 ms`; CUDA Host
  `0.3850` / `0.3928 ms`; Device `0.3894` / `0.3882 ms` (`combined_payload_delta`
  `dev=1,335,296 B`, `solver_est_sum=1,339,520 B`, `7` xforms/cell, `0` warmed
  H2D/D2H, both means matched analytic recurrence `< 1e-10`).
* **Repeated coupling (`64²` driven CH, 10 outer iters, `T_k = 0.8 - 0.03 k`):**

| Microsteps `M` | Native 1t total (`stage`) ms | Native 4t total (`stage`) ms | Device microsteps / stage / total ms | Device H2D & D2H per trial |
|---:|---:|---:|---:|---:|
| `1` | `0.3763` (`0.0019`) | `0.3704` (`0.0020`) | `0.3906` / `0.0399` / `0.4459` | `10` / `327,680 B` each way |
| `5` | `1.8273` (`0.0020`) | `1.7553` (`0.0020`) | `1.9448` / `0.0402` / `1.9989` | `10` / `327,680 B` each way |
| `20` | `7.4038` (`0.0022`) | `6.9912` (`0.0021`) | `7.7762` / `0.0408` / `7.8313` | `10` / `327,680 B` each way |

  At `64²`, Host beats Device across `M ∈ {1, 5, 20}` (single-core PocketFFT +
  stock AVX-512 vs launch/staging overhead on T400).
* **Existing `gpu_step_benchmark` (§8C, `spinodal_ch`, `max_abs_error <= 1.72e-14`):**
  `256²` r2c `8.90×` (`11.89` vs `1.34 ms`), c2c `5.67×`; `1024²` r2c `10.71×`
  (`301.09` vs `28.12 ms`), c2c `9.47×`; `128³` r2c `10.84×` (`575.87` vs
  `53.14 ms`), c2c `8.41×` (note: ran alongside `alouette-sloth` build; see
  `gpu-step-benchmark.log`).

#### Restart-memory & plan/history audit (driven CH R2C, 2 fields `c, T`, `hist_len=3` for ABM)

| Target / scheme / grid | `WorkloadReport` `total` / `hist` / `payload` / `restart_cand` (B) | Measured Device `ctor` / `save` / `load_same` peak delta (B) | Continuation `max_err` (same / cross) |
|---|---|---|---:|
| Device SSI `64²` | `669,760` / `0` / `65,536` / `65,536` | `904,937` / `0` / `65,792` | `0.000e+00` / `1.443e-15` |
| Device ABM(2,2,2) `64²` | `1,007,680` / `337,920` / `65,536` / `65,536` | `1,112,640` / `32,896` / `269,360` | `5.551e-17` / `1.332e-15` |
| Device SSI `512²` | `42,172,928` / `0` / `4,194,304` / `4,194,304` | `48,484,096` / `0` / `4,194,560` | `0.000e+00` / `2.276e-15` |
| Device ABM(2,2,2) `512²` | `63,226,368` / `21,053,440` / `4,194,304` / `4,194,304` | `69,538,816` / `2,097,280` / **`16,827,440`** | `1.110e-16` / `2.220e-15` |
| Device SSI `64³` | `42,864,640` / `0` / `4,194,304` / `4,194,304` | `49,290,496` / `0` / `4,194,560` | `0.000e+00` / `1.721e-15` |
| Device ABM(2,2,2) `64³` | `64,491,520` / `21,626,880` / `4,194,304` / `4,194,304` | `70,918,656` / `2,097,280` / **`17,171,504`** | `1.110e-16` / `1.749e-15` |

* **Documented `WorkloadReport` gap (library unchanged per review decision):**
  `WorkloadReport::cuda_restart_candidate_bytes` and
  `cuda_restart_host_staging_bytes` accurately match SSI (`4,194,304 B`
  candidate vs `4,194,560 B` measured including `2×128 B` Kokkos metadata;
  `save` = `0 B`), but omit ABM's saved-history overlap: `saveCheckpoint`
  allocates one real Device field (`2,097,280 B` at `512²`/`64³`), and
  `loadCheckpoint` stages `hist_len × n_fields` spectral Device slots plus
  `dev_real` scratch alongside candidate fields (`16,827,440 B` at `512²` and
  `17,171,504 B` at `64³`, ~`4.0–4.1×` `state_payload_bytes`). `load_x_host`
  used `0 B` Device allocation for both SSI and ABM. Native Host `VmHWM`
  reached `204,940 KiB` during concurrent `64³` ABM `peer` restore
  (`native-restart-audit.log`).

#### Profiler evidence (`nsys`, `cuobjdump`, `-Xptxas=-v`, GCC vectorization)

* **`nsys` sweep (`sweep-gpu.sqlite`, `p4rtrace.so`):** across all **175**
  NVTX `p4/warmed/` ranges, non-coupling warmed ranges recorded **`allocs=0`**,
  **`d2h_events=0`**, and **`max_h2d_bytes=968 B`** (scalar/struct uploads only;
  no full-field slabs). Overall tracked CUDA peak: `583,813,369 B`.
* **Per-kernel GPU time breakdown (cuFFT vs Alouette):** CH `64²` r2c `88.9%`
  FFT / `11.1%` Alouette; `512²` r2c `88.8%` / `11.2%`; `1024²` r2c `89.8%` /
  `10.2%`; `64³` r2c `93.0%` / `7.0%`; `128³` r2c `90.2%` / `9.8%`; `64²` c2c
  `81.0%` / `19.0%`; `ThermalPhaseField 512²` r2c `86.1%` / `13.9%`; driven CH
  `64²` r2c both `1`-rx and `10`-rx launched exactly **`620` kernels / 20 steps
  = `31` kernels/step (`24` FFT + `7` Alouette)**, `82.4%` vs `82.2%` FFT time.
* **`cuobjdump --dump-resource-usage` + `-Xptxas=-v` (`sm_70`):** **`0` register
  spill lines** in `SpectralAssembly.cxx` and `DeviceStep.cxx`. `DeviceStep`
  kernels (`updateImpl` `36`, `abmCombineImpl` `42`, `accumulateFilteredScaledImpl`
  `28`, `copyFilteredImpl`/`multiplyImpl` `18`, `zeroSpectrumImpl` `12` regs)
  and `ThermalPhaseField` kernels (`18–40` regs) use **`0 B` stack**. Generated
  `spinodal_ch` bulk/density use `16` regs / `0 B` stack; assembled
  `evalDensityGroupPack` uses `40–46` regs / `64–432 B` cumulative static stack
  (`ScalarExpr` stack + `BulkLawPod` + math helpers) and `evalBulkEnergyPack`
  uses `32` regs / `64 B` stack.
* **Host GCC vectorization (`vec-report.txt`, `-fopt-info-vec-*`):**
  `KernelDescriptors.h:85` and `:108` inner loops vectorized with 16/32-byte
  vectors (exit 0); setup/control-flow loops missed as expected.
* **Blocked hardware counters:** `ncu` failed with `ERR_NVGPUCTRPERM`
  (`RmProfilingAdminOnly: 1`); `perf stat true` failed with
  `perf_event_paranoid setting is 4`.

#### §8A–C integration gates on locked candidate `952366a`

| Gate | Command / env | Result | Time / log |
|---|---|---|---|
| §8A Native Phase 1 serial | `OMP_NUM_THREADS=1 cmake --build build-p4r-host --target run-ctest` | **178/178 PASS** (0 skip) | `111.75 s` (`native-run-ctest.log`) |
| §8A Native Phase 2 MPI | Same `run-ctest` | **108/109 PASS** (sole: un-oversubscribed `np40`) | `238.80 s` (`native-run-ctest.log`) |
| §8A `fft.r2c_ceiling_2d_np40` | `OMPI_MCA_rmaps_base_oversubscribe=1 ctest -R '^fft\.r2c_ceiling_2d_np40$'` | **1/1 PASS** (correctness only) | `0.78 s` (`native-np40.log`) |
| §8A `t.monotone_schedule` | non-strict / `ALOUETTE_MONOTONE_STRICT=1` | **PASS** (byte-identical) / expected **FFTW-hash MISMATCH** (`0x705d89333f073553` vs `0x4170ce4ef95557a7`) | `0.87 s` / `0.94 s` (`native-monotone*.log`) |
| §8A Baselines & docs | `check_docs.sh`, `check_codegen_baseline.sh`, `check_fission_gas_baseline.sh`, `git diff --check` | **ALL PASS** (Doxygen 1.9.1 clean, 16 decls byte-identical) | exit 0 |
| §8A CPU installed consumer | staged `prefix-cpu` → `tests/installed_consumer` | **7/7 PASS** | `2.33 s` (`client-cpu-ctest.log`) |
| §8B Alouette + client (`alouette-sloth`) | clean build/install `sloth-gate/prefix` (`0 libfftw3`) → `installed_consumer` | **7/7 PASS** | `1.93 s` (`sloth-gate/client-ctest.log`) |
| §8B Real SLOTH ON 2D+Unit | unmodified `SLOTH` `623d78cb`, `SLOTH_USE_ALOUETTE=ON`, `SLOTH_USE_VORO=ON` | **42/42 PASS** (`18` `FFT2D*`, `9` `FissionGas2D*`, `15` `Unit.*`) | `13.81 s` (`sloth-gate/sloth-on-2d.log`) |
| §8B Real SLOTH ON 3D | `ctest -R '^FissionGas3Dtest3fft'` | **9/9 PASS** | `4.43 s` (`sloth-gate/sloth-on-3d.log`) |
| §8B External `find_package(Sloth)` client | `find_package(Alouette)` + `find_package(Sloth)` (`Sloth::Sloth`) | **PASS** | exit 0 (`sloth-gate/ext-client-b/ext_client`) |
| §8B Real SLOTH OFF Unit | `SLOTH_USE_ALOUETTE=OFF`, `Unit.(FFT\|Anisotropic\|Coefficients)` | **9/9 PASS** (built `Unit_*` targets after `/tmp` filled on full `sloth_tests` LTO link) | `2.95 s` (`sloth-gate/sloth-off-unit.log`) |
| §8C GPU CTest (initial) | `OMP_NUM_THREADS=1 OMPI_MCA_opal_cuda_support=0 OMPI_MCA_rmaps_base_oversubscribe=1 ctest ...` | **100/117 PASS** (all `15/15` `eq.*`; 4+13 deps failed only because `opal_cuda_support=0` disabled CUDA pointers in `MPI_Sendrecv`) | `353.11 s` (`gpu-ctest.log`) |
| §8C GPU CUDA-aware MPI | without `opal_cuda_support=0`, `^(gpu\.distributed_\|gpu\.thermal_distributed_\|track_b\.gpu_mpi_np2$)` | **17/17 PASS** (combined GPU CTest **117/117 PASS**, 0 skip) | `70.38 s` (`gpu-ctest-aware.log`) |
| §8C Standalone `gpu.host_default` | `ctest --test-dir build-gpu -R '^gpu\.host_default$'` | **1/1 PASS** | `0.73 s` (`gpu-host-default.log`) |
| §8C `compute-sanitizer` | `OMPI_MCA_opal_cuda_support=0` `memcheck` & `racecheck` on `test_equation_device_matrix 2d 1` | **0 errors / 0 hazards** | exit 0 (`gpu-{mem,race}check.log`) |
| §8C GPU codegen & client | `check_codegen_baseline.sh` (`alouette-gpu` Python) + staged `prefix-gpu` (`nvcc_wrapper`) | **PASS** (16 decls) / **11/11 PASS** | `8.37 s` (`client-gpu-ctest.log`) |

#### P4R.1–P4R.7 reconciliation and release decision

| Item | Status | Evidence |
|---|---|---|
| P4R.1 — Collective setup | **PASSED** | `6d645d4`; re-verified in `eq.collective` (native & GPU) |
| P4R.2 — Energy semantics | **PASSED** | `6d645d4`; re-verified in `eq.resolve*`, `eq.ch_production*` |
| P4R.3 — Positive Device tests & 4 checks | **PASSED** | `d667cc4`, `9d3fbbc`; `15/15` `eq.*` in GPU build, sanitizer 0/0, `11/11` GPU client |
| P4R.4 — Benchmark instrumentation & P11 audit | **PASSED** | `9d3fbbc`, `952366a`; uncontended sweeps, SSI/ABM restart audit, `nsys`/`cuobjdump`/`ptxas`/vec; `64² c2c` (`1.108`) & ABM `WorkloadReport` gap documented |
| P4R.5 — Compatible local reactions | **PASSED** | `9d3fbbc`, `952366a`; `10`-vs-`1` Device `0.999–1.002`, Host `0.993–1.059`, `31` kernels/step |
| P4R.6 — Integration (§8A–C, SLOTH ON/OFF) | **PASSED** | Native `287/287` (np40 oversubscribed) + `7/7`, SLOTH ON `51/51` + ext client, SLOTH OFF `9/9`, GPU `117/117` + `11/11` |
| P4R.7 — Release decision | **PASSED** | This dated §10 record |

* **Explicit limitations / non-claims:** Single shared T400 (`sm_75` running
  `sm_70` PTX) — no multi-GPU or `>=1024`-rank scaling; no HIP/SYCL hardware
  qualification; no MGIS on GPU; no `ncu`/`perf` hardware counters due to host
  permissions; no FFTW3/MGIS optional rebuilds in this run; `ALOUETTE_MONOTONE_STRICT=1`
  remains mismatched on the FFTW-free default stack against historical FFTW
  hashes; `WorkloadReport` restart estimates cover SSI only (not ABM history
  overlap); SLOTH itself does not yet accept driven CH (P12).
* **Release Decision:** **P4R PASSED** as an additive C++ spectral release
  candidate (`952366a`, legacy path unchanged as default, SLOTH unmodified).
  **P5 is unblocked** (not started here). Nothing pushed.

### P4R static review follow-up (working tree based on `8643e83`)

* **P4R.3:** A deliberately reset control diverged by more than `1e-12` in
  `c`; every post-refusal continuation matched the clean control within `1e-12`.
  `cmake --build build-p4r-host --target test_equation_restart -j8` and
  `ctest --test-dir build-p4r-host -R '^eq\.restart_identity(_mpi)?$' -V`
  exited 0 (2/2; `/tmp/opencode/p4r3-host.dZi2Bg/ctest.log`). With the
  `alouette-gpu` view and `OMP_NUM_THREADS=1`, `cmake --build build-gpu -j6
  --target test_equation_restart` and `ctest --test-dir build-gpu -R
  '^eq\.(device_restart|restart_identity)' -V --no-tests=error` exited 0
  (4/4 Host and T400 Device, serial and two ranks; `build-gpu/p4r-restart.log`).
* **P4R.4:** With the `alouette-gpu` view first on `PATH` and `CMAKE_PREFIX_PATH`,
  `cmake --build build-gpu -j6 --target bench_p4_phase_field` and
  `build-gpu/tests/bench_p4_phase_field --self-check-memory` both exited 0
  (`build-gpu/p4r-review.log`). Six exact-string fixtures covered unreadable
  input, either metric absent or malformed, and valid zero/nonzero values.
  This tests formatting before MPI or accelerator initialization, not GPU memory use.

### P5 — Assembled problem transactions and SSI state restart

Working tree based on `8643e83`. `SpectralEvolutionProblem` binds canonical
slots through `setModel`. The coupling validates its communicator against the
solver and checks the local `FieldState` layout separately (`FieldState` has no
communicator). Each Picard sweep uses the accepted evolved fields and native
ABM history with the latest external inputs. Call `executePostProcessings` once
after a successful `execute`, not inside a trial.

`saveStateCheckpoint` and `loadStateCheckpoint` use `equationProblemIdentity`
metadata (version 1) for accepted assembled SSI states. Callers restore external
inputs separately. State-only ABM continuation is refused; the existing solver
checkpoint format is unchanged. Trial history is not a new disk format.

The CPU installed consumer used `p=build-p4r-host/p5-prefix` and
`c=build-p4r-host/p5-client`: `cmake --install build-p4r-host --prefix "$PWD/$p"`,
`cmake -S tests/installed_consumer -B "$c" -DAlouette_DIR="$PWD/$p/lib/cmake/Alouette"`,
`cmake --build "$c" -j4 --target installed_legacy_test`, and
`ctest --test-dir "$c" -R '^eq.installed_legacy' --no-tests=error -V` exited 0
(2/2 including multistep history replay; `build-p4r-host/p5-client.log`).

Focused matrix: `b=build-p4r-host` and `b=build-gpu`, respectively `alouette`
and `alouette-gpu` Spack views first on `PATH` and `CMAKE_PREFIX_PATH`,
`OMP_NUM_THREADS=1`. Final commands (all exit 0; `$b/p5-check.log`):

```bash
cmake -S . -B "$b"
cmake --build "$b" -j6 --target test_equation_problem bench_p4_phase_field \
  test_equation_restart test_problems_coupling test_checkpoint_integration test_phase3_abm_checkpoint
ctest --test-dir "$b" -V --no-tests=error \
  -R '^(eq\.(input_layout|trial_retry|problem_restart|memory_metrics|device_restart|restart_identity)|wave3\.problems_coupling|checkpoint\.integration|phase3\.abm_checkpoint)'
```

CPU 15/15; CUDA build 23/23 including Host and T400 Device, serial and two
ranks. On 13×11 R2C, the three-step warmup, one-rank failure, nonconvergence
and two accepted ABM retries produced five outputs and zero measured maximum
field error against the clean trajectory. SSI replay after three steps also
matched for two steps (maximum error 0; tolerance `2e-12`). Field transfer
counters showed no added bulk Host/Device calls in the checked Picard steps
or injected failure. This is not a timing or allocation profile. No full §8
release matrix, SLOTH rebuild or performance qualification was run for P5.
