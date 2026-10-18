# QUESTION: should `ALOUETTE_WITH_MGIS` default to ON?

*A consultation document (2026-10-17), written to be handed to an independent
reviewer. The question: the CMake option `ALOUETTE_WITH_MGIS` currently defaults to
OFF — the decision and its reason are recorded in
`docs/DESIGN_M5_ELASTICITY.md` D10. Should the default be ON instead? This document
states the current state, the measured facts, and both cases with their weights. It is
NOT a design note and carries no authority; the resolution, when taken, lands as a D10
amendment plus the one-line CMake change, with the reason recorded either way.*

---

## 1. What the option is, and what the current default does

`ALOUETTE_WITH_MGIS` gates the MFront/MGIS constitutive interface of milestone M5:

- **OFF (the current default)**: no `materials/` sources, no MGIS headers, no
  `behaviours/` compilation, no MGIS-dependent ctest entries. The base build needs
  neither TFEL nor MGIS. This is the recorded D10 contract: **OFF means NOTHING** —
  the option's OFF state is itself gated by `m5_results.json` recording the six MGIS
  entries as `not_configured` with the reason (`scripts/report_m5.sh`).
- **ON**: `find_package(MFrontGenericInterface CONFIG REQUIRED)` with the measured
  discovery recipe, `materials/` compiles into `alouette_core`, the four
  `behaviours/*.mfront` sources compile at build time (`mfront` is REQUIRED — a hard
  error if absent), `ALOUETTE_HAVE_MGIS=1` becomes an INTERFACE define (the frontends
  refuse their MGIS flags politely under OFF), and the six MGIS ctest entries
  register (`mgis.adapter_contract`, `m5.mgis_elastic`, `m5.mgis_conductivity`,
  `m5.nonlinear_laminate`, `m5.newton_quadratic`, `m5.j2_uniaxial`).

The recorded reason for OFF (D10, verbatim in the note): *"Why OFF deviates from the
`ALOUETTE_BUILD_PYTHON` default-ON precedent, recorded so a consistency-fixer does not
flip it: pybind11 is a header-only-ish dependency already in every environment, while
TFEL is this project's heaviest single build (11m33s here) and is not needed by any
non-MGIS feature."* The record's purpose is to prevent a *silent* flip; a deliberate
re-examination by the owner is exactly the right way to change it — this document is
that re-examination's input.

**The user-facing context**: the option exists by explicit user direction
(2026-10-16: *"add some options in the cmake to make the link to mgis optional"*) —
the optionality is settled; only the default is at question here.

## 2. The measured facts

Every number below is measured on this machine (4 physical cores, the spack env); the
reviewer can re-derive each from the cited source.

| fact | value | source |
|---|---|---|
| TFEL's build time (the env's one-time cost) | **11m33s** | `AGENTS.md`, environment facts |
| TFEL/MGIS version pinning | tfel **5.2.0-dev, git `ff0959ece`**, mgis master — the **development branches**, by user direction 2026-10-16, moving in lockstep (the spack recipe's `mgis@master -> tfel@master`) | `AGENTS.md`, environment facts |
| The suite, OFF tree (`build/`) | **135/135** | the stage-3 exit gate run, 2026-10-17 |
| The suite, ON tree (`build-mgis/`) | **141/141** (135 + the 6 MGIS gates) | same |
| The six MGIS gates' total runtime | **≈ 39 s** (0.18 + 34.50 + 0.21 + 3.36 + 0.18 + 0.21; the elastic gate's 34.5 s dominates) | the gates' own printed walls |
| What ON adds to a *fresh build* | the 2 `materials/` TUs, the 3 MGIS test binaries, the 4 `mfront` behaviour compilations, the MGIS link | the CMake wiring (`CMakeLists.txt`, `src/CMakeLists.txt`) |
| The ON-vs-OFF *build* wall delta | **not precisely measured** — both exit-gate builds were fresh trees; the added pieces are small (TUs + 4 mfront runs) but no clean A/B number exists. A flip decision should either accept this or measure it first | honest gap |
| Is TFEL/MGIS in the project's env? | **yes** — `spack.yaml` (the masters env) carries them; every fresh concretization of THIS env installs them | `spack.yaml` |
| Can alouette build at all outside the spack env? | **no** — Kokkos, heFFTe, MPI, nlohmann-json, HDF5 are all env-only (no apt fallback; `libfftw3-dev` is absent and sudo needs a password) | `AGENTS.md`, environment facts |
| The MGIS conventions' provenance | measured against exactly `ff0959ece`: the true tensor shear components (`sigma_xy = 2 mu eps_xy`), the strides 6/6/36, `K[21] = 2 mu`, `Temperature` required, `update()` promoting `s0 <- s1` (MGIS's own header comment claims the opposite) | `mgis.adapter_contract`, the note §3(g) |
| What the MGIS surface is today | **examples only** (`13_mechanics_cell --mgis`, `12_thermal_cell --conductivity`). The CLI and the Python binding do not expose the MGIS/mechanics paths yet (D14: "they follow once green" — not yet landed) | `docs/DESIGN_M5_ELASTICITY.md` D14, `src/cli/main.cxx` |
| The precedent | `ALOUETTE_BUILD_PYTHON` defaults ON: pybind11 is in every environment, and the failure mode is a hard error (ON + absent → `FATAL_ERROR`, never a silent skip) | `CMakeLists.txt`, the M8 note |
| Licensing surface | the four `behaviours/*.mfront` are CeCILL-C adaptations (GPL-3-compatible), carried with attribution | `AGENTS.md`, Licensing |
| The two-tree flow | the D10 exit gate requires the suite green with the option **ON and OFF** → two build trees exist under either default (`build/` + `build-mgis/`); the OFF tree is the proof of "OFF means nothing" (it catches an MGIS include leaking outside the option) | the note D10, the stage-3 exit run |

## 3. The case FOR default ON

1. **The exercise property (the rot risk is real and already demonstrated by
   contrast).** Under OFF-default, the ON path runs *only* when someone manually runs
   the exit gate. Between M5's landing and any future MGIS-touching work, the ON tree
   is unexercised. The M8 precedent shows the alternative: the binding runs in every
   default suite (`m8.*`), so it never rots. The MGIS side has six gates whose pins
   (the conventions above) are exactly the kind of thing that silently drifts.
2. **The environment argument for OFF is weaker than it looks.** The D10 reason cites
   TFEL's build weight — but that cost is paid by the *env*, once, and the env is
   mandatory anyway: no alouette build exists without the spack env, and THIS env
   already carries TFEL/MGIS. A default-ON build adds no new environment requirement
   *for this env*; the per-build delta is the materials TUs + the behaviour
   compilations (small, though not precisely measured — see §2).
3. **The project's stated identity includes the constitutive interface.** `AGENTS.md`
   opens with *"a Fourier-spectral solver for phase-field microstructure evolution and
   FFT-based homogenization, **with MFront/MGIS constitutive behaviours**"*. A default
   build without it is a partial build of the project's own scope statement.
4. **The default report would tell the truth about the whole tool.** Under OFF, the
   default `m5_results.json` records the six MGIS gates as `not_configured` — an honest
   but incomplete picture. Under ON-default, the default report covers the full M5
   surface.
5. **The MGIS gates are cheap.** ≈ 39 s on a suite whose MGIS-free part runs the m5
   gate family at ~13 minutes; the runtime argument against ON is negligible.

## 4. The case AGAINST default ON

1. **The development-branch volatility lands in the default suite.** TFEL/MGIS are
   pinned to *master* (moving targets, by direction). Under ON-default, an upstream
   push that breaks the measured conventions (or the API) breaks the DEFAULT build
   and the DEFAULT suite until diagnosed — the exact class of failure the option
   isolates. The house has already paid for this class once (the env's make 4.3-vs-4.4
   LTO jobserver trap, recorded in `AGENTS.md`): an environment component moved, and a
   build died in a non-obvious way. Under OFF-default, the blast radius of an upstream
   push is the opt-in tree only.
2. **The behaviours need `mfront` at BUILD time.** ON requires the binary on PATH
   (`find_program ... REQUIRED`): another hard dependency in the default path. Under
   OFF, a phase-field-only user can edit `spack.yaml` to drop TFEL/MGIS entirely and
   still build the core; under ON-default that legitimate simplification breaks the
   configure.
3. **Nothing user-facing is lost today.** The CLI and Python do not expose the
   MGIS/mechanics paths yet (§2). The default build's *users* gain nothing from ON
   today; only the gate exercise changes. Flipping the default before the surface
   exists optimizes the builder's test matrix at the cost of every fresh build
   carrying the dependency.
4. **M6 does not need it.** The next milestone (the microstructure → properties
   pipeline) has a direct `λ(φ)` path; the MGIS property path is the optional
   extension (the D12 pattern). The default suite's next milestone would carry the
   ON cost without exercising the MGIS surface in its gates.
5. **The two-tree flow is invariant.** The D10 exit gate requires BOTH configurations
   green, so two trees exist under either default. Flipping the default does not
   remove the OFF tree or its maintenance; it only moves which tree is "the usual
   one". The net workflow change is small — which also cuts both ways (§3.1).
6. **The failure mode is a hard error by design.** The house rule ("never a silent
   skip", the M8 precedent) means ON + absent-dependency is a `FATAL_ERROR`. A
   default-ON therefore converts "TFEL/MGIS not installed" from a non-event into a
   build failure for anyone whose env lacks them (a colleague's env, a trimmed
   `spack.yaml`, a future CI runner that wants the fast core).

## 5. The middle positions

- **Flip later, on a trigger.** The natural trigger is D14's follow-up surface: when
  the CLI and/or the Python binding expose the mechanics/MGIS paths, the default
  build's users actually gain from ON, and the "optimize for the users" argument
  (§4.3) dissolves. The flip is a one-line change plus a recorded D10 amendment; it
  can be scheduled.
- **ON-default with the pin stabilized.** §4.1 is the strongest con. If TFEL/MGIS move
  to versioned releases (instead of master), the volatility argument weakens
  materially, and §3.1 (the rot risk) becomes the dominant consideration.
- **Keep OFF, but schedule the ON exit gate.** The current state already runs both
  trees at milestone boundaries; an alternative is to keep OFF-default and add the ON
  run to a periodic cadence — though the house has no CI yet (the M3 audit's §12 CI
  tiers are still open), so "periodic" currently means "at milestones".

## 6. What the reviewer should weigh

1. **Which failure hurts more, and how likely is each?** (a) An upstream master push
   silently rotting an *unexercised* ON path until the next milestone boundary
   (OFF-default's risk); (b) the same upstream push breaking the *default* build and
   suite immediately (ON-default's risk). Note the asymmetry of detection: (b) is
   loud and immediate; (a) is quiet and deferred.
2. **Whose build is the default for?** This env (which has everything), a colleague's
   env, a trimmed phase-field-only env, a future CI runner? The answer determines
   the weight of §4.2/§4.6.
3. **Does the exercise property outweigh the volatility?** The six gates' pins are
   against exact commit `ff0959ece`; how much value is there in running them every
   suite vs at boundaries, given the master-branch pinning policy?
4. **Is the timing argument (§4.3) or the identity argument (§3.3) the right frame**
   — is the default a statement of scope, or a convenience for the common builder?
5. **What should the recorded reason say if flipped**, and what would need to change
   with it (the `AGENTS.md` build section, the D10 text, the `report_m5.sh` OFF-branch
   documentation — all small, all known).

**Pointers for verification** (the reviewer should not take this document's word):
`docs/DESIGN_M5_ELASTICITY.md` D10 + §10 (the option's contract and the executed
outcome); `CMakeLists.txt` + `src/CMakeLists.txt` (the wiring, the hard-error
semantics); `scripts/report_m5.sh` (the OFF/ON reporting); `AGENTS.md` (the
environment facts, the measured conventions, the licensing note); `spack.yaml` (what
the env carries); `git log --oneline` (`64755b9` — the stage-3 commit whose message
records the measured gate outcomes).
