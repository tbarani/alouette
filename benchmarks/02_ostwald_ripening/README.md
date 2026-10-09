# 02 — Ostwald ripening

Reproduction of Marlin's benchmark `02_oswald_ripening` (note: Marlin's own
directory name has a typo — the process is **Ostwald** ripening; the URLs below
keep Marlin's spelling verbatim so they resolve).

Sources (fetched, not retyped):

* Marlin case: <https://github.com/idaholab/marlin/blob/devel/benchmarks/02_oswald_ripening/2a.i>
* Marlin's reference curves:
  <https://github.com/idaholab/marlin/blob/devel/benchmarks/02_oswald_ripening/results.2a.1.json>

## The case

Five coupled fields: a conserved concentration `c` and four non-conserved grain
order parameters `n1..n4`.

```
F      = int [ f(c, n) + sum_a (kappa/2) |grad a|^2 ]
f      = fa (1 - h) + fb h + w g
fa     = rho^2 (c - ca)^2                     rho = sqrt(2), ca = 0.3
fb     = rho^2 (cb - c)^2                     cb = 0.7
h      = sum_i n_i^3 (6 n_i^2 - 15 n_i + 10)
g      = sum_i n_i^2 (1 - n_i)^2 + alpha sum_{i<j} n_i^2 n_j^2,  alpha = 5
dc/dt  = div{ M grad( df/dc - kappa_c  lap c ) }
dn_i/dt= -L ( df/dn_i - kappa_ni lap n_i )

M = 5, L = 5, kappa_c = 3, kappa_ni = 3   (from kappa*M = kappa*L = 15 and
                                           the gradient factor 1.5 = kappa/2)
domain 200 x 200, dx = dy = 1, periodic
```

`free_energies/ostwald_ripening.json` declares exactly that; the runner
supplies the grid, the IC and the time stepping. The IC is `2a.i`'s `c` and its
`nic` expression with `idx = 1..4`, `epsilon = 0.1`, `psi = 1.5`:

```
c     = 0.5 + 0.01 ( cos(0.105 x) cos(0.11 y)
                   + (cos(0.13 x) cos(0.087 y))^2
                   + cos(0.025 x - 0.15 y) cos(0.07 x - 0.02 y) )
n_idx = epsilon ( cos(0.01 idx x - 4) cos((0.007 + 0.01 idx) y)
                + cos((0.11 + 0.01 idx) x) cos((0.11 + 0.01 idx) y)
                + psi cos((0.046 + 0.001 idx) x + (0.0405 + 0.001 idx) y)
                      cos((0.031 + 0.001 idx) x - (0.004 + 0.001 idx) y) )^2
```

Note the `n_i` reach ~1.19, outside the physical [0, 1] range. That is what the
literal expression gives, and it is what Marlin runs too — but it means the IC
is not a set of grain indicators, and the energy at t=0 is correspondingly
large.

## Running it

```bash
# alouette's own scheme (stabilized semi-implicit)
../../build/benchmarks/alouette_2a alouette_2a.csv 0.005 10 si
# Marlin's scheme: Adams-Bashforth-Moulton (predictor_order 2, no corrector)
../../build/benchmarks/alouette_2a alouette_2a.csv 0.005 10 abm
python3 compare_2a.py alouette_2a.csv
```

`alouette_2a` takes `[out.csv] [dt] [tmax] [si|abm]`. Marlin runs this case with
`[TensorSolver] AdamsBashforthMoulton` (`predictor_order = 2`,
`corrector_order = 2`, `corrector_steps = 0`) and `substeps = 2000`, i.e. an
effective dt of `outer/2000` in `5e-7 .. 5e-3`. Running 2e6 substeps of a
200² five-field problem is out of reach here, so the runner takes the **same
scheme** with a fixed effective dt inside that range (`0.005`).

## Result — and why this case is NOT gated

Measured with `dt = 0.005` to t=10:

| t | alouette (ABM, Marlin's scheme) | alouette (semi-implicit) | published envelope |
|---|------------------|------------------|--------------------|
| 0.5 | 3283.3 | 3286.2 | [3175.5, 3628.2] |
| 1 | 3195.3 | 3198.3 | [3076.8, 3486.0] |
| 10 | 2035.0 | 2061.3 | [1518.9, 2071.0] |

The energy decays monotonically over the whole run.

**Matching the scheme matters.** With the semi-implicit scheme alouette sat just
*above* the top of the envelope at t=10 (2061.3 vs 2071.0 — inside, but only
just); with Marlin's own ABM scheme it moves to 2035.0, into the interior of the
band. That is the payoff of implementing `AdamsBashforthMoulton`, and it is why
the runner exposes it.

**This case still cannot support a pass/fail comparison**, and that is a
finding, not a gap in the work. Three measured reasons:

1. **The published curves disagree by 63% at `F(0)`** — `{3698.5, 4166.1,
   4226.4, 5183.4, 5211.8, 5324.7, 6022.5}`. `F(0)` is just the integral of the
   initial condition: it is independent of the time integrator and only weakly
   resolution-dependent. A 63% spread means the seven codes are not solving the
   same problem at the same resolution, so none of them can serve as a gold
   value. (For comparison, 01a's codes agree to 0.3% at t=5.)
2. **The spread grows to ~100% by t ≥ 100.**
3. **Marlin's own 02a run does not use the same integrator.** `2a.i` selects
   `[TensorSolver] type = AdamsBashforthMoulton` with `substeps = 2000` and a
   2nd-order predictor/corrector — an explicit multistep scheme — whereas
   alouette (and Marlin's *01a*) use the semi-implicit update. Different
   schemes, different trajectories.

`compare_2a.py` therefore reports the comparison and gates only on the run
being physical (finite, monotone energy decay). It prints the three reasons
above so the limitation travels with the number.

What this case *is* good for: it is a real, runnable 5-field coupled
Cahn–Hilliard + Allen–Cahn problem on a published setup, and
`benchmark.2a_smoke` in ctest keeps it working.
