# Read-only reference check and proposed night command — 2026-11-17

All our simulation processes were stopped at the user's request. The
32-rank, centred 25 µm-diameter run is recorded as `failed_or_interrupted`
because it was sent SIGINT, not because a numerical failure was observed.
No new simulation, SLOTH build/run or Python binding build was launched.

Reference checkout: `/home/tb263902/projects/PoroMigration`, HEAD
`026b99b737ecd733ef6d2dc3b9f7c9561ad7f71f`. This check inspected source and
searched launch-script options; it did not recover a reference run's resolved
`Simulation_params`.

## Source facts

- `clusters/run_example_topaze.sh:47–50` invokes
  `Poro_ThermalCoupling2Damrtest4`; `run_example_pleiades.sh:32–35` invokes
  `Poro_ThermalCoupling2Damrtest2`. Neither script selects test6 or test7.
- Their geometry options are `lx=50 µm`, `ly=300 µm`, `center_x=50 µm`,
  `center_y=250 µm`: **centre_y/Ly = 5/6**, toward the upper/cold boundary.
  They request `tend=5e-4`, `eps=1e-6`, `mob=250`, `rhos_tilde=5e-6`.
  Do not silently substitute those runtime options for test6 defaults.
- `src/TestParameters/TestParameters.hpp:33–37,91–94` defaults to
  radius **25 µm**, ax=ay=1, centre `(50,50) µm` in a 50×100 µm box.
  `TestParameters.cpp:36` explicitly labels `-rad/--radius` as **radius**.
  The default is therefore 50 µm diameter; the user's requested 25 µm
  diameter is an explicit, different choice.
- `tests/ThermalCoupling/2D_amr/test6/main.cpp:66–79,135–141` uses upper
  cold/lower hot reservoirs and a Cartesian ellipse/circle.
- **Test7, not test6, is axisymmetric**:
  `tests/ThermalCoupling/2D_amr/test7/main.cpp:11–12,47` sets x=r and
  forces the pore onto r=0; lines 250,258,314,319 set
  `Geometry::Axisymmetric`. Doubling Cartesian x is not an implementation
  of radial divergence or cylindrical volume weights.
- Further initialization difference, not fixed here:
  `src/PoreGeometry/PoreGeometry.hpp:147–148` uses
  `0.5+0.5*tanh(2*distance/thickness)`, whereas alouette's current CLI
  (`src/cli/boundary_pore_run.cxx:296–297`) uses
  `0.5+0.5*tanh(distance/epsilon)`. Equal numeric width parameters do not
  create identical initial profiles. No exact-reference initialization
  claim is made for the existing movies or proposed night run.

## Adapted command for the user to run tonight

Preserve the requested 100×600 µm **full Cartesian** box and **25 µm
diameter**. Match the launch scripts' *relative y placement*, not their
absolute geometry: centre_y/Ly=5/6 gives **y=500 µm**. The cold face is at
600 µm; the pore's initial upper edge is at 512.5 µm, leaving 87.5 µm
clearance. The midpoint-reference thermal profile gives **1980 K** at that
centre (before preparation), with unchanged bottom/top 2030/1970 K.

`night_command_cold.txt` is an adapted demonstration command, **not run**.
This shifted initial placement has not been piloted at the existing strict
tolerances. The prior 4.6-hour cost projection is from the centred-pore
pilot, not a measurement for this placement. The final time remains
`1e-4 s`; relocation provides more geometric runway, not more elapsed time.
