# Superseded by the 25 µm diameter request — 2026-11-17

The user confirmed that the intended pore size is **25 µm diameter**, not
25 µm radius. The 100×600 µm run here used `--radius 2.5e-5` (50 µm
diameter). Its MPI launcher was sent SIGINT after that correction; log and
frames remain in place. The last observed accepted time before the signal
was approximately `3.48e-6 s`; this is not a completed long-run result.

The replacement uses `--radius 1.25e-5` in the same 100×600 µm box and at
the same 0.25 µm spacing. It is a **new initial condition**, not continuation
of this checkpoint. Other thermodynamic/transport parameters remain fixed.
See `../joint_demo_d25_y600_2026-11-17/` for pilot and long-job state.
