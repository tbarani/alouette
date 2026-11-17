# Superseded by the taller-y request — 2026-11-17

The user requested extending the **200 µm y dimension by 2–3×** while this
100×200 µm full-pore demonstration was running. The MPI launcher was sent
SIGINT to avoid spending the machine budget on the superseded geometry.
Existing log, frames and any periodic checkpoint are retained in place.
This is an interrupted exploratory run, not a completed acceptance result.

The replacement target is 100×400 or 100×600 µm, at the same 0.25 µm cell
spacing, full-pore radius 25 µm, same transport parameters and gradient.
Selection is gated on the existing heat/newton tolerances and a measured
pilot. Grid enlargement is a new initial-value problem, not a restart of
the smaller-domain checkpoint.
