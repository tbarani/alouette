# r2c gate registration (docs/DESIGN_R2C.md)

Each implementation lane of the r2c work drops its own `.cmake` file in this
directory; `tests/CMakeLists.txt` glob-includes every file here
(`CONFIGURE_DEPENDS`), so lanes never edit `tests/CMakeLists.txt` itself.

Convention for a file here:

- `add_executable(<test> <test>.cxx)` + `target_link_libraries(<test> PRIVATE
  alouette_core)`, mirroring the entries in `tests/CMakeLists.txt`.
- `add_test(NAME <gate> COMMAND <test> ...)`; copy the `${ALOUETTE_MPIRUN}`
  registration pattern from the `m2.np_match_serial_*` entries for any
  multi-rank case, and give it `LABELS mpi` (the label contract at the top of
  `tests/CMakeLists.txt`: concurrent `mpirun` launches exhaust OpenMPI's slot
  count, so mpi gates run sequentially).
- `set_tests_properties(<gate> PROPERTIES TIMEOUT <s>)`.
- After adding a file, re-run the configure step (`cmake -S . -B build ...`)
  before building the new target.
