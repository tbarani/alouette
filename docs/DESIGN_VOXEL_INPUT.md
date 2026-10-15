# Voxelized microstructure input (the MEROPÉ path)

**Status:** draft v1.1 (2026-10-16), reviewed. The oracle's required changes are
applied (§8 records them); §7's open questions carry the review's verdicts. Scope
agreed with the user: land it **before** M5, because M5's elasticity workflow
(MEROPÉ → orientation-indexed voxels → tensor cell problem) is the same reader
plus one extension, and M4's `lambda_voxels` is the consumer available today.

## 1. Scope and motivation

Mérope (Josien, Mines Paris–CEMEF; GitHub `MarcJos/Merope`, HAL hal-04486524) is the
microstructure generator used in the AMITEX_FFTP ecosystem: it builds RVEs (spheres,
polyhedra, polycrystals, Gaussian fields, boolean combinations), voxelates them, and
writes the pair AMITEX consumes for thermal homogenization — a `.vtk` voxelization plus
a per-phase coefficient file. Reproducing that workflow is the natural M4→M5 bridge:

```
Mérope (Zone.vtk + Coeffs.txt)  →  read  →  phase→λ map  →  slab field  →  ThermalCell
```

Today every `m4.*` fixture builds its voxel field *analytically in the test*. The
AGENTS.md claim "Microstructure input reads VTK legacy" is **stale** — no reader exists
in `io/` (checked: `io/` has only writers + checkpoint). Correcting that line is in the
close-out checklist (§9).

**MEROPÉ itself is not buildable here** (its install wants MKL, voro++, numba, and a
CEA-internal procedure first), so the fixtures are hand-authored to the byte-level spec
of §2 and validated against the **real VTK legacy reader** (`vtkStructuredPointsReader`
via `/usr/bin/python3` + the system VTK, outside the spack env — the `verify_vti.sh`
precedent: a real reader, not a marker check). The spec below is extracted from
MEROPÉ's *source* at commit `6aaaa00`; each extracted fact cites its file. Reference
only — no MEROPÉ code is copied (its licence is a CEA research agreement; a file format
is not its code). The ASCII variant of the format is **not** a MEROPÉ artifact: the
writer is hardwired to `headerBIN` (`VTKStream.cxx:13-21`); ASCII acceptance is a
reader-side permissiveness (ours and MEROPÉ's own, `VTKRead.cxx:42-49`), and the ASCII
fixtures are hand-authored VTK-legacy variants (D7).

## 2. The Mérope voxel format, specified from source

What `vox.vtk_printer_3D().printVTK(gridRepr, file, nameValue="MaterialId")` writes
(`modules/merope_core/{src/VTKStream.cxx,include/VTKinout/{VTKStream.hxx,
VTKStream.ixx,VTK_adapter.ixx,VTK_printer_for_dynamic_voxellizer.hxx}}`):

```
# vtk DataFile Version 4.0
<title line>                          # arbitrary, possibly empty (VTKStream.cxx:15-19)
BINARY                                # the writer always writes BINARY (:13-21)
DATASET STRUCTURED_POINTS
DIMENSIONS nx+1 ny+1 nz+1             # NODE counts = voxels + 1  (see 2.1)
ORIGIN  0. 0. 0.                      # literally two spaces (:56) -- tokenize, never byte-match
SPACING dx dy dz                      # voxel pitch, at default ostream precision (6 sigfig, :57)
CELL_DATA nx*ny*nz                    # the payload length = VOXEL count (:66)
SCALARS <nameValue> <dtype>           # MaterialId | custom; dtype: see 2.4
LOOKUP_TABLE default
<payload -- starts at the byte immediately after this line's newline (VTK_adapter.ixx:59-60)>
```

The reader **tokenizes** the header (whitespace-separated tokens, `\r\n` tolerated);
it never byte-matches lines. `LOOKUP_TABLE` is **required and any table name is
accepted** (MEROPÉ's own reader: optional line, any name — `VTKRead.cxx:128-132`; we
require it because the payload boundary is defined as its newline).

1. **DIMENSIONS are node counts, one more than the voxels.** MEROPÉ's internal
   `nbNodes` means *voxels* — its own doc comment: "`@param nbNodes : total number of
   voxels`" (`Grid/PreGrid.hxx:71`, `create_grid_parameters_N_L`); the printer adds +1
   when emitting `DIMENSIONS` (`VTKStream.cxx:55`). So the file is VTK-standard
   (STRUCTURED_POINTS with node dimensions; the voxels are the cells), and
   **`CELL_DATA` is the authoritative voxel count**. The reader cross-checks
   `(DIM_x−1)·(DIM_y−1)·max(DIM_z−1, 1) == CELL_DATA` and refuses a mismatch —
   the guard
   against the obvious misreading (taking DIMENSIONS as voxels inflates the grid by
   one voxel per axis and desynchronizes from the payload).
2. **The z-rule for 2D files.** The 2D printer delegates to the 3D one with
   `nz = 0` and `dz = 1` (`VTKStream.cxx:47-50`, the delegation at `:49`), so a
   2D file carries `DIMENSIONS nx+1 ny+1 1` and `SPACING dx dy 1`. A strict
   cells-rule would give `Π = nx·ny·0`, so the reader's voxel z-count is
   `max(DIMENSIONS_z − 1, 1)`: a 2D Mérope file yields `(nx, ny, 1)` —
   alouette's `Nz = 1` convention, with `L_z = nz·dz = 1` exactly as the 2D
   spectral grid expects. This is *exactly* MEROPÉ's own reader (it decrements
   nz only `if (nz > 1)`, `VTKRead.cxx:66-73`, then requires `ng == CELL_DATA`,
   `:75, 94-98`); both writer families satisfy the cross-check.
3. **The payload is BINARY, big-endian** (VTK legacy convention; MEROPÉ byte-swaps on
   little-endian hosts, `VTKStream.ixx:30-95`), and the decode contract is:

   **file position `p` ↔ voxel `(x = p mod Nx, y = (p/Nx) mod Ny, z = p/(Nx·Ny))`**

   The derivation, on record because the whole reader stands on it: the writer's
   loops are `for k, for j, for i` with `i` innermost (`VTKStream.ixx:106-108`), so
   the file's fastest axis is `n[0]`; the value written at file position
   `i + n[0]·(j + n[1]·k)` is `vectorData[k + n2·(j + i·n[1])]` (`:110`) — a
   *permutation* against MEROPÉ's internal linearization `ijk[2] + N[2]·ijk[1] +
   N[2]·N[1]·ijk[0]` (`MultiDArrayObject.ixx:190-203`), i.e. the voxel with axis-0
   index `i`; axis 0 is x (the DIMENSIONS dispatch passes `n[0]` as the VTK x count,
   `VTKStream.hxx:48-49` → `VTKStream.cxx:55`; `getCenterVoxel` maps `ijk[d]` to
   spatial coordinate `d`, `CartesianGrid.ixx:16-22`). MEROPÉ's own reader round-trips
   the same alignment (`Grid.ixx:35-43`: file position `I` → internal index
   `k + j·nz + i·nz·ny`). This is C order over `(k, j, i)` — the same layout as
   alouette's `(Nz, Ny, Nx)` fields, checkpoint datasets and `Field` storage
   (`Field.h:14,25`), so the payload drops into the existing conventions with no
   transpose. All payload index arithmetic is `std::size_t`.
4. **Dtypes** (`VTK_adapter.ixx` `name_type`, `:14-25`): `unsigned_short` (the
   printer's instantiation for `Pure(int)` voxellizations —
   `printVTK<unsigned short>`, `VTK_printer_for_dynamic_voxellizer.hxx:24`), `float`,
   and `double` (`printVTK<double>` for `Pure(real)`, `:29`). **The pinned set is the
   writer's.** MEROPÉ's internal `PhaseType` is `long` (`GeomTypes.hxx:17`); the file
   dtype is `unsigned_short` because the *printer* narrows to it (ids bounded by the
   `NB_PHASE_USHORT = 15995` convention, `ConvertGrix.hxx:72-73`). MEROPÉ's own reader
   accepts a different set (char/unsigned_char/short/unsigned_short) and *refuses*
   float/double (`VTKRead.cxx:110-124`) — "matching MEROPÉ's reader" is not a coherent
   alternative; anything outside the writer's set is refused by ours.
5. **ASCII payloads are accepted too**: whitespace-separated values in the same
   order (MEROPÉ's reader accepts `ASCII` or `BINARY`, `VTKRead.cxx:42-49`). The
   gates compare the two parsers on the same content (a mirror is not a test until
   something compares them), with the ASCII numbers written as exact round-trips of
   the BINARY payload (17 significant digits) so "identical" stays exact.
6. **`Coeffs.txt` semantics** (the AMITEX contract, `doc/Amitex.md`: "Coeffs.txt —
   the name is important — contains the thermal coefficient of each phase"): one
   ASCII number per line, **line `i` (0-based) = the coefficient of phase `i`**
   (`VTK_adapter.ixx:78-84`, `printCoeffs`). The *indexing* holds in both writer
   paths; the *value's meaning* is path-dependent (recorded): in the segmented /
   AMITEX path the values are the phase coefficients (`ConvertGrix.ixx:78-116`); in
   the `removeUnusedPhase` path they are an id map (`phaseValues[i] = i`,
   `ConvertGrix.ixx:119-126`). `from_coeffs` implements the indexing and takes the
   values as λ; a `removeUnusedPhase` file must be consumed through `from_json`
   pairs instead (documented in the example).
7. **Ids are opaque.** Mérope writes phase indices (its convention: `i = 0` is the
   matrix phase), but nothing in the file distinguishes a phase id from a grain id.
   The *map* assigns meaning — which is what makes the same reader serve M5
   (grain id → elasticity tensor) without a format change.
8. **The vector form exists and is deliberately not read at v1.** For
   `array<double, DIM>` voxels the writer emits `FIELD FieldData 1` + a
   `<name> <DIM> <n> double` line and interleaved components (`VTK_adapter.ixx:61-64`,
   the array branch of `writeVector` at `VTKStream.ixx:111-114`) — that is how
   orientation fields would travel. M5 extends the reader to it; the layout is
   recorded here so M5 extends rather than re-derives.

**Refusals, all pinned (the no-silent-fallthrough rule; `host(i,j,k)` is unchecked
pointer arithmetic — `Field.cxx:206-217` — so every guard is an explicit throw):**
bad magic/header; `BINARY`/`ASCII` anything else; dims/CELL_DATA mismatch (2.1);
`CELL_DATA == 0` or any non-positive voxel count (a `DIMENSIONS 1 1 1` file yields
`Π = 0` and is not a structure); non-positive or non-finite SPACING (refused here,
at the cause — not downstream where `SpectralGrid`'s L validation would report it
far from the file); `ORIGIN` ≠ 0 (Mérope writes 0; a nonzero origin is not this
format's meaning of spacing); unknown dtype token; truncated payload; **payload
longer than CELL_DATA** (trailing bytes mean the file contradicts its own header —
MEROPÉ's reader silently ignores them, `VTKRead.ixx:14-28`; we refuse); missing
`LOOKUP_TABLE` line; for `fill_local`: a `VoxelStructure` whose payload length
disagrees with its declared voxel count (a corrupt structure — `read_structure`
never produces one, but the struct is buildable by hand, and `fill_local` indexes
the payload directly, so without the guard it would be an out-of-bounds read,
not a refusal); box ⊄ structure; extents disagreeing with the field.

## 3. The API

`include/alouette/io/voxel.h` + `src/io/voxel.cxx`, namespace **`alouette::voxel`**
(one level — every `io/` header is flat `namespace alouette`; a nested
`alouette::io::voxel` would invent a convention the module does not have, and
`read_structure`/`fill_local` are too generic for the flat namespace). No MPI
anywhere in the module (D1); no Kokkos types in the interface beyond `Field`.

```cpp
/// A voxelized structure read from a VTK-legacy file.
struct VoxelStructure {
  int nx, ny, nz;          ///< VOXEL counts (DIMENSIONS are nodes; D3)
  double dx, dy, dz;       ///< SPACING (the voxel pitch)
  std::string scalar_name; ///< the SCALARS name (e.g. "MaterialId")
  bool integral;           ///< true: `ids` (uint16); false: `values` (double)
  std::vector<std::uint16_t> ids;    ///< payload, x-fastest C order (p -> (x,y,z), 2.3)
  std::vector<double> values;        ///< payload (float|double SCALARS)
  std::size_t voxel_count() const;   ///< == ids.size() xor values.size() (invariant)
};

/// Read a file (BINARY or ASCII). Serial: any rank may call it (D1).
/// \throw std::runtime_error on a malformed file, with the reason.
VoxelStructure read_structure(const std::string& path);

/// The id -> lambda table.
struct PhaseMap {
  std::map<std::uint16_t, double> table;
  static PhaseMap from_coeffs(const std::string& path);  ///< Coeffs.txt: line i = phase i (2.6)
  static PhaseMap from_json(const std::string& path);   ///< {"phases":[{"id":0,"lambda":1.5},...]}
  void define(std::uint16_t id, double lambda);
  double at(std::uint16_t id) const;  ///< THROWS on an unmapped id (D2)
  bool covers(std::uint16_t id) const;
};

/// Fill the caller's local slab. The box origin (ox,oy,oz) is explicit; the
/// extents are the FIELD's own shape3() -- the field IS the slab (the m4
/// pattern: Field("lambda", kNx, ny_local), test_m4_rank_invariance.cxx:272).
/// Guards: field shape positive; box+shape inside the structure; for the
/// PhaseMap overload, EVERY id in the box must be mapped (D2 -- the refusal
/// fires on the production path, not just at PhaseMap::at()).
/// `integral` structures go through the map; real-valued structures fill 1:1.
void fill_local(const VoxelStructure& s, const PhaseMap& m,
                int ox, int oy, int oz, Field<double>& out);
void fill_local(const VoxelStructure& s,
                int ox, int oy, int oz, Field<double>& out);
```

The caller supplies the box exactly as the `m4.*` gates do from rank/size under the
documented single-axis heFFTe convention. `SpectralGrid` cannot replace it: it
carries *global* extents, not the local slab shape, and the field must exist before
`ThermalCell` is constructed (chicken-and-egg). The example inherits the m4
precedent's refusal of `np ∤ Ny` (`test_m4_rank_invariance.cxx:963-975`) rather
than asking the backend.

The example `examples/12_thermal_cell` gains the input path — its README's own
stated extension point ("A different microstructure — replace `fill_disk`"):
`thermal_cell [--structure Zone.vtk [--coeffs Coeffs.txt | --phase-map map.json]]`.
The grid is built **from the file**: `L = n·dx` per axis (SPACING is written at
6-significant-digit ostream precision, `VTKStream.cxx:57`, so the file is the
authority), with the reconstruction asserted. No CLI in v1 (the M4 precedent:
examples, not CLI).

## 4. Decisions

- **D1 — the reader is serial and MPI-free; distribution is explicit.** Any rank
  calls `read_structure`; `fill_local` takes an explicit box origin. Rationale:
  (a) it mirrors the M8 `set_field` convention (the same global array notion on
  every rank, sliced per rank); (b) `io/` public headers stay free of `mpi.h` (the
  house boundary rule); (c) the np=1 gates exercise the reader with no MPI at
  all. Memory note, stated not hidden: a global buffer per rank costs
  `voxels × 2 bytes` (uint16) — 32 MB at 256³, fine here; MPI-IO subarray reads
  are the documented follow-up when structures get big (a rank-0 + `Bcast`
  convenience would be two lines of caller code and is declined — YAGNI).
- **D2 — an unmapped id throws, on the production path.** A silent default
  (`lambda = 0` or anything else) would poison the cell solve invisibly: a
  zero-conductivity voxel makes the network solution singular, a wrong default
  shifts `lambda*` with no trace. The refusal fires inside `fill_local` (which
  walks the ids), not only at `PhaseMap::at()` — and the gate pins it through
  `fill_local` as a negative control. (The same rule as the OutputSeries name
  refusal: refuse up front, not wrong for the whole run.)
- **D3 — voxel-vs-node semantics are cross-checked, never trusted.** We store
  VOXELS; `DIMENSIONS` are nodes; `CELL_DATA` must equal
  `(DIM_x−1)·(DIM_y−1)·max(DIM_z−1, 1)` (x/y voxel counts of 0 are refused as
  non-positive; only z gets the `max(·,1)` — the 2D rule); a mismatch refuses
  the file (§2.1-2.2).
- **D4 — `unsigned_short` ids and `float`/`double` values are both first-class.**
  The id path goes through a `PhaseMap`; the real path fills the field directly
  (Mérope's `Pure(real)` voxellization is already the coefficient field — its
  `apply_coefficients` bakes real values per phase before printing).
- **D5 — no semantic inference from names.** `scalar_name` is carried (a file
  that says `MaterialId` and a file that says `temperature` are different
  things), but the *dtype*, not the name, selects the path (D4): a `double`
  SCALARS file named `MaterialId` still fills 1:1. Documented to prevent the
  "helpful" heuristic.
- **D6 — endianness is handled at load**: big-endian payload → host order, the
  swap guarded by `std::endian` (C++20). Content-pinned by the gates: the
  fixtures carry **non-palindromic** ids (1, 2 — a byte swap changes both; 0 and
  0x0101 do not), and the cross-read gate doubles as the fixtures' endianness
  oracle (the real VTK reader mis-reads a mis-authored fixture).
- **D7 — provenance of fixtures.** Hand-authored per §2, each checked in under
  `tests/reference/` with a provenance comment (spec, MEROPÉ commit, the §2
  citations); BINARY fixtures are byte-level per the writer's code, ASCII
  fixtures are hand-authored VTK-legacy *variants* (the writer emits BINARY
  only). The `vtk_cross_read` gate validates the fixtures against the real VTK
  legacy reader. **The D7 upgrade HAPPENED (§11's postscript): a real Mérope
  run became available the same day** — `tests/reference/merope_zone64/` is
  the real writer's output, checked in with its generation script, gated by
  the cross-read gate's case 2, and the gates did not change.
- **D8 — non-goals (stated, not hidden):** composite voxels (M6: the segmented
  `printVTK_segmented` zone-fraction convention is recorded in §2.6's source cite
  but NOT decoded); the `FIELD` vector form (M5, §2.8); `.vti`/XML *reading* (we
  write those; reading them is a different reader for a different need); MPI-IO
  (D1's follow-up); the CLI; any Mérope-side generation. **Amended by user
  direction (see §10): the Python exposure IS in scope** — `read_structure`,
  `PhaseMap`, the λ assembly and `ThermalCell` itself are bound, and the
  "no Python in the exit gate" clause is overturned.

## 5. The pre-registered gate table

Two gate-table rules that the M4 close-out taught, stated up front: **(a) every
fill/reassembly fixture is non-degenerate along every axis** (it varies along x, y
and z — a y-invariant fixture makes a y-split reassembly vacuous, every slab
byte-identical; the m4 disk fixture varies along both axes for exactly this
reason). **(b) `voxel.thermal_cell` is a value/semantics gate, not an assembly
gate**: both laminate directions' exact answers are invariant under any translation
of the layers, and a y-invariant laminate is invariant under wrong y-slicing — an
offset bug in `fill_local` is INVISIBLE to it. The offset teeth live entirely in
the fill-level memcmp gates; the physics gate proves the pipeline's values.

| ctest | what it pins |
|---|---|
| `voxel.read_binary` | a hand-authored BINARY uint16 fixture (3D, small, a known id pattern varying along all axes, non-palindromic ids): exact ids (full-array equality + histogram), voxel dims, spacing, scalar name |
| `voxel.read_ascii` | the SAME structure as ASCII (17-digit exact round-trips) → an identical `VoxelStructure` (the two parsers compared — the mirror rule); a second single-space/CRLF fixture pins the tokenizer |
| `voxel.merope_semantics` | the +1 trap (a file whose DIMENSIONS would have to be voxels is refused by the cross-check); the 2D z-rule (a `DIMENSIONS x y 1` file reads as `(x, y, 1)` voxels); `float` and `double` SCALARS read exactly; the refusals, each expect-thrown with the reason named: `CELL_DATA == 0` / non-positive voxel counts, truncated payload, over-long payload, unknown dtype token, `ORIGIN ≠ 0`, non-finite and non-positive SPACING; missing `LOOKUP_TABLE` refused, any table name accepted; an empty title line accepted |
| `voxel.phase_map` | `from_coeffs` line-index semantics (line i ↔ phase i); `from_json` pairs; duplicate/negative id and non-positive lambda refused; `at()` on an unmapped id THROWS |
| `voxel.fill_local` | np=1 full box == the global payload order (full-array memcmp); a y-split box pair reassembles to the global (the `m4.rank_invariance` pattern at id level, on a non-degenerate fixture); box ⊄ structure refused (each axis, both ends); the **unmapped-id refusal gated THROUGH `fill_local`** (the production path, D2 — negative control, with two positive controls bounding it: a box excluding the unmapped voxel fills, a covering map fills); a real-valued structure fills 1:1, non-physical values refused at the cause |
| `voxel.fill_local` | np=1 full box == the global payload order (full-array memcmp); a y-split box pair reassembles to the global (the `m4.rank_invariance` pattern at id level, on a non-degenerate fixture); box ⊄ structure refused; extents-vs-field disagreement refused; a real-valued structure fills 1:1 |
| `voxel.thermal_cell` | **the pipeline gate**: a Mérope-format file encoding the two-layer laminate (voxel-aligned, the `m4.laminate_2d` fixture values) + `Coeffs.txt` → `fill_local` → `ThermalCell` solve → **BOTH directions on the SAME pinned analytic values at the same 1e-8 margin**: series = the voxel harmonic mean, parallel = the arithmetic mean — with the NOISY-ITERATE discipline inherited from `m4.laminate_2d` (the parallel laminate's exact solution is `eps = E`; a clean start sits on the answer and passes vacuously — `test_m4_laminate_2d.cxx:29-33, 228-240`, `ThermalCell.h:174-185`). Plus a sphere/disk file → `lambda*` inside the HS bounds at the measured voxel fraction |
| `voxel.vtk_cross_read` | the REAL VTK legacy reader (`vtkStructuredPointsReader`, `/usr/bin/python3` + system VTK, outside the spack env — the `verify_vti.sh` precedent) reads our BINARY fixture: same dims, same scalar name, **the FULL id array compared** (not samples), reading the **cell data** (`GetCellData().GetScalars()` — legacy structured-points voxel data is CELL data; the `verify_vti.sh` precedent reads point data and must not be copied verbatim). The independent-reader check on fixtures AND reader; the fixtures' endianness oracle (D6) |
| `voxel.fill_local_mpi_{2,4}` | `LABELS mpi`: np=2/4, boxes per the single-axis convention, full-array reassembly memcmp vs np=1 (non-degenerate fixture) |

Margins: the laminate gate inherits `m4.laminate_2d`'s pre-registered 1e-8 (same
discrete answer, same solver); id/round-trip gates are exact (memcmp / integer
equality — no tolerance to justify); the HS-bound gate inherits
`m4.hs_bounds_2d`'s bounds-at-measured-fraction logic. No new tolerance is
introduced anywhere without a measured floor under it.

## 6. What M5 inherits

The same reader, the same `VoxelStructure`, plus: the `FIELD FieldData 1` vector
payload (§2.8 — orientations), and a `grain id → elasticity tensor` map (the tensor
analogue of `PhaseMap`, same refusal rule). Nothing in v1's API needs to change for
that; `fill_local`'s real-valued overload is the template for the tensor fill.
**The Python exposure (§10) extends the same way**: the bound `to_lambda` is the
template for a `to_tensors` once M5's map exists.

## 7. Open questions — review verdicts applied

1. **Home and namespace:** `include/alouette/io/voxel.h` is the right file;
   the namespace is `alouette::voxel` (one level — the flat-`alouette`
   convention of every io/ header, plus one discriminating level because
   `read_structure`/`fill_local` are too generic for the flat namespace).
2. **Dtype tolerance:** refused at v1 — and the premise corrected: MEROPÉ's
   `PhaseType` is `long`; the file dtype is the *printer's* `unsigned_short`;
   MEROPÉ's own reader accepts a different set and refuses float/double, so
   the writer's set is the only defensible pin (§2.4).
3. **Collective wrapper:** no — D1's reasons stand; the caller-side pattern is
   two lines; the real follow-up for big structures is MPI-IO subarray reads,
   a different design, not a Bcast.

## 8. Review record (v1 → v1.1)

Oracle review 2026-10-16, verdict *approve with changes*; every §2 claim was
independently re-derived from the MEROPÉ source before approval. Applied:

1. The payload-order derivation written down (§2.3) — the note's v1 stated the
   conclusion but not the permutation trace, and a fixer could not have
   reconstructed which loop variable was x.
2. `fill_local` signature fixed: extents derived from `out.shape3()` (not
   duplicated as arguments), guards mandated — `host(i,j,k)` is unchecked
   pointer arithmetic, so an unchecked disagreement is UB, not an exception;
   `size_t` index arithmetic mandated.
3. The laminate gate's offset-blindness caught and designed around (§5 rule b):
   the exact answer is translation- and y-slicing-invariant — the same
   "uniform-state test" pattern as the house's costliest bugs. Both directions
   + the noisy-iterate discipline now required; the `vtk_cross_read` full-array
   + cell-data fix; the unmapped-id refusal gated through `fill_local`.
4. Namespace corrected to `alouette::voxel`.
5. §7.2's false premise (`PhaseType`) corrected — the refusal argument is now
   grounded in the writer's dtype set, not a wrong fact.
6. The open refusals pinned (§2): degenerate counts, SPACING validity,
   over-long payload, LOOKUP_TABLE strictness, the example's `np ∤ Ny`.
7. `docs/README.md` registration + the stale AGENTS.md line added to the
   close-out checklist (§9).

## 9. Close-out checklist

- [x] `docs/README.md`: register this note as the authority for the voxel reader.
- [x] AGENTS.md: the stale "Microstructure input reads VTK legacy" line corrected
      (now true); tree/status/README updates.
- [x] `examples/12_thermal_cell` README: the structure path documented.
- [x] The house status line: the suite count grew by the fourteen new entries;
      the two-phase `run-ctest` default covers them (eight MPI-labelled).
- [x] §10's own close-out: DESIGN_M8_PYTHON.md gains the new-gate rows and a
      pointer here; AGENTS.md's M8 section and the examples-mirror exception
      ("every example has a Python mirror except 12_thermal_cell") are removed;
      `examples/README.md`'s mirror-exception note too.

## 11. Executed outcome (2026-10-16)

**Status: implemented, gated and bound.** All fourteen new ctest entries are green;
the full suite is 117/117 through the two-phase default (~330 s), zero warnings,
Doxygen clean.

The measured gates:

| gate | measured |
|---|---|
| `read_binary` / `read_ascii` | the full id array exact against the authored pattern (histogram included); the ASCII and BINARY parsers produce IDENTICAL structures on the same content; a single-space/CRLF fixture pins the tokenizer |
| `merope_semantics` | every refusal fires with the reason named (the +1 trap, the 2D z-rule, dtype set, CELL_DATA == 0, LOOKUP_TABLE, ORIGIN, SPACING, truncated AND over-long payloads) |
| `phase_map` / `fill_local` | the Coeffs line-index contract exact; box refusals per axis at both ends; the unmapped-id refusal fires INSIDE `fill_local` (out_of_range naming the id), bounded by two positive controls; the real path 1:1 with non-physical values refused |
| `fill_local_mpi_{2,4}` | per-rank slabs verify against direct global indexing; the y-split pair reassembles |
| `thermal_cell` | the WHOLE pipeline: file bytes → reader → Coeffs.txt → fill → solve → BOTH laminate directions on the same pinned values at the same 1e-8 (series = the harmonic mean, parallel = the arithmetic mean, noisy-iterate discipline); the disk inside the Wiener bracket at the measured voxel fraction |
| `vtk_cross_read` | the REAL `vtkStructuredPointsReader` (cell data) agrees with `read_structure` on the FULL array; the little-endian mis-authored twin reads back byte-swapped (ids 1 → 256) — the endianness oracle |
| `python_binding` | 76 checks green: shapes/dtypes, owned-copy semantics (mutating `ids` does not change `to_lambda`), the live `gradient` view (a write is read back), every refusal through the binding, and the laminate pipeline from Python on the same pinned values |
| `python_rank_invariance_{1,2,4}` | λ\* within 1e-12·scale of the np=1 anchor at np=2/4 under the plain-scheme fixed-schedule recipe — **the binding's slice proof** (D9) |
| `m4.anisotropic_monitor` | see the postscript below — the monitor fix's cover |

The review catches (each credited at its site):

1. **THE MONITOR BUG (the example fixer, with real Mérope spacing).** M4's η₁
   monitor built its residual from per-axis pixel-unit symbols — a divergence
   only at isotropic h. On an anisotropic grid it stalled at η ≈ 10⁻² AT the
   exact fixed point (physical divergence roundoff), burning the budget and
   reporting `converged = no` while λ\* stayed correct. Every m4 gate runs
   h = 1, which is exactly why it was latent. Fixed in
   `src/thermal/GreenOperator.cxx`: the residual symbols are the PHYSICAL
   backward symbols (bit-identical at h = 1, so no isotropic pin moved).
   Postscript in `docs/DESIGN_M4_HOMOGENIZATION.md` §10.
2. **The gate's laminate has no regression teeth (the anisotropic-gate fixer,
   an analytic proof).** At the laminate's fixed points the monitor residual
   degenerates (series: J_y = 0; parallel: J_y's spectrum lives on n_y = 0
   where both symbol forms vanish), so BOTH forms converge there — the gate as
   originally specified would have passed on the buggy code. The fixer added
   the disk fixture, whose fixed point carries currents in both directions:
   the old form stalls at η = 9.4e-2 / 4.8e-2 after 2000 iterations, the
   fixed form converges in 348 / ~145. The same "uniform-state test" pattern
   as the house's costliest bugs, caught before the gate shipped.
3. **The invariant formula gloss (the format-gates fixer).** §2.1's
   `Π(max(DIM_i − 1, 1))` was imprecise: the max applies to z alone;
   the precise invariant is `(DIM_x−1)·(DIM_y−1)·max(DIM_z−1, 1)`. Fixed
   in the note.
4. **The payload-length invariant gap (the impl fixer, reported).** A
   hand-built `VoxelStructure` with a payload shorter than its dims would be
   an out-of-bounds read in `fill_local` (UB, not a refusal). Closed in
   `require_box`: the invariant is checked before any write.
5. **The build caught what a vacuous syntax check missed (the pipeline gate).**
   Two compile errors survived the fixer's check because the single-occurrence
   `${CMD/old/new}` substitution silently checked the WRONG FILE (the
   first-occurrence trap the fill fixer had flagged): a Doxygen block closed
   early by the literal `out_*/` glob (the house's documented comment trap in
   a new costume), and a `const ThermalCell` fed to the noisy-iterate helper.
   Lesson recorded: the `${CMD//...}` all-occurrences form is the only safe
   recipe.
6. **The exception-class reconciliation (the two Python fixers, disagreeing
   correctly).** The note said ValueError for a bad axis; the binding used
   IndexError (the `set_field` field-index precedent). The binding was right;
   the gate and D12 were corrected to the precise mapping: value-shaped
   refusals → ValueError, index-shaped → IndexError, out_of_range from the
   core → IndexError naming the id.
7. **Stale-wording catches (the binding fixer):** the finalize/atexit
   messages and the module docstring still said "Solver/OutputSeries" while
   a live `ThermalCell` now counts — all updated.

Also recorded: the first format-gates dispatch failed silently (no file, no
report) and was relaunched clean; the cross-read script works both in a clean
shell and inside the spack env (the env-scrub mirrors `verify_vti.sh`); the
example's `--structure` path is byte-identical to the no-flag behaviour when
unused (three-way `cmp` against the committed binary).

**Postscript (2026-10-16, later the same day): validated against the REAL
writer.** Mérope was built from source on this box (commit `6aaaa00`; the
author's voro++ mirror as `modules/voro-plus-plus`; MKL via the system
packages with `MKL_ROOT_LIB`/`MKL_INCLUDE_DIRS`; **-O0** — g++ 13.3 ICEs on
the giant pybind11 `Interface.cxx` at `-O3`) and used to generate a real
64³ `Zone.vtk` (20 spheres of phase 1 in a phase-0 matrix, `VoxelRule.Center`,
the pure-phase rule). The D7 upgrade happened: the file is checked in as
`tests/reference/merope_zone64/` with its provenance README and generation
script, and `voxel.vtk_cross_read` gained a second case on it — the
hand-authored fixture proves the reader against the SPEC, the real file
proves it against the WRITER. Measured: Mérope's header bytes matched §2
exactly (`DIMENSIONS 65 65 65` — the +1 trap, real; the two-space ORIGIN;
`CELL_DATA 262144`; big-endian payload); the real VTK legacy reader and
`read_structure` agree on **all 262 144 voxels**; the sphere count 18 121 is
pinned as the file's identity; and the pipeline from Python
(`read_structure` → `from_coeffs` → `to_lambda` → `alouette.ThermalCell`)
converged on all three loads (η ≈ 9e-11, ~130 iterations) with
λ\* = diag(1.208, 1.218, 1.215) inside the Wiener bracket, near-isotropic as
the random-sphere RVE requires, symmetry 1.6e-13.

## 10. Amendment (v1.2, by user direction): the Python exposure

**Scope, set by the user on 2026-10-16:** the M8 module grows the voxel path —
`read_structure`, `PhaseMap`, the λ assembly, and `ThermalCell` itself — so
Python runs the end-to-end MEROPÉ → λ\* pipeline. This overturns D8's original
"no Python in the exit gate" clause and the M4 note's "the cell solver is not
bound": `examples/12_thermal_cell` gains its Python mirror, and the
every-example-has-a-mirror rule holds again with no exception. The binding layer
follows every M8 rule (docs/DESIGN_M8_PYTHON.md): pybind11 confined to
`src/python/`, the GIL held through every call, the strict `finalize()` honoured,
SPMD collectives, ONE array convention.

**Decisions:**

- **D9 — the array convention is THE M8 convention: `(Nz, Ny, Nx)` C-order.**
  `ids`/`values` return as arrays of that shape (the payload order IS that
  layout — §2.3 — so no transpose); `to_lambda` returns the owned GLOBAL array;
  `ThermalCell(grid, lam)` takes the SAME global array on every rank and slices
  its own slab internally (the `set_field` precedent, replicated-global). The
  slice derives the box from rank/size under the single-axis convention the m4
  gates pin (2D splits y, 3D splits z); the binding refuses `np` that does not
  divide the split extent LOUDLY, before construction (the m4 gates' own
  refusal), and a multi-axis decomposition is refused by `ThermalCell` itself.
  **The np>1 gate is the proof that this arithmetic matches the backend's actual
  decomposition** — a wrong slice is invisible at np=1 and must fail the
  pipeline at np=2/4, so the rank-invariance gate runs the FULL pipeline, not
  just the fill.
- **D10 — owned copies for structure data, live views for solver state.**
  `ids`/`values`/`to_lambda` return OWNED arrays (the deliberate opposite of
  `Solver.field()`'s live view: a file read is DATA, not state — mutating a
  returned array must not corrupt the structure, and the gate pins that).
  `gradient(axis)` returns a LIVE local-slab view with a base object keeping
  the cell alive (the `m8.binding_contract` zero-copy proof pattern): the
  noisy-iterate discipline must be reachable from Python, or the parallel
  laminate gate would pass vacuously there too.
- **D11 — the live-object counter counts `PyThermalCell`** (it holds
  Kokkos/MPI/FFT state; `finalize()` must refuse while it lives).
  `VoxelStructure` and `PhaseMap` are runtime-free data and are NOT counted —
  touchable after `finalize()`, like a gathered numpy array.
- **D12 — `set_applied_gradient(axis)` binds the v1 unit-load contract as an
  int axis.** The C++ 3-vector form accepts non-unit loads only to throw; the
  int refuses by construction. Enums are strings (the `scheme=` precedent):
  `kind="willot_fd"|"classical"`, `face_rule="harmonic"|"arithmetic"`;
  `lambda_ref=None` is the NaN midpoint default. Exception mapping, stated
  precisely: VALUE-shaped refusals (unknown enum strings, wrong array shapes,
  non-physical values, `np ∤ extent`) surface as ValueError; INDEX-shaped
  refusals (a bad axis, a bad field index) as IndexError — the
  `set_field`-index precedent; `std::out_of_range` from the C++ core maps to
  IndexError per the M8 rule (an unmapped id names the id).

**The API (bound surface):**

```python
s   = alouette.read_structure("Zone.vtk")
s.nx, s.ny, s.nz          # voxel dims
s.dx, s.dy, s.dz          # spacing
s.scalar_name, s.integral
s.ids                     # (Nz, Ny, Nx) uint16, owned   [integral structures]
s.values                  # (Nz, Ny, Nx) float64, owned [real structures]
pm  = alouette.PhaseMap.from_coeffs("Coeffs.txt")   # or .from_json(path)
pm.define(3, 15.0); pm.at(3); pm.covers(3); len(pm)
lam = s.to_lambda(pm)     # integral: through the map (unmapped id -> the M8-mapped
                          # exception for out_of_range, i.e. IndexError, naming the id)
lam = s.to_lambda()       # real: 1:1 (integral-without-map refused)
grid = alouette.Grid(nx=s.nx, ny=s.ny, nz=s.nz,
                     lx=s.nx*s.dx, ly=s.ny*s.dy, lz=s.nz*s.dz)
cell = alouette.ThermalCell(grid, lam, kind="willot_fd", face_rule="harmonic",
                            lambda_ref=None, use_anderson=True)
cell.set_applied_gradient(0)                 # E = e_x (v1: unit loads only)
ok   = cell.solve(max_iter=2000, eta_tol=1e-10)   # COLLECTIVE: every rank
cell.effective(i, j); cell.mean_current(i); cell.iterations(); cell.residual()
cell.gradient(axis)     # LIVE local-slab view (noisy ICs; keeps the cell alive)
```

**The gates (pre-registered):**

| ctest | what it pins |
|---|---|
| `voxel.python_binding` | np=1, the whole bound contract: shapes/dtypes of `ids`/`values`/`to_lambda`; OWNED-COPY semantics (mutating `ids` does not change `to_lambda`'s output); every refusal through the binding (integral-without-map, real-with-map, unmapped id, bad axis, bad `kind`/`face_rule` strings, `np ∤ Ny` when run under mpirun); the LAMINATE pipeline → the SAME pinned series/parallel values at the SAME 1e-8 margin, with the noisy-iterate discipline exercised FROM PYTHON; `solve()` called on every rank (SPMD); the live `gradient` view (a write is visible to the solve) |
| `voxel.python_rank_invariance_{1,2,4}` | the m4 recipe: PLAIN scheme (`use_anderson=False`), FIXED iteration count (`eta_tol=0`), the full pipeline per rank from the same structure; λ\* vs the np=1 anchor at the m4 `rank_invariance` tolerance (the `MPI_SUM` order is the one documented non-bit comparison); anchor/comparison FIXTURES wiring, `LABELS mpi` on the np>1 entries. **This gate is the binding's slice proof (D9)** |

Margins: inherited — the laminate's 1e-8 from `m4.laminate_2d`, the rank-invariance
λ\* tolerance from `m4.rank_invariance`. No new tolerance without a measured
floor. The Python laminate values must equal the C++ gate's values (both hit the
same analytic anchors; a divergence would be a binding transfer bug — the
`m8.serial_equivalence` logic, with the analytic anchor standing in for the C++
anchor binary).
