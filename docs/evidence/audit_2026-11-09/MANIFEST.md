# Evidence manifest: 2026-11-09 audit coverage work

Created 2026-11-10. These log copies are the durable, repo-local form of the
volatile `/tmp/opencode` logs referenced during the work. Hashes pin the copies.

| File | Original volatile path | sha256 | Recorded result |
|---|---|---|---|
| `ctest_p6_default_postfix.log` | `/tmp/opencode/ctest_p6.log` | `7e605abc80b99705f05b3211fd5a9802f8709de7a84ead3ec11ec18251a32e4b` | post-A01-A12 default tree: 138 serial + 65 MPI = 203/203 |
| `ctest_mgis_p6_postfix.log` | `/tmp/opencode/ctest_mgis_p6.log` | `421ea60145d876b858bd9e9383496bd96048139d96c1187049e4633957c427f5` | post-A01-A12 MGIS tree: 144 serial + 65 MPI = 209/209 |
| `final_default_2026-11-10.log` | `/tmp/opencode/final_default.log` | `85463378dbb3bab1a467fd40b9e58000839ced1cfe06f3acedf8fad71ec2d170` | final current working tree, default: 138 serial + 65 MPI = 203/203, 526.23 s + 309.65 s |
| `final_mgis_2026-11-10.log` | `/tmp/opencode/final_mgis.log` | `3d4179dd93894dc61378a8f2fab27cc37904ef04bf2d9b5086fcbaaf7e0cbfd0` | final current working tree, MGIS: 146 serial + 69 MPI = 215/215, 561.64 s + 313.20 s |

The two `*_p6_*` logs predate the six P1 `mgis.collective_failure_*` entries;
the two `final_*` logs include them. `docs/AUDIT_2026-11-09_RESOLUTION.md`
records the interpretation and the remaining limits.

Chronology correction from follow-up verification: the `final_*` logs predate
the final nonzero-z P1 test adjustment. Their table descriptions of "final
current working tree" refer to the earlier run state, not the latest source.
The later targeted rebuild/run passed 6/6 with both 3D cases reporting `k=1`.

## P4 preliminary performance logs (2026-11-10)

Baseline `8903118` versus the current working tree, six ctest entries
(`fft.roundtrip`, `test_checkpoint`, `m4.laminate_2d`, `m4.anderson`,
`m5.laminate_exact`, `m5.laminate_teeth`), five passing runs each,
`OMP_NUM_THREADS=1`.

| File | sha256 | Total | Result |
|---|---|---|---|
| `p4_baseline_8903118.log` | `5b2a06bed6b818861163b430ff032323117054dabbe4e339f280b27cf486a779` | 186.10 s | 6/6 passed |
| `p4_current_2026-11-10.log` | `d43890d85fe2ac936b48f082805b1e9861b6a688b0c39e236c14996e23da3772` | 186.21 s | 6/6 passed |

Median seconds per entry, baseline to current: `fft.roundtrip` 0.370 to 0.490,
`test_checkpoint` 6.930 to 7.730, `m4.laminate_2d` 3.880 to 3.880,
`m4.anderson` 1.450 to 1.170, `m5.laminate_exact` 18.340 to 17.360,
`m5.laminate_teeth` 6.460 to 6.370. Totals differ by 0.06 percent, but
`test_checkpoint` moved +11.5 percent in median, above the 10 percent triage
trigger, with non-overlapping min/max ranges in this small sample. FFT roundtrip
also exceeds the trigger, +32.4%. Anderson's ranges do not overlap either,
though its timing improves. These observations do not establish their causes.
The A09 temporary-file/rename path is a hypothesis for checkpoint cost.

This subset does not close P4 against the coverage plan §8. The full workload
and rank/thread matrix, alternating-run protocol and resource/I/O measurements
remain to be established. Preserve these samples as preliminary evidence; see
the audit's dated follow-up verification for the next steps and exit criteria.

## Execution lanes, 2026-11-10 (later)

The preliminary P4 logs above are superseded for P4 closure by the full campaign
manifest `p4/MANIFEST.md` (sha256
`2a4270a0b15e0196c45b067c22ea075f7f60543ee19722dd027abec3dbe8ecdf`).
P2 external guepier evidence is indexed by `p2/MANIFEST.md` (sha256
`b8aab00233c78f8c19d523bd1471b92b7350cd8e8712edc5569510cda4b9e343`).
The first full-suite logs at the post-fix source state (including
`cli.fft_selection` and the two CLI fixes) are indexed by
`final_postfix/MANIFEST.md` (sha256
`52169490c9fddb410009244f509b1d026326119ab844db5ff57273730fe74905`);
they supersede the `final_*` logs above for current-state claims: 204/204
default and 216/216 MGIS. The oracle-review addendum is indexed by
`review_addendum/MANIFEST.md` (sha256
`7c94cf9054089ecc02f95622fd75af55a354819d5e68d1608c7ba861ec07a651`); it
supplements, and does not replace, the `p4/` and `p2/` reports. Precedence: the
execution updates in `docs/AUDIT_2026-11-09.md` and
`docs/AUDIT_2026-11-09_RESOLUTION.md` supersede the older interpretations in
`p4/P4_REPORT.md` (guard attribution, np=4 RSS labelling, fixed-work wording) and
`p2/P2_REPORT.md` (field-equality scope); the original reports and their hashes
are preserved unchanged as primary evidence.
