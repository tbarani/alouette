# Final post-fix validation evidence manifest, 2026-11-10

Every file under `docs/evidence/audit_2026-11-09/final_postfix/` is
pinned by sha256 below; MANIFEST.md excludes its own hash. The root
`docs/evidence/audit_2026-11-09/MANIFEST.md` is orchestrator-owned and
was NOT edited. No tracked source or audit document was changed by
this lane; no commit or push was made.

- Files pinned: 19
- Total bytes: 188479
- Source: `main` @ `3648270c9f61e2a8ed54347c4b500116802d2e4c`, `git diff HEAD`
  sha256 `9527ac37a988948131a3e61288031b72e05e84a9aea4c58f558406d13bedf623`.
- Default tree: 138 serial + 66 MPI = 204/204.
- MGIS tree: 146 serial + 70 MPI = 216/216.
- `check_docs.sh`: PASS; `git diff --check` clean; `git ls-files '*.cpp' '*.hpp'` empty.

| Relative path | sha256 | bytes |
|---|---|---:|
| `FINAL_REPORT.md` | `cfe7776f9e1246d61422a44b628d1657a939db267d750475098285016391f5dd` | 5053 |
| `README.txt` | `c5b25515db882c6a5f8e03164a5c2eb26529337ea109c7f289a53b1751c4c771` | 3306 |
| `build_default.log` | `1cd7f73bace8d184a640a77326dacac1cd5201674a60c15228b16f7d3b5437b9` | 4757 |
| `build_default_configure.log` | `1a5b73f9fd93e3b6ffc8e3077e9cbd1fac420d2c94aed731a224bd9d7c020880` | 57123 |
| `build_exits.txt` | `5d97ec2dd88276057ad0c61b99fffd222e40b32198d4f034a65dc0291e5c1c72` | 151 |
| `build_mgis.log` | `bc6bbe3083209a8b32fd07bd46a21be60e5739a9a5601e5eef348042cfa54466` | 5146 |
| `build_mgis_configure.log` | `148b3e92b1150b8ad6325cfb0dde640026d489206581b70acb744fbda546e251` | 58892 |
| `check_docs.log` | `27f3754b4f4d7df10534feda78c87c9f38eca9215d150cecf0883fc7dc1df8a7` | 39 |
| `check_docs_exit.txt` | `19f819d61697c8c7c8b02a1eaaf099d795a9d402ae08fcbbae37d5e7ecb1da80` | 18 |
| `ctest_default_exit.txt` | `55e4549ebda1bd6808a1e21b9fa5d4bc3104dfd7457a7129188cd7f9acab65e6` | 36 |
| `ctest_default_full.log` | `4e187123b899abc49731bdf41fef6b78e2646a4d9817fa9a5d0b8a9fdfaf3947` | 24186 |
| `ctest_mgis_exit.txt` | `334bfe60ee0594d3d96f1980f32ca706ce93ffc1d9baea631f73e7de22085bed` | 33 |
| `ctest_mgis_full.log` | `61c7c6895312108ab9dee66e3902240a192e1f0a6915cb979fee0e3f02e6ac13` | 25680 |
| `ctest_targeted_cli_default.log` | `e42c369dec7c354274aced436413ef06443412175a17fe8fc2682db2d719f373` | 363 |
| `ctest_targeted_exits.txt` | `9871bfb317c509df79d58f21649f0701ea011fab2c0b6e173f274b71ee8ddd58` | 91 |
| `ctest_targeted_mgis.log` | `87f9ed7120e9a39118bd82eee602256ba1c2c5d238ebbb86bb974dc9097c33d5` | 1149 |
| `git_checks.txt` | `a0c2a6c29c951caafc37dc6f8a213820c33207e18ddf4a2d925e393da2db0283` | 717 |
| `quiet_machine.txt` | `2059413cacdfb65a81d696cf04b9c9a99d0991b32482b8211cbe716b4ddf7341` | 78 |
| `source_identity.txt` | `79c969f332dedf3db275b9e5f8c6344fe0008847ed02ffe2f73b92feabe5953a` | 1661 |
