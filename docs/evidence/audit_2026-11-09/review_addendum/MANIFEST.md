# Review-addendum evidence manifest, 2026-11-10

Every file under `docs/evidence/audit_2026-11-09/review_addendum/`
is pinned by sha256 below; MANIFEST.md excludes its own hash. This
addendum supplements, and does not modify, the P4/P1/final-postfix
evidence. No tracked source or audit document was edited by this
lane; no commit or push was made.

- Files pinned: 48
- Total bytes: 42447
- Source state: HEAD `3648270c9f61e2a8ed54347c4b500116802d2e4c`.
  The final-validation diff hash was `9527ac37...`; at this addendum's
  close the whole-tree `git diff HEAD` hash is
  `53f79b3c00ddd2668f6316285b458ab0dfc598b5936f3328089e9490f5f8f62f`
  because AGENTS.md/audit docs were updated afterwards. The measured
  source is unchanged: `src/cli/main.cxx` `354a4f57...`,
  `src/cli/fission_gas_run.cxx` `29de2e38...`, `ThermalCell.cxx`
  `b1c332e7...`; the thermal tree is identical to the P4 snapshot.
- Equilibrium seed: B 1 iteration, C 2 iterations; both converged,
  residual 0, effective_xx=2.
- Hang control: baseline exit 124 / 0 mean lines; fixed exit 0 / 5 mean lines.
- W5a: 12 baseline vs 13 candidate workers; W5b is the controlled I/O evidence.

| Relative path | sha256 | bytes |
|---|---|---:|
| `README.txt` | `f8b130920e42eb0a1dbab122e5ba59e715221213ee27210302e5388a7315a222` | 5105 |
| `REVIEW_ADDENDUM.md` | `10e4c34cb2c1879b14091c0e670c5596afd9edef357446df8cdfd289b4049549` | 6607 |
| `checkpoint_workload_note.md` | `4d7831ae947f5fa084d8c5829613dfbfa0fd8f1e60af4cc1d13b948fa1a55dd6` | 3075 |
| `equilibrium_seed/binaries.sha256` | `b04051fe64a3b402a104b99fb14cc18b535f311e41e01cefbf53c01e15c3b4e1` | 238 |
| `equilibrium_seed/compile_flags_B.txt` | `a64770d6a0d6e5b63e98f8328b9ba35568961cf56d9fe415974ef5b646b97b4e` | 859 |
| `equilibrium_seed/compile_flags_C.txt` | `b6492b519d7deb980bf1f64ce3f73246e88869ccf3087ac12a53e5cf881e32df` | 829 |
| `equilibrium_seed/equilibrium_seed_driver.cxx` | `ef55ec945202be725dd7f8820f4f02294761f05f4fe2e5bcc78e9bf50abd10da` | 1777 |
| `equilibrium_seed/equilibrium_seed_summary.md` | `c3b8d7305b27152e86f2fa0bc41b832ac4a38b85fb8e95933aeacb529607d617` | 824 |
| `equilibrium_seed/link_B.sh` | `8b20854466683b5c4df2295b17372530f462be15ca62b7f4c2725e85417bef92` | 2198 |
| `equilibrium_seed/link_C.sh` | `ff35a27808aeefb0b081e0a8557c49ff27f30dec2d064610032725e381b795cf` | 2198 |
| `equilibrium_seed/logs/B_s0.log` | `633e1348f06e2d651bb0855b04e2d6483b7f1d2fb199ba54cd7a96c3627b87f5` | 345 |
| `equilibrium_seed/logs/B_s1.log` | `633e1348f06e2d651bb0855b04e2d6483b7f1d2fb199ba54cd7a96c3627b87f5` | 345 |
| `equilibrium_seed/logs/B_s2.log` | `633e1348f06e2d651bb0855b04e2d6483b7f1d2fb199ba54cd7a96c3627b87f5` | 345 |
| `equilibrium_seed/logs/B_s3.log` | `633e1348f06e2d651bb0855b04e2d6483b7f1d2fb199ba54cd7a96c3627b87f5` | 345 |
| `equilibrium_seed/logs/B_s4.log` | `633e1348f06e2d651bb0855b04e2d6483b7f1d2fb199ba54cd7a96c3627b87f5` | 345 |
| `equilibrium_seed/logs/B_s5.log` | `633e1348f06e2d651bb0855b04e2d6483b7f1d2fb199ba54cd7a96c3627b87f5` | 345 |
| `equilibrium_seed/logs/C_s0.log` | `7e394c3fc579e4d8b0f212c23a2199d99903cf81bf2796dfba24ddd44b232b24` | 345 |
| `equilibrium_seed/logs/C_s1.log` | `7e394c3fc579e4d8b0f212c23a2199d99903cf81bf2796dfba24ddd44b232b24` | 345 |
| `equilibrium_seed/logs/C_s2.log` | `7e394c3fc579e4d8b0f212c23a2199d99903cf81bf2796dfba24ddd44b232b24` | 345 |
| `equilibrium_seed/logs/C_s3.log` | `7e394c3fc579e4d8b0f212c23a2199d99903cf81bf2796dfba24ddd44b232b24` | 345 |
| `equilibrium_seed/logs/C_s4.log` | `7e394c3fc579e4d8b0f212c23a2199d99903cf81bf2796dfba24ddd44b232b24` | 345 |
| `equilibrium_seed/logs/C_s5.log` | `7e394c3fc579e4d8b0f212c23a2199d99903cf81bf2796dfba24ddd44b232b24` | 345 |
| `equilibrium_seed/samples.csv` | `102f74c69a69b819f831d4ad7935820e22275a2494955ae24a8d6ab95e8e9341` | 331 |
| `equilibrium_seed/source_identity_check.txt` | `befcbf29960e91f9d7a5b103485fef232ea150b925e03a0a524e86e1dd099365` | 610 |
| `equilibrium_seed/time/B_s0.time` | `f2e7b235955ae424172c960a87e38a9367afe928fb3d4f94d6cb29726a6f92ed` | 769 |
| `equilibrium_seed/time/B_s1.time` | `64a7b71535db118a7ed499d099038a27fe501a4f0a2859e1066bbc798173e258` | 769 |
| `equilibrium_seed/time/B_s2.time` | `49019a715796a3c32efb5835693496d8b188dffefdb38fb373bc5215684ed496` | 769 |
| `equilibrium_seed/time/B_s3.time` | `d482ce4d1114db210b7f630bb6c1fb183db49629803596e69a98d903fd633e0b` | 769 |
| `equilibrium_seed/time/B_s4.time` | `94fcfd0185a4a57da0a81c5037bf68c78b043bf8804827fbe09aaa2c52f7cbc9` | 769 |
| `equilibrium_seed/time/B_s5.time` | `150463df566a7496d903c06e5819aca756411cec677fe713c317df1dcbf14f1e` | 769 |
| `equilibrium_seed/time/C_s0.time` | `efb6d828376b89fadf3a1172c349d70614abe03772aa078aff790e3ee85efae3` | 769 |
| `equilibrium_seed/time/C_s1.time` | `85a61f3c550b1ec6a5c8f4ef29e2aa09ae148730f0eb703880240fcbc34f99c6` | 769 |
| `equilibrium_seed/time/C_s2.time` | `a1fcdb130e148e51528487278ebf542ef6b349fa4b4816564e57093c531c9ffa` | 769 |
| `equilibrium_seed/time/C_s3.time` | `74a705b23f430228fc3417e7371ac1a1006fa72159c4b8b584c54571653942cc` | 769 |
| `equilibrium_seed/time/C_s4.time` | `4828300f282fe788f3b1397119793c6c737632a382446579a6a543e44742b739` | 769 |
| `equilibrium_seed/time/C_s5.time` | `7876f4a0e7e9bb4ba068d72e91c64fcaaa37e2b4c8d8225039cb74d5b795819b` | 769 |
| `hang_negative_control/baseline_np2.log` | `cedd04927ea4d850ce1b2505c2665bb17c7f9b12aabb96ccfca658774a8036ff` | 894 |
| `hang_negative_control/c2c_pre_fix_ceiling_line.txt` | `3da23c1f80d064d63fd3fd17cd32e118c806492d08ce87bfbbc5b24c2eeee3e5` | 240 |
| `hang_negative_control/c2c_pre_fix_negative_control.log` | `16787bc4141af34831c60e9783bfadd5f0660b30bbff6abc676201556de10cef` | 776 |
| `hang_negative_control/c2c_pre_fix_ok_lines.txt` | `917df3320d778ddbaa5c5c7742bc4046bf803c36ed2b050f30844ed206783469` | 3 |
| `hang_negative_control/exit_codes.txt` | `54e088afb54355f45abe49e2a7cc4f0890dfc32d4e574213a1c575a7abc2e27d` | 203 |
| `hang_negative_control/fg_4x8.json` | `a5739d6f9dad005eb3077c4b4b2c33d7fa1186cc72cb07f540f48fb73b45b121` | 742 |
| `hang_negative_control/fg_4x8.json.sha256` | `7fe2797c1096b58be3838e7c3abf8b073fe30f32b31d4b02af7592db747176a2` | 147 |
| `hang_negative_control/fixed_np2.log` | `91146e396e9a1ae0f9bc469b49c7b93b7ef42b7ab7966362011a5b9857f406ed` | 1159 |
| `hang_negative_control/out_baseline/fft_disc.pvd` | `22418d4bcc15ce43c5fc73aa60dc2311f7d122a0c03b1e01114c8e942c94dc94` | 132 |
| `hang_negative_control/out_fixed/fft_disc.pvd` | `22418d4bcc15ce43c5fc73aa60dc2311f7d122a0c03b1e01114c8e942c94dc94` | 132 |
| `hang_negative_control/ps_after_baseline.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | 0 |
| `hang_negative_control/ps_after_fixed.txt` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | 0 |
