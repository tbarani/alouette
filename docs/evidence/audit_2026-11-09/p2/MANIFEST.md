# P2 external-validation evidence manifest, 2026-11-10

Every file under `docs/evidence/audit_2026-11-09/p2/` is pinned by
sha256 below; MANIFEST.md excludes its own hash. The root
`docs/evidence/audit_2026-11-09/MANIFEST.md` remains orchestrator-owned
and was NOT edited. No guepier file, `deps.lock`, submodule or pin was
modified; no commit or push was made.

- Files pinned: 41
- Total bytes: 260006
- Revision pair: guepier `fc43998c74bd787f900a5397c716e386e49272f8` (clean)
  x alouette `3648270c9f61e2a8ed54347c4b500116802d2e4c` + postfix patch
  sha256 `9527ac37a988948131a3e61288031b72e05e84a9aea4c58f558406d13bedf623`.
- Candidate library sha256
  `b6cb3f93f4931a501c9395b296845b0ee18680050236f751ea960222be95942e`;
  pinned d6a8790 control `9a813da81391c25eb45784bb5aa637229f673770ca01f31640f45d0d577e8335`.
- Result: ABI/loader/one-runtime/rank/restart/config/pin claims PASS; exact
  scalar goldens FAIL at <=4.0e-16 relative; archived field payloads are
  byte-identical. See P2_REPORT.md and claim_map.md.

| Relative path | sha256 | bytes |
|---|---|---:|
| `P2_REPORT.md` | `a77dc4fb759f90706a368bd9f2ea7c83ca2b2cb69d7b293efa25e28f453927c5` | 11584 |
| `README.txt` | `ecc6fd3855a0d2c4c0702e7b9a7eafca6adcd6f319ae258b428a4b8d58bbcbef` | 7524 |
| `abi_header_diff.txt` | `87fec0866099d0db9ebef5c55fec298d0218d4a0b9d09bc00cea42cfdff09be9` | 8223 |
| `abi_header_raw_sha256.txt` | `62a20ba0c28b25c09a65d95ffe3b15d1887e7451002f5a2a0326327896e7bbd6` | 268 |
| `abi_preprocessed_equality.txt` | `e067f0bc04cc106e58f635ff08fd017dabe998e964bf2e9643ff0888a77f2f0d` | 204 |
| `build_alouette_candidate.log` | `33ba35e43cc67d58b75d7344878f360209ea7d6e5baffec8dd2eb7076c4e1486` | 4876 |
| `build_alouette_candidate_configure.log` | `6548873dd72f6c0977862b667a39d1f5ae14d33ea75050a71f305077e5f49e63` | 58766 |
| `build_alouette_pin_scratch.log` | `97309b34c668ef7843f365017f444d57466f502f420a3c2df1e8f5f4af17fd9b` | 4876 |
| `build_alouette_pin_scratch_configure.log` | `7f15bfdd4c6541e638fbc9431ea3e6ee6b8d44ff9d7ff3e048492e35a7ee01b6` | 52926 |
| `build_configs.txt` | `540650058872b3b3d372f6c4152891f80a4476c46e0e956e4b8a9754b68ee04f` | 2363 |
| `build_guepier_candidate.log` | `896022ed9ba0f528ddc029d139e4454005695aee364b6c2bf5dc36b105d2405b` | 828 |
| `build_guepier_candidate_configure.log` | `5a448b10ab5293d3680903017a7aaa9eac095804bcb5f455730939caaf7b0845` | 536 |
| `build_guepier_pin_scratch.log` | `b0b0c33495e89d759c7f7c4fae68bec6faf01ae9cd33604c981c12be3a05f825` | 828 |
| `build_guepier_pin_scratch_configure.log` | `25a7333d8ba83df98c07364601f2a217c2fa727de1b72e14997ecdc227dd7c4b` | 538 |
| `candidate_git_status.txt` | `ef6667cd975014c34f20ec10a87a1f72ec428e18b2f780bd207ceba187d16b14` | 606 |
| `candidate_identity.txt` | `9289f19c618648fd463807203f471e938f7fbb119153b137c8d9b2d565446915` | 3628 |
| `candidate_postfix.patch` | `9527ac37a988948131a3e61288031b72e05e84a9aea4c58f558406d13bedf623` | 28619 |
| `candidate_postfix.patch.sha256` | `7888eb8a200c8f8169f64137c831df70851c0eeec587d25d2d939d7b69412250` | 68 |
| `candidate_so_linkage.txt` | `e3e77fb508967f297ad8e24c84109a34dbd31f337633fdacaa8713ef54dfdd6b` | 2983 |
| `check_mpi_runtime_candidate.log` | `725f4b5ec1c1db5c7cdb179a3aeb22b8ed8c5876e78643ab91836a3dd1e97d7f` | 241 |
| `claim_map.json` | `f2cf8e47d8a1e34556b724777dda3c098d0944a6447aaefd44c7ef604593ea4d` | 7140 |
| `claim_map.md` | `f5b7a5c9e8948909ef701e5839efcd7b1ca2aea6a48f2604fd0ec0880e716091` | 4932 |
| `ctest_fast_candidate.log` | `cc3171ce9cc820e8f7f43a07c8a142395dd6e7e9ac9e8aa074517c5d14e60d4d` | 1899 |
| `ctest_parity_candidate.log` | `8fd6c40ca36b8e4f2654c289440ffe14e94da69c762bb5510f8149e5bb7ce1d4` | 3642 |
| `ctest_pin_scratch_one_point.log` | `29aaf48392e127ab3c0419d89aa96696836803f63a5caf1d7e41976c2a91b947` | 308 |
| `ctest_pinned_one_point.log` | `92f70bbee5cd23133a4cab226d1ae9f4291ed7b17a2704f21988c825f888d134` | 298 |
| `dryrun_candidate.log` | `ce470e6d3fbce2bf464427ea991ebd5703cc813b7d2824dc42e9bec422c942d8` | 10593 |
| `dryrun_candidate_2.log` | `ce470e6d3fbce2bf464427ea991ebd5703cc813b7d2824dc42e9bec422c942d8` | 10593 |
| `dryrun_pinned.log` | `4b775e8f361ed2d89c95353fbedf1dd2b88f43a64de86bcf8be3ebb0271a15a8` | 10587 |
| `dryrun_pinned_2.log` | `4b775e8f361ed2d89c95353fbedf1dd2b88f43a64de86bcf8be3ebb0271a15a8` | 10587 |
| `env_alouette_candidate.txt` | `5360840c379bec16a041768b689ba9a4a1d916492b5315ca41f5e672a35548ba` | 840 |
| `env_guepier_candidate.txt` | `40a0b3a7588c7a75f0a4caa9dfabacf66c1935e5a4dc54c1dd061fc7490b77f4` | 592 |
| `guepier_provenance.txt` | `00b062e964b3567b36d21bd8f5fdf8aae11157eae38cec29aa681602b3cc3380` | 880 |
| `guepier_version_candidate.log` | `68c73ad48d35ab7350f8d196bfe164124b9a063b3ed8aae5bcebc3aa348bdf25` | 1942 |
| `libalouette_core.so.sha256` | `4fab4548056180b5146672cb02b2e6d071367dae5781d0c6e9f8470689fd7c89` | 132 |
| `libalouette_pin_scratch.so.sha256` | `7abf4203d566089373c36e3fd869e88496a9bfcd90706fdc4f7606bbc3de2649` | 131 |
| `loaded_candidate_proof.txt` | `f47833cfd95ae634154b058476c545ec1b45b266e9f13fd47b692b95e33749fb` | 2268 |
| `one_point_drift.txt` | `86e9a453d0e17a160fca921cc8cce770063553aefc45306353ac6119514ee5eb` | 1257 |
| `parity_output_hash_check.txt` | `b8647c8d4a5ebcf638925287c55153ce1c55fc42831888482eb63be03b5308ae` | 764 |
| `quiet_machine_fast.txt` | `7bb2b32df478cf9e88cfee4d0c4914167b797d886dc85ef19b3bb40c41f97b02` | 68 |
| `quiet_machine_parity.txt` | `22794965170fb0a85757e0d215a1e84cd703e61d209da13449946d39c4434b78` | 68 |
