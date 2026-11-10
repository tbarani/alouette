# P4 summary (2026-11-10)

Times in seconds; RSS in kB (max per rank). Deltas are candidate minus baseline, percent of the baseline median.

| row | B median (main) | C median (main) | delta main % | B pooled | C pooled | delta pooled % | spread C pooled % |
|---|---:|---:|---:|---:|---:|---:|---:|
| T1_cli_steps0 | 0.2200 | 0.2300 | +4.5 | 0.2200 | 0.2300 | +4.5 | 17.4 |
| T1_fft_roundtrip | 0.2000 | 0.2000 | +0.0 | 0.2000 | 0.2000 | +0.0 | 30.0 |
| W1a_tcv_np1 | 0.2100 | 0.1900 | -9.5 | 0.2100 | 0.1900 | -9.5 | 10.5 |
| W1a_tcv_np2 | 0.2100 | 0.2300 | +9.5 | 0.2100 | 0.2300 | +9.5 | 17.4 |
| W1b_iterate_curl | n/a | n/a | n/a | n/a | 0.2000 | n/a | 25.0 |
| W1b_iterate_mean | n/a | n/a | n/a | n/a | 0.2000 | n/a | 30.0 |
| W1c_np1 | 0.2400 | 0.2200 | -8.3 | 0.2400 | 0.2200 | -8.3 | 45.5 |
| W1c_np2 | 0.2400 | 0.2300 | -4.2 | 0.2400 | 0.2300 | -4.2 | 13.0 |
| W1c_np4 | 0.2600 | 0.2400 | -7.7 | 0.2600 | 0.2400 | -7.7 | 16.7 |
| W1d_lambda_nan_mpi | n/a | n/a | n/a | n/a | 0.2200 | n/a | 18.2 |
| W1d_mechanics_nan | n/a | n/a | n/a | n/a | 0.2300 | n/a | 13.0 |
| W1d_mechanics_property | n/a | n/a | n/a | n/a | 0.2100 | n/a | 14.3 |
| W1d_output_provider_throw | n/a | n/a | n/a | n/a | 0.2100 | n/a | 14.3 |
| W2a_m4_anderson | 0.6500 | 0.6500 | +0.0 | 0.6750 | 0.6800 | +0.7 | 26.5 |
| W2a_m4_contrast_1e4 | 0.5300 | 0.5300 | +0.0 | 0.5300 | 0.5300 | +0.0 | 5.7 |
| W2a_m4_laminate_2d | 2.2900 | 2.3200 | +1.3 | 2.2900 | 2.3200 | +1.3 | 3.9 |
| W2b_thermal_np1 | 0.8900 | 0.8500 | -4.5 | 0.8900 | 0.8500 | -4.5 | 11.8 |
| W2b_thermal_np2 | 0.6400 | 0.6500 | +1.6 | 0.6400 | 0.6500 | +1.6 | 4.6 |
| W2b_thermal_np4 | 0.5000 | 0.5600 | +12.0 | 0.5450 | 0.5500 | +0.9 | 34.5 |
| W3a_m5_bounds_contrast | 19.0100 | 19.2500 | +1.3 | 19.0100 | 19.2500 | +1.3 | 13.8 |
| W3a_m5_laminate_exact | 11.2800 | 11.7300 | +4.0 | 11.2800 | 11.7300 | +4.0 | 8.5 |
| W3a_m5_laminate_teeth | 4.0900 | 4.0700 | -0.5 | 4.0900 | 4.0700 | -0.5 | 8.6 |
| W3b_m5_iterate_guards | n/a | n/a | n/a | n/a | 0.1900 | n/a | 21.1 |
| W3b_m5_mean_stress_consistent | n/a | n/a | n/a | n/a | 0.2200 | n/a | 31.8 |
| W3c_mechanics_np1 | 1.3200 | 1.2900 | -2.3 | 1.3200 | 1.2900 | -2.3 | 14.7 |
| W3c_mechanics_np2 | 0.8300 | 0.8200 | -1.2 | 0.8300 | 0.8200 | -1.2 | 3.7 |
| W3c_mechanics_np4 | 0.6300 | 0.7100 | +12.7 | 0.6350 | 0.7150 | +12.6 | 25.2 |
| W4_pf256_np1 | 10.1500 | 10.1800 | +0.3 | 10.1500 | 10.1800 | +0.3 | 10.5 |
| W4_pf256_np2 | 6.2200 | 6.1700 | -0.8 | 6.2200 | 6.1700 | -0.8 | 11.7 |
| W4_pf256_np4 | 4.3700 | 4.5200 | +3.4 | 4.3700 | 4.5200 | +3.4 | 12.8 |
| W4b_c2c_np1_omp4 | 6.7800 | 6.8900 | +1.6 | 6.7800 | 6.8900 | +1.6 | 7.3 |
| W4b_r2c_np1_omp4 | 6.7400 | 6.7500 | +0.1 | 6.7400 | 6.7500 | +0.1 | 4.1 |
| W5a_checkpoint | 3.4300 | 3.6700 | +7.0 | 3.4250 | 3.6800 | +7.4 | 7.3 |
| W5b_np1_fresh | 0.3200 | 0.3000 | -6.3 | 0.3200 | 0.3000 | -6.3 | 3.3 |
| W5b_np1_none | 0.3000 | 0.3400 | +13.3 | 0.3050 | 0.3150 | +3.3 | 41.3 |
| W5b_np1_warm | 0.3000 | 0.3000 | +0.0 | 0.3000 | 0.3000 | +0.0 | 16.7 |
| W5b_np2_fresh | 0.2900 | 0.2900 | +0.0 | 0.2900 | 0.2900 | +0.0 | 27.6 |
| W5b_np2_none | 0.2800 | 0.2800 | +0.0 | 0.2800 | 0.2800 | +0.0 | 25.0 |
| W5b_np2_warm | 0.3000 | 0.2800 | -6.7 | 0.3000 | 0.2800 | -6.7 | 10.7 |
| W5b_np4_fresh | 0.3200 | 0.3700 | +15.6 | 0.3350 | 0.3650 | +9.0 | 27.4 |
| W5b_np4_none | 0.2800 | 0.3000 | +7.1 | 0.2800 | 0.3000 | +7.1 | 26.7 |
| W5b_np4_warm | 0.3200 | 0.3300 | +3.1 | 0.3200 | 0.3300 | +3.1 | 60.6 |

## r2c vs c2c with the measurement-only c2c CLI fix

The frozen tree's `--fft c2c` silently selects r2c (defect recorded in P4_REPORT.md). These rows use a /tmp instrument with only that one-line selection fix; the source tree is unchanged.

| workload | build | r2c wall s | c2c wall s | wall ratio (bar <=0.8) | r2c RSS kB | c2c RSS kB | RSS ratio (bar <=0.75) |
|---|---|---:|---:|---:|---:|---:|---:|
| W4b pf256 np1 OMP4 | B | 6.90 | 11.86 | 0.582 (PASS) | 29028 | 35496 | 0.818 (FAIL) |
| W4b pf256 np1 OMP4 | C | 7.00 | 11.79 | 0.594 (PASS) | 29048 | 35576 | 0.817 (FAIL) |
| bench_r2c 512^2 np1 OMP1 | B | 44.78 | 91.02 | 0.492 (PASS) | 55344 | 81432 | 0.680 (PASS) |
| bench_r2c 512^2 np4 OMP1 | B | 20.85 | 40.49 | 0.515 (PASS) | 30056 | 36300 | 0.828 (FAIL) |
| bench_r2c 512^2 np1 OMP1 | C | 45.09 | 95.72 | 0.471 (PASS) | 55144 | 81764 | 0.674 (PASS) |
| bench_r2c 512^2 np4 OMP1 | C | 20.56 | 41.20 | 0.499 (PASS) | 30208 | 36532 | 0.827 (FAIL) |
