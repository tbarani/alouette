# Exact equilibrium-seed measurement

Uniform lambda = 2.0, 32x32 grid, applied gradient E = e_x, explicit
lambda_ref = 2.0, Anderson off, solve(50, 1e-12). The uniform flux has
zero divergence, so the monitor eta is exactly 0 at the seed.

- B: iterations=[1] (all samples), converged=['1'], residual=['0'], effective_xx=['2'], wall median=0.220 s [0.160,0.250]
- C: iterations=[2] (all samples), converged=['1'], residual=['0'], effective_xx=['2'], wall median=0.230 s [0.200,0.350]

Baseline B accepts the exact seed at the seed monitor (it = 0, one
monitored iteration). Candidate C performs the intentional A01 first
projection and exits at it = 1 (two monitored iterations). The
returned state is the same: residual 0, effective_xx = 2. Wall is
process/FFT-setup dominated and is recorded, not used for a speed claim.
