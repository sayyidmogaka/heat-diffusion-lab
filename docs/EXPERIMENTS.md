# Experiments: accuracy, heat balance, and computation

This is a protocol for future runs, not a results table. The starter's baseline and code-verification checks are documented separately in `../VERIFICATION.md`. Do not fill missing MPI/GPU measurements with estimates presented as observations.

## Record enough to reproduce a run

Save date, code revision, configuration/hash, initial condition, material field, units, n and h, final time, actual dt/steps, precision, process-grid shape, ranks/hosts/GPUs, thread affinity, compiler/library/runtime versions, and hardware. Save fields or selected snapshots alongside machine-readable metrics. The starter JSON already records a useful subset; extend it rather than keeping only screenshots.

For repeated timings record warmup policy, number of repetitions, minimum/median/spread, and outliers. Separate setup, time-loop computation, communication, encode/decode, controller decisions, global reductions, transfers, final gather, and file/plot I/O. Full end-to-end time and the stated time-loop scope are both useful. Record the maximum rank elapsed time for distributed execution; the fastest rank is not the application runtime.

## Verification before performance

Use the constant-material sine mode on `[0,1]^2`:

`T(x,y,t)=exp(-2*pi²*(k/C)*t)*sin(pi*x)*sin(pi*y)`.

Compare at the exact same final time. Report infinity error and discrete weighted L2 error. The starter's `dt~h²` mesh study should show combined second-order convergence for smooth data. Isolate temporal order later using a sufficiently fine fixed mesh or a semi-discrete eigenmode reference; do not call a coupled study a proof of both orders separately.

Add a heterogeneous manufactured solution by choosing `T*=exp(-t)*sin(pi*x)*sin(pi*y)` and deriving `s=C*T*_t-div(k*grad(T*))`. For smooth k this gives `s=(2*pi²*k-C)*T* - grad(k) dot grad(T*)`. Implement and verify the source and boundary data consistently. This manufactured forcing need not be nonnegative, so keep source-free positivity checks separate. [Manufactured-solutions reference](https://doi.org/10.2172/759450)

Test zero boundaries, zero-field invariance, source-free positivity and maximum principle under the CFL, and serial/MPI/GPU field agreement. Include uneven row partitions and tiny local stripes. Floating-point reduction/order effects require a stated tolerance; a decomposition emulator does not replace an MPI runtime test.

## Measure heat balance correctly

Use the mass/control-volume weights of the actual discretization. With zero Dirichlet boundaries the total heat normally decreases; require step heat change to match boundary heat loss plus source contribution. Interior face exchanges must cancel. Track weighted squared temperature separately because dissipation of that norm is not the same as physical heat conservation.

For compressed communication, log interface-flux mismatch. Independent received-state quantization can make two ranks use non-opposite fluxes even when each decoded value meets its tolerance. Compare a shared-flux or consistent-interface representation only after deriving its own perturbation model and accounting for its extra work/messages.

## Establish the benchmark ladder

1. NumPy serial FP64: correctness/reference, not the sole performance competitor.
2. Blocking MPI FP64: simple synchronized halo baseline.
3. Optimized nonblocking MPI FP64: separates overlap benefits from compression benefits.
4. FP32 halos with FP64 local arithmetic: a strong simple precision baseline.
5. Fixed absolute quantization and a pinned ZFP/SZ3 tolerance: verify realized errors and full message size.
6. Adaptive coefficient-blind allocation: tests whether coefficient awareness adds value.
7. Proposed coefficient-aware cumulative budgeting: same target tolerance and comparable tuning effort.
8. Consistent-interface variant: measure balance improvement and added cost.
9. Single-/multi-GPU variants when hardware exists, and later backward Euler with a competent multigrid solver.

Most entries are future work. Compare time to the same physical time **and accuracy**, not identical step counts across different integrators. Add a compiled stencil or PETSc/hypre reference before making general performance claims. Explicit diffusion's CFL cost can change which integrator is best as the grid is refined.

## Quantities that test the research hypotheses

Measure trajectory/final infinity and L2 differences from the same-grid uncompressed discrete solution; discretization error on independent refinement/reference tests; maximum-principle violations; heat-balance defect; realized halo reconstruction error; candidate theoretical bound and bound/observed-error ratio; payload, headers, metadata and message counts; encode/decode/control/reduction time; compute/communication/overlap; and total time to accuracy.

The candidate communication budget excludes discretization and roundoff unless separately analyzed. Finite-precision runs empirically below an exact-arithmetic bound are encouraging checks, not a full proof of floating-point certification. Repeated use of a pointwise codec guarantee needs propagation analysis.

Vary smooth and layered conductivity, contrast, pulse sharpness, integration duration, partition/interface alignment, message size, precision/tolerance, and process-grid shape. Include cases expected to lose: small halos, low bandwidth pressure, latency-dominated traffic, short jobs, and tight tolerances. A measured fallback to full precision can be a desirable controller outcome.

## Scaling and throughput

Define MLUPS as `(updated interior nodes * steps)/(elapsed seconds*1e6)`, with timing scope stated. It complements solution accuracy; higher MLUPS does not prove a more useful calculation.

For strong scaling fix global grid, material/initial data, time plan, final physical time, and error target while increasing ranks/GPUs. For weak scaling state whether the physical domain grows at fixed h or a fixed domain is refined. Refinement changes the explicit timestep restriction; distinguish fixed-step throughput from cost to a fixed physical time. Report actual network hosts, not only process count.

GPU timing needs warmup and synchronization. Report device-event and host-wall scope, setup/JIT, and transfers. A GPU-versus-NumPy speedup alone does not substantiate a general HPC claim: add an optimized compiled CPU/OpenMP or mature-solver baseline, align arithmetic precision, and compare the same PDE, final time, error target, and timing scope. Do not claim a new memory-bandwidth result from FLOPS alone; use profiler traffic/bandwidth evidence when available. CUDA-aware MPI does not automatically imply GPUDirect or overlap.

## Ablations and possible stopping decisions

Remove coefficient awareness, adaptive temporal allocation, conservative interface treatment, and codec sophistication one at a time. Tune baselines fairly. Count any global error-budget reduction and replay/fallback cost. Keep temporal blocking/stale halos out until the synchronous controller is understood; they change dependencies and error analysis.

If fixed FP32 dominates the adaptive controller, report it. If compression saves bytes but loses runtime, identify the break-even regime. If the bound is too pessimistic, investigate a sharper estimate or abandon the precision controller. If the related-work review already covers the exact method, pivot the question. These outcomes are research evidence, not failures to hide.
