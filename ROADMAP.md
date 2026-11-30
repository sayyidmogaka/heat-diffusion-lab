# HeatDiffusionLab: learn, verify, parallelize, investigate

The first week builds numerical confidence. The following months investigate a specific research question. Finishing the starter is not the same as demonstrating a new scientific contribution. Use [REFERENCES.md](REFERENCES.md) for annotated reading, [RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md) for the proposed question, and [docs/PLATFORMS.md](docs/PLATFORMS.md) before MPI/CUDA setup.

## What the starter contains

The Python package provides a NumPy serial forward-Euler solver, smooth variable conductivity, exact constant-coefficient sine verification, a coupled refinement study, row partitioning, optional blocking MPI source, and an optional single-GPU CUDA kernel through CuPy. Results are PNG, NPZ, and JSON. The MPI and CUDA backends are **provided but runtime-unverified on the CPU-only delivery machine**. The research controller, lossy halo exchange, nonblocking overlap, CUDA-aware MPI, and implicit solver are not implemented.

Default configuration: 65 nodes per direction including boundaries; `[0,1]^2`; zero boundary temperature; final time 0.01; k=C=1; CFL safety 0.9. The default pulse starts near `(0.25,0.5)`. Units are dimensionless. `configs/heterogeneous.json` adds smooth conductivity contrast; `configs/verification.json` selects the analytical sine initial condition.

## First week: approximately 20–30 focused hours

### Day 1 - See diffusion and trace the stencil

Read the README, run the serial VS Code task, and open the initial/final plot. Read `config.py`, then `core.local_fields`, `face_rates`, and `update_interior`. In your own words explain temperature, heat flux, conductivity, capacity, and why an initially concentrated pulse spreads while zero-temperature edges remove heat. Watch R1/V1 in the reference guide.

```powershell
.\.venv\Scripts\python.exe -m heat_diffusion.run --config configs/baseline.json
```

Exercise: copy the configuration, change final time, and predict the effect before running. Then double the conductivity and explain why the stable timestep shrinks. Do not remove the stability calculation to reduce runtime.

**Gate:** you can explain every term in `C*dT/dt=div(k*grad(T))`, identify the fixed boundaries, and distinguish the physical final time from the number of computational steps.

### Day 2 - Verify accuracy and stability

Run the sine-mode case and refinement study:

```powershell
.\.venv\Scripts\python.exe -m heat_diffusion.run --config configs/verification.json --output outputs/sine
.\.venv\Scripts\python.exe -m heat_diffusion.convergence
.\.venv\Scripts\python.exe -m pytest -q
```

Derive the constant-material restriction `dt<=h²/(4*alpha)` and connect it to the code's maximum stencil-row-sum condition. Read R2–R4. The 17/33/65-node study couples `dt~h²` to mesh spacing and should approach second-order combined error for the smooth sine case. It does not isolate forward Euler's first-order temporal error.

Exercise: write a short note separating truncation error, floating-point roundoff, and communication perturbation. Inspect minimum/maximum temperatures and heat in the JSON. Heat is not constant under the chosen boundary conditions.

**Gate:** the exact-solution comparison and core tests pass, and you can explain why a stable calculation can still be inaccurate.

### Day 3 - Understand domain decomposition without hardware claims

Read `partition.py` and the provided `mpi_run.py`. Draw four row stripes on paper; mark each rank's owned rows and two ghost rows. Work out an uneven partition of 63 interior rows across four ranks. Trace which temperature row is sent or received by each of the two `Sendrecv` calls.

Read the ENCCS halo lesson R5 and the platform guide. Decide later whether to use Linux/WSL or a cluster. The starter does not automatically enable WSL, install a Linux distribution, configure an MPI runtime, or change drivers.

Exercise: explain why each rank needs the same timestep and why a global maximum rate supplies it. Identify the single final `Gatherv`; there is no full-field gather in the time loop.

**Gate:** you can distinguish a process/rank, a node/host, and a GPU. If MPI is unavailable, record the stage as source inspection/partition emulation, not an MPI run.

### Day 4 - Run actual MPI when the platform is ready

Use a Linux virtual environment with an actual OpenMPI backend. Run one rank and then two, three, and four ranks with the same configuration. Start with the small sine case. Record `MPI.Get_library_version()` and compare saved NPZ fields with the serial baseline using the comparison entry point described in the README.

```bash
source .venv-linux/bin/activate
mpiexec -n 4 python -m heat_diffusion.mpi_run --config configs/verification.json --output outputs/mpi4
```

Test odd grid sizes and uneven partitions. Compare compatible saved runs with `python -m heat_diffusion.compare outputs/serial.npz outputs/mpi4.npz`; the comparison also checks configuration hashes and matching initial fields before applying numerical tolerances. Generate the two runs with the same configuration first. The row decomposition rejects more ranks than interior rows. The starter measures the maximum rank's synchronized time-loop duration and excludes the final gather/output; document that timing scope when comparing results.

**Gate:** actual MPI outputs agree with the serial reference within a stated floating-point tolerance. Until this run occurs, the MPI backend remains runtime-unverified. Laptop MPI validates local communication, not multi-node network scaling.

### Day 5 - Measure before optimizing

Run several grid sizes and repeat timings after warmup. Keep output/plotting outside the timed solve. Record hardware, rank affinity, package/runtime versions, precision, actual step counts, and the timing scope. Use [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

An optional extension converts blocking exchange to posted receives/sends: update halo-independent rows, wait for requests, then update boundary-adjacent rows. Read R6 and handle one-row/two-row subdomains explicitly. Nonblocking calls do not prove useful overlap. This extension is not already in the starter.

**Gate:** you have repeated timing distributions and correct output equivalence before reporting speedup. The 65×65 teaching grid is not a serious performance workload.

### Day 6 - Study the GPU path and its limits

Read `cuda_run.py`, identify old/new buffers, and map one CUDA thread to one grid node. The kernel uses FP64, the same face coefficients, fixed boundaries, warmup/JIT, and synchronization. Read R7–R9. On a supported NVIDIA machine, install an appropriate CuPy build and run the GPU case, comparing its field with CPU output.

```bash
python -m heat_diffusion.cuda_run --config configs/verification.json --output outputs/cuda
```

On the current CPU-only laptop, keep this as a source-reading exercise. CUDA performance cannot be inferred from CPU timings, and CuPy does not emulate a CUDA device. A first GPU comparison must include setup/transfers as well as steady-state compute. Multi-GPU CUDA-aware MPI is a separate future stage.

**Gate:** either real GPU agreement/timings are recorded, or the backend is explicitly pending hardware. No hypothetical speedup plot is substituted.

### Day 7 - Formulate the research experiment

Read the prior-art sources P1–P8. Write a one-page related-work comparison: what each paper changes, which errors it bounds, what communication it compresses, and how your proposed claim would differ. Select one simple absolute-error quantizer and design a serial partition emulator before changing the MPI implementation.

Derive the candidate cumulative halo-error recurrence in the proposal. Construct a two-cell interface example showing how independent decoded temperatures can violate equal/opposite fluxes. Specify the first falsifiable hypothesis and the error/heat-balance measurements needed.

**Gate:** you can state the research question without claiming that MPI/CUDA, compressed halos, or mixed precision is itself new. If the platform stages need more time, finish them before adding compression.

## Months 1–2 - Build strong numerical and systems baselines

Add heterogeneous manufactured solutions and source support; verify smooth-coefficient convergence separately from discontinuous-material cases. Add discrete boundary heat-balance accounting and an isolated temporal-order study. Validate blocking/nonblocking MPI across uneven partitions, then move to a 2D Cartesian process grid when row stripes become a scaling limitation.

Profile a competent CPU implementation; investigate a compiled stencil or established solver baseline rather than only optimizing Python expressions. With GPU access, validate the single-GPU code and memory-bandwidth hypothesis. Then add host-staged multi-GPU halos before CUDA-aware MPI, recording synchronization requirements. Establish actual multi-node access before designing a large scaling claim.

**Gate:** a reproducible uncompressed baseline at matched accuracy, with a documented timing and communication breakdown.

## Month 3 - Replicate and narrow

Reproduce a small relevant compressed-communication or fixed-precision result. Implement FP32 halos with FP64 local computation and a simple bounded quantizer; include realized codec errors and metadata bytes. Investigate a pinned ZFP/SZ3 version only after the simple experiment is trustworthy. Continue citation-chain review, especially the direct halo and recent safeguard/mixed-precision papers.

Formalize the claim precisely: material class, integrator, precision choices, bound assumptions, controller cost, and expected favorable regime. If prior work already covers the proposed algorithm, refine the question rather than claiming novelty through renaming.

**Gate:** a scoped gap argument reviewed by someone with numerical-analysis/HPC expertise, plus honest reproduction results.

## Months 4–5 - Develop and falsify the controller

Prove the exact-arithmetic communication perturbation result for the actual scheme, test bound tightness, and distinguish empirical finite-precision checks from a roundoff proof. Compare coefficient-aware and coefficient-blind allocation. Develop consistent-interface treatment only with its own error analysis and measured communication cost.

Run ablations across conductivity contrast, interface alignment, timestep count, message size, tolerance, and partition geometry. Include regimes where compression loses. Compare against tuned uncompressed overlap and backward Euler plus multigrid at equal physical time and accuracy; explicit Euler is not automatically the best overall method.

**Gate:** every claimed gain survives error, conservation, cost, and baseline controls.

## Month 6 and beyond - Review, reproduce, and communicate

Seek an independent numerical/code review, rerun key cases, publish machine-readable benchmark data and a clean reproduction guide, and decide whether the supported contribution warrants a paper or a different research direction. Three-to-six months is a planning horizon for exploration, not a promise of a PhD result. A rigorous negative result can identify a better question.
