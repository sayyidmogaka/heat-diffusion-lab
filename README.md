# HeatDiffusionLab

A CPU-first finite-difference project connecting the parabolic heat equation to distributed-memory MPI and CUDA. Build a verified baseline first, then investigate **coefficient-aware communication precision under a cumulative solution-error budget**.

This is a research direction, not a claim of a new algorithm or a completed PhD. Heat stencils, MPI/CUDA implementations, reduced-precision halos, and error-aware compression already have substantial prior art. The [research proposal](RESEARCH_PROPOSAL.md) identifies narrower hypotheses and how to test them.

## Run your first experiment in VS Code

Open the **HeatDiffusionLab folder** with File > Open Folder. Select `.venv\Scripts\python.exe` using Ctrl+Shift+P > Python: Select Interpreter. If the environment was prepared on this laptop, you can immediately choose **Terminal > Run Task > HeatLab: run CPU baseline**.

For a fresh environment, use the VS Code PowerShell terminal:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m heat_diffusion.run
```

Open `outputs/serial.png` to see heat spread from a localized warm spot. The same run saves temperature arrays (`.npz`) and configuration, timing, and diagnostics (`.json`). No activation script or change to PowerShell execution policy is needed.

Edit `configs/baseline.json` instead of source code for your first experiments. `n` counts all grid nodes including boundaries; `final_time` is physical simulation time in dimensionless units, not a number of steps. The solver calculates a stable time step and reaches that final time exactly up to floating-point arithmetic.

## Example outputs

These CPU examples compare the initial and final temperature fields using the same color scale.

### Uniform material

![Initial and final temperature in uniform material](outputs/serial.png)

[Run summary](outputs/serial.json) | [Temperature arrays](outputs/serial.npz)

### Heterogeneous material

![Initial and final temperature with varying conductivity](outputs/heterogeneous.png)

[Run summary](outputs/heterogeneous.json) | [Temperature arrays](outputs/heterogeneous.npz)

[Convergence-study results](outputs/convergence.json) record the sine-solution refinement check. The saved timings are single-run CPU diagnostics, as described in [VERIFICATION.md](VERIFICATION.md).

## Model and method

We solve `C*dT/dt = div(k*grad(T))` on `[0,1]^2`, with positive conductivity, positive constant heat capacity, no source, and temperature zero on every boundary. The initial warm spot is centred at `(0.25,0.5)`. A sine initial condition provides an exact continuum solution for uniform material.

The baseline uses **forward Euler in time and conservative flux-form centred finite differences in space**, with harmonic face conductivity. For constant `alpha=k/C`, the 2D square-grid stability restriction is `dt <= h*h/(4*alpha)`. Heterogeneous material uses the actual maximum row sum of the discrete operator. All backends use the same coefficients and time-step rule.

This explicit method makes local stencil dependencies and communication error easy to inspect. It is not presumed to be the fastest way to reach a given accuracy; implicit multigrid-based solvers are an important later comparison.

## What is implemented

- NumPy FP64 reference solver, spatial/time convergence study, physical-balance tests.
- Constant and smooth heterogeneous conductivity configurations.
- MPI source using `mpi4py`: uneven row stripes, ghost rows, blocking `Sendrecv`, global CFL reduction, one final gather, maximum-rank timing.
- CUDA source through a CuPy `RawKernel`: FP64 stencil, persistent device arrays, warmup, synchronized timings, separate setup/transfer accounting.
- A comparison command that checks matching configurations and final temperature fields.
- VS Code tasks for the CPU learning stages.

**Runtime validation is separate from source availability.** The CPU solver is checked on this laptop. MPI and CUDA entry points are provided for later validation; no OpenMPI runtime or NVIDIA GPU was available for this delivery. Emulated row-partition tests are not MPI execution. No compression, adaptive controller, nonblocking-overlap backend, CUDA-aware MPI, or multi-GPU implementation is claimed.

## Try the verified CPU exercises

```powershell
.\.venv\Scripts\python.exe -m heat_diffusion.run --config configs/heterogeneous.json --output outputs/heterogeneous
.\.venv\Scripts\python.exe -m heat_diffusion.run --config configs/verification.json --output outputs/verification
.\.venv\Scripts\python.exe -m heat_diffusion.convergence
.\.venv\Scripts\python.exe -m pytest -q
```

The convergence study halves grid spacing and lets the stable step scale as `h^2`. It checks combined convergence against the continuum sine solution. A separate test checks first-order Euler convergence against the exact semi-discrete solution.

## Parallel stages

For **OpenMPI**, use a suitable Linux or WSL environment and follow [platform setup](docs/PLATFORMS.md). The existing Windows interpreter and virtual environment cannot be reused as Linux executables. Example after setup:

```bash
mpiexec -n 4 .venv-linux/bin/python -m heat_diffusion.mpi_run --config configs/baseline.json --output outputs/mpi4
.venv-linux/bin/python -m heat_diffusion.run --config configs/baseline.json --output outputs/serial
.venv-linux/bin/python -m heat_diffusion.compare outputs/serial.npz outputs/mpi4.npz
```

Four ranks on one laptop validate decomposition; they do not establish multi-node scaling. Default 65×65 runs are numerical checks, not useful speedup benchmarks.

CUDA requires an actual compatible NVIDIA GPU plus driver and CuPy installation. The provided kernel is real CUDA source compiled by CuPy, rather than a CPU fallback. Follow the hardware-specific platform guide before running `python -m heat_diffusion.cuda_run`. Single-GPU CUDA and multi-node MPI are separate baselines; combining them needs additional work.

## Read in this order

1. [ROADMAP.md](ROADMAP.md): first-week exercises and later research milestones.
2. [RESEARCH_PROPOSAL.md](RESEARCH_PROPOSAL.md): question, prior art, mathematical assumptions, hypotheses, and limits.
3. [REFERENCES.md](REFERENCES.md): annotated papers, official code, courses, and videos.
4. [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md): verification and time-to-accuracy benchmarking.
5. [docs/PLATFORMS.md](docs/PLATFORMS.md): Windows, WSL/OpenMPI, CUDA, and hardware requirements.
6. [VERIFICATION.md](VERIFICATION.md): exact checks actually run, including untested backends.

`src/heat_diffusion/core.py` holds the physics and update. `partition.py` defines row ownership. `mpi_run.py` replaces serial iteration with explicit halo communication. `cuda_run.py` moves the same stencil to a GPU. Keep these baselines unchanged while developing a new research backend.

The project is separate from PorousGym. No dataset is necessary: analytical fields and manufactured solutions are the initial benchmarks. Add image-informed materials later with documented physical parameters and units. The CPU starter runs without external infrastructure. This repository includes optional parallel backends for later validation.

## Files that stay on your computer

Use `local/` for private working notes, downloaded papers, scratch files, or any
other files you do not want in GitHub. Everything inside that folder is ignored
by Git. The supplied `local/README.md` and `local/NOTES.md` are local-only too.

The `.gitignore` excludes virtual environments, caches, logs, credentials,
private keys, model checkpoints, raw datasets, and scratch benchmark results.
The example plots, JSON summaries, convergence results, and their two small
temperature-array files under `outputs/` are versioned with the project.
Keep reusable code, configuration templates, the roadmap, and reference links in
the normal project folders so they can be versioned. `.env.example` is allowed as
a template; it must contain placeholders rather than real credentials.

Ignore rules apply to untracked files. If a file was already committed, adding
it here does not remove it from Git or its history. Before a future commit, check
`git status --short`; use `git check-ignore -v path/to/file` to inspect a rule.
