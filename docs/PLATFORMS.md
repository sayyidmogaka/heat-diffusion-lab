# Platforms: what runs where

Checked 27 November 2026. This guide separates available source code from demonstrated execution. The delivery machine is a CPU-only Windows laptop. Read `../VERIFICATION.md` for exact observed checks; no GPU or multi-node results are implied.

## Native Windows: begin with NumPy

Open the HeatDiffusionLab folder in VS Code, select its `.venv` interpreter, and use the supplied serial/convergence/test tasks. Direct interpreter commands avoid changing PowerShell's execution policy:

```powershell
.\.venv\Scripts\python.exe -m heat_diffusion.run
.\.venv\Scripts\python.exe -m heat_diffusion.convergence
.\.venv\Scripts\python.exe -m pytest -q
```

The core requires Python, NumPy, and Matplotlib. pytest is a development extra. The optional MPI and CUDA files are not necessary to run the first heat-transfer example. Do not install every toolchain before you understand the serial update.

## OpenMPI: use Linux, a cluster, or a configured WSL environment

OpenMPI removed native Microsoft Windows support before version 1.8. Native mpi4py Windows wheels use Intel MPI or Microsoft MPI; those can run MPI programs but are not OpenMPI. For the requested OpenMPI study, use Linux/WSL or an appropriate cluster environment and record the actual library. [Supported systems](https://docs.open-mpi.org/en/main/installing-open-mpi/supported-systems.html), [mpi4py installation](https://mpi4py.readthedocs.io/en/stable/install.html)

The presence of `wsl.exe` does not establish an installed Linux distribution. This starter does not enable WSL, install a distribution, or alter system settings. If you choose WSL later, use current Microsoft/Linux setup instructions and open the project with VS Code's WSL workflow. Use a **separate Linux virtual environment named `.venv-linux`**, not the existing Windows `.venv`; paths and binaries are different. The supplied VS Code tasks target the Windows interpreter. Run the commands below in a Linux terminal, or deliberately adapt tasks for that platform later.

A current convenience route documented by mpi4py for supported Linux environments is:

```bash
python3 -m venv .venv-linux
source .venv-linux/bin/activate
python -m pip install -e ".[dev]"
python -m pip install mpi4py openmpi
python -c "from mpi4py import MPI; print(MPI.Get_library_version())"
mpiexec -n 1 python -m heat_diffusion.mpi_run --output outputs/mpi1
mpiexec -n 4 python -m heat_diffusion.mpi_run --output outputs/mpi4
```

Activation puts the environment's Python and wheel-provided MPI launcher on PATH. In a fresh terminal, activate again before using these commands; alternatively use both `.venv-linux/bin/mpiexec` and `.venv-linux/bin/python` explicitly for this wheel-based installation. Treat the route as documented guidance, not a guarantee for every architecture or cluster. A managed cluster should normally use its provided MPI modules and build-compatible mpi4py. Some convenience MPI wheels lack GPU-awareness and are not a substitute for a tuned production MPI build. Do not mix a launcher's MPI with a different MPI library loaded by Python. [mpi4py installation](https://mpi4py.readthedocs.io/en/stable/install.html)

The starter MPI code partitions interior rows, includes one ghost row on each side, computes a global stable time plan, performs two blocking `Sendrecv` operations per step, and gathers the final field once with `Gatherv`. A five-point stencil needs face neighbours for one explicit step. More ranks than interior rows are rejected. Uneven row counts are supported by the partition logic, but actual MPI execution still requires validation.

Multiple ranks on one laptop test message matching and decomposition. **They do not measure inter-node network scaling.** Record ranks, hosts, threads, affinity, and runtime independently. Avoid accidental oversubscription. Run with a grid large enough to amortize process/message overhead before expecting a local speedup.

## CUDA: actual NVIDIA hardware is required

`cuda_run.py` contains a real CUDA C kernel launched with CuPy RawKernel; it is not a CPU fallback or emulator. A supported NVIDIA GPU, compatible driver, and suitable CuPy/CUDA installation are required. Choose the package for the actual toolkit/driver environment using current CuPy guidance rather than installing multiple conflicting CUDA builds. [RawKernel API](https://docs.cupy.dev/en/stable/reference/generated/cupy.RawKernel.html), [CuPy installation](https://docs.cupy.dev/en/stable/install.html)

Under WSL, use WSL2 and follow the current NVIDIA hardware/driver/toolkit support matrix. WSL1 does not support CUDA acceleration. The Windows NVIDIA driver supplies the WSL interface; do not install a Linux NVIDIA display driver inside WSL. Older hardware can require an older compatible toolkit, so “NVIDIA GPU” alone is not enough to promise support for the newest CUDA release. [CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/)

When ready on a GPU machine:

```bash
python -m heat_diffusion.cuda_run --config configs/verification.json --output outputs/cuda
```

First compare the output field with the CPU sine case. Record device model, compute capability, driver/toolkit/CuPy versions, precision, and timing scope. The starter warms the JIT kernel and synchronizes completion. It reports setup, timed computation, device-event time, and output-transfer cost separately. Fast kernel time does not erase context/JIT/transfer cost for a short job. [CuPy timing](https://docs.cupy.dev/en/stable/user_guide/performance.html)

## CUDA-aware MPI is a later backend

A single-GPU kernel plus a CPU MPI program does not automatically create a multi-GPU solver. Start with an explicit host-staged halo implementation to expose ownership and ordering. Then test a correctly built CUDA-aware MPI stack, commonly with suitable UCX/CUDA support. Ensure kernels finish producing send data before MPI reads them, and receives finish before a boundary update consumes them. [OpenMPI CUDA support](https://docs.open-mpi.org/en/main/tuning-apps/accelerators/cuda.html)

CUDA-awareness, GPUDirect transfer, and computation/communication overlap are distinct capabilities. Noncontiguous device packing and small messages can dominate. Read the actual runtime's versioned capabilities; do not infer them from an import succeeding. NVIDIA's existing multi-GPU Jacobi examples are useful advanced baselines and evidence that the general architecture is established. [NVIDIA examples](https://github.com/NVIDIA/multi-gpu-programming-models)

## Keep the validation record explicit

For each platform mark numerical accuracy, backend agreement, actual MPI launch, same-node scaling, multi-node scaling, single-GPU CUDA, and multi-GPU communication separately as passed, failed, or pending. A source file, a hardware-free inspection, or a modeled speedup is not an executed backend result. No paid cloud or cluster job is launched by this starter.
