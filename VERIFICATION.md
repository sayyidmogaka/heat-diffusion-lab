# What was actually verified

Date: 27 November 2026. Platform: this Windows CPU laptop, Python 3.14.2, NumPy 2.4.1, Matplotlib 3.10.8, pytest 9.2.0. No accelerated or distributed performance results are claimed.

## Passed CPU checks

**15 pytest cases passed.** They cover the constant-coefficient CFL limit and final-time landing, exact discrete sine-mode Euler amplification, convergence against the continuum solution, isolated first-order temporal convergence against the semi-discrete sine solution, maximum-principle/boundary checks for three material contrasts, one-step heat balance including boundary flux, uneven row ownership, and configuration rejection.

The combined refinement study uses 17, 33, and 65 nodes per direction. Measured maximum errors against the continuum sine solution were approximately 8.1847e-4, 2.1796e-4, and 5.4881e-5. The last two refinement orders were **1.909 and 1.990**. Because stable `dt` scales with `h^2`, this checks combined spatial/time refinement; it is not evidence of second-order temporal integration. Forward Euler is first order in time.

The row-stripe test emulates three decomposed pieces within one NumPy process and reproduces the serial update. It checks indexing/coefficient consistency, **not actual MPI communication or distributed execution**.

The default CPU Gaussian example completed 183 stable time steps on a 65×65 node grid and saved labelled PNG, NPZ, and JSON files. The heterogeneous configuration also ran. The comparison CLI passed its same-file sanity check. Such checks establish executable behavior; backend agreement still requires running actual MPI/CUDA candidates.

Python source compilation and help entry points were checked, including the optional backend modules. Parsing a Python file or printing help does not compile or validate its embedded CUDA kernel.

## Not verified here

- Actual OpenMPI execution, rank communication, deadlock freedom, and multi-node scaling.
- CUDA compilation, device output accuracy, memory behavior, or GPU speedup.
- CUDA-aware MPI, GPUDirect, nonblocking communication overlap, or multi-GPU execution.
- Lossy halo compression, the adaptive controller, or a finite-precision error certificate.
- Novelty or publishability. The research documents identify overlap and testable hypotheses.

MPI/CUDA source is supplied for staged validation on suitable hardware. A CPU-vs-GPU comparison must use equivalent physics/precision and a credible optimized CPU baseline; NumPy alone does not establish a hardware efficiency claim.

## Prepared environment

The local `.venv` is created with `--system-site-packages` to reuse this laptop's existing NumPy/Matplotlib instead of downloading duplicate scientific packages. pytest and the editable project are installed in the project environment. Global packages are not modified. On another machine, create a new isolated `.venv` as described in the README; virtual environments cannot be moved between Windows and Linux and are excluded from Git and the downloadable archive.

The timing fields in example JSON are single-run diagnostics. They were not collected under controlled benchmarking conditions; do not use them as a speedup result. Follow `docs/EXPERIMENTS.md` before making performance claims.
