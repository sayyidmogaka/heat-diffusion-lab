# HeatDiffusionLab references and reading order

Sources checked **27 November 2026**. This is a focused reconnaissance, not a systematic proof of novelty. Read the first-week materials alongside the code; the advanced sources are a research agenda, not prerequisites for the first demo. Paper PDFs, third-party code, and videos were not downloaded or executed. Video metadata/course links were checked; playback is not claimed.

## Numerical foundations

### R1. Strang: the heat equation and finite differences

[MIT chapter 5.4](https://math.mit.edu/classes/18.086/2006/am54.pdf). **Beginner/intermediate; Days 1–2.** Read the explicit heat scheme, stability restriction, and implicit alternative. Translate the one-dimensional stencil to the starter's four neighbours. Connect heat smoothing to the plot before studying optimization. This is an author-hosted course chapter, not a new method or a required MATLAB installation.

### R2. Langtangen: finite difference methods for diffusion

[Author-hosted text](https://hplgit.github.io/fdm-book/doc/pub/diffu/html/._diffu-solarized001.html). **Beginner to intermediate; Days 1–2, then reference.** Read forward Euler, verification, convergence, multidimensional diffusion, and theta methods. Use Fourier analysis to understand the CFL and why Crank–Nicolson can oscillate while remaining stable. Skip specialized geometries initially. Relates directly to `core.py` and the convergence study.

### R3. Runborg: variable-coefficient heat and shared fluxes

[KTH DN2255 Lecture 3, 2012](https://www.csc.kth.se/utbildning/kth/kurser/DN2255/ndiff12/Lecture3.pdf). **Intermediate; Day 2 and conservation work.** Read the balance derivation and equal/opposite face fluxes. Its Neumann/cell-average treatment is not identical to the starter's node-centred Dirichlet grid; adapt conventions deliberately. For face averaging, see [Langtangen's variable-coefficient spatial operator](https://hplgit.github.io/INF5620/doc/pub/H14/wave/html/lecture_wave-1.html); that page is a wave derivation with a relevant divergence operator, not a heat-specific chapter.

### R4. Salari and Knupp: code verification by manufactured solutions

[Sandia SAND2000-1444 DOI](https://doi.org/10.2172/759450), [OSTI record](https://www.osti.gov/biblio/759450). **Intermediate; after the sine test.** Learn to choose a smooth field, derive the source, and check observed convergence. It verifies the intended equations, not experimental material truth. The OSTI record was indexed/readable through search but a direct fetch returned an error; use the stable DOI if access varies.

### R5. ENCCS: nonblocking MPI and heat halos

[Intermediate MPI heat-stencil lesson](https://enccs.github.io/intermediate-mpi/non-blocking-communication-pt1/). **Beginner/intermediate; Days 3–4.** Study ghost cells and the dependencies around a local update. Map the diagrams to the starter's row stripes and two `Sendrecv` operations. Then read the nonblocking progression. A small local launch validates message matching, not inter-node scaling.

### R6. UVA and MPI Forum: nonblocking semantics

[UVA Python halo example](https://learning.rc.virginia.edu/courses/parallel-computing-introduction/distributed_mpi_nonblocking_exchange/), [MPI 4.1 nonblocking semantics](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node75.htm). **Intermediate; Day 5.** The teaching example shows receives/sends and `Waitall`; the standard clarifies semantics. Split halo-independent and boundary-adjacent updates carefully. Nonblocking API use does not guarantee measurable overlap on every MPI/runtime system.

## CUDA and performance foundations

### R7. NVIDIA: CUDA programming model

[Current programming-model chapter](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html). **Intermediate; Day 6.** Read grids, blocks, threads, and memory. Trace the linear index and bounds checks in `cuda_run.py`. Ordinary blocks cannot assume a global execution order; old/new arrays and separate launches make the baseline understandable. The legacy guide-root URL failed during this check, so use the linked current chapter.

### R8. CuPy: RawKernel and correct timing

[RawKernel API](https://docs.cupy.dev/en/stable/reference/generated/cupy.RawKernel.html), [performance guide](https://docs.cupy.dev/en/stable/user_guide/performance.html). **Hands-on intermediate; Day 6.** Understand first-call JIT compilation, context/setup cost, warmups, asynchronous launches, events, and synchronization. The starter uses actual CUDA C from Python; CuPy is not a GPU emulator. Verify on actual hardware before any performance claim.

### R9. NVIDIA: bandwidth and profiling

[CUDA best practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/), [Nsight Compute roofline](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts). **Intermediate/advanced; after numerical agreement.** Focus on resident data, transfer cost, coalescing, and measured memory traffic. Treat the heat stencil as a memory-bandwidth hypothesis to test, not an excuse to omit profiling. Occupancy, FLOPS, and MLUPS answer different questions.

### R10. Established multi-GPU stencils

[NVIDIA multi-GPU programming models](https://github.com/NVIDIA/multi-gpu-programming-models), [Jülich tutorial](https://github.com/FZJ-JSC/tutorial-multi-gpu). **Advanced; later hardware stage.** Read single-GPU and MPI Jacobi variants before inventing a multi-GPU exchange schedule. The official examples cover several established communication models, demonstrating that MPI/CUDA stencil implementation alone is not a novelty claim. Their current compilation/runtime compatibility was not tested here.

### R11. Pekkilä et al.: scalable CUDA-aware stencil communication (2022)

[Paper DOI](https://doi.org/10.1016/j.parco.2022.102904). **Advanced systems baseline.** Read packing, multidimensional decomposition, inner/outer updates, streams, and nonblocking overlap. Separate optimizations already demonstrated here from the proposed precision/error strategy. Match timing scope and hardware assumptions before transferring any performance expectation.

## Closest prior art: read before claiming novelty

### P1. Kormann, Reuter, and Rampp: massively parallel Vlasov–Poisson solver (2019)

[Paper](https://arxiv.org/abs/1903.00308), [publisher](https://journals.sagepub.com/doi/10.1177/1094342019834644). **Advanced; Day 7 and related work.** Section 7.2.2 explicitly compares FP64, FP32, and ZFP-compressed halos. It is a kinetic solver rather than heat diffusion, but it directly rules out claiming reduced-precision or compressed halos as a first. Start with communication and benchmark sections, not the full six-dimensional physics.

### P2. Fischer, Götschel, and Weiser: compressed communication in time-parallel integration (2018)

[DOI](https://doi.org/10.1007/s00791-018-0293-2), [author manuscript](https://www.zib.de/userpage/weiser/papers/FischerG%C3%B6tschelWeiser2018.pdf). **Advanced; error-analysis stage.** Read the assumptions behind compressed-communication error bounds and efficiency. Hybrid Parareal is different from synchronous spatial halos, so its bounds do not transfer automatically. It establishes existing error-aware communication research.

### P3. Calhoun et al.: lossy compression for PDE simulations (2018/2019)

[Publisher](https://journals.sagepub.com/doi/10.1177/1094342018762036), [author-hosted manuscript](https://lukeo.cs.illinois.edu/files/2019_CaCaOlSnGr_lossy.pdf). **Intermediate/advanced.** Read tolerance reasoning and diffusion/advection tests. The paper concerns lossy checkpoint/restart, not quantization of every halo at every step. Do not copy a mesh-related tolerance without cumulative propagation analysis.

### P4. Swept-rule space-time decomposition

[Alhubail et al., two-dimensional formulation](https://arxiv.org/abs/1602.07558), [original one-dimensional formulation](https://arxiv.org/abs/1504.01380). **Advanced; optional after synchronous MPI.** Study how dependency-aware space-time decomposition reduces communication frequency. Exchanging every several timesteps is not a free optimization: simply using stale boundaries changes the numerical method. Keep this separate from the first precision-controller study.

### P5. Walker and Niemeyer: swept heat calculations on heterogeneous architectures (2021)

[Paper](https://www.mdpi.com/2297-8747/26/3/52), [authors' PySweep code](https://github.com/anthony-walker/pysweep-git). **Intermediate/advanced.** Read the heat setup, hardware dependence, and conclusions. Benefits and slowdowns depend on workload/tuning. This is particularly close evidence that CPU/GPU heat plus communication avoidance is established. The provided code is a reproducibility reference, not a tested dependency in this starter.

### P6. Götschel and Weiser: compression challenges in PDE solvers (2019)

[Open paper](https://www.mdpi.com/1999-4893/12/9/197). **Intermediate/advanced; literature map.** Read the communication section and follow its citations. Compression computation can erase bandwidth savings. Use it to build a deeper related-work search, not as evidence that all modern codec/runtime combinations behave identically.

### P7. Tyree et al.: Compression Safeguards (25 November 2026)

[Paper](https://gmd.copernicus.org/articles/19/11265/2026/gmd-19-11265-2026.html), [authors' code](https://github.com/juntyr/compression-safeguards). **Advanced; must-check recent overlap.** The work addresses pointwise and stencil-derived quantity bounds, including Laplacian-related examples and chunk boundaries. It narrows claims about safeguarding physics-related quantities. It does not by itself prove the proposed cumulative-in-time halo bound or a global heat-conservation guarantee. No implementation was reproduced during this research.

### P8. Leveque et al.: mixed-precision all-at-once heat solvers (2026 preprint)

[Preprint](https://arxiv.org/abs/2609.16863). **Advanced; recent related work.** Distinguish mixed-precision preconditioning of an all-at-once Runge–Kutta system from reduced-precision communicated temperatures. It rules out an unqualified “new mixed-precision heat solver” claim. Peer-reviewed status and executable code were not verified in this pass.

## Compression libraries and mature numerical comparators

### C1. ZFP modes, implementation, and analysis

[Current modes](https://zfp.readthedocs.io/en/latest/modes.html), [official LLNL code](https://github.com/LLNL/zfp), [error-analysis paper](https://arxiv.org/abs/1805.00546). **Intermediate/advanced; after a simple quantizer.** Fixed-rate, fixed-precision, fixed-accuracy, and reversible modes have different meanings. Pin a version, verify decoded errors and supported tolerance limits, count metadata and encode/decode time. A codec analysis is not automatically an analysis of repeated PDE time integration.

### C2. SZ3

[Paper](https://arxiv.org/abs/2111.02925), [official code and modes](https://github.com/szcompressor/SZ3), [version guidance](https://github.com/szcompressor/SZ). **Intermediate/advanced; optional codec comparator.** Use a maintained pinned version rather than historical SZ-1.x setup instructions. Absolute error and range-relative modes differ; REL does not mean relative error for every value. The codec is not a first-week dependency.

### C3. PETSc time integration and hypre structured multigrid

[PETSc TS](https://petsc.org/main/manual/ts/), [finite-difference heat example](https://petsc.org/main/src/ts/tutorials/ex3.c.html), [hypre SMG/PFMG](https://hypre.readthedocs.io/en/latest/solvers-smg-pfmg.html). **Intermediate/advanced; months 1–2 and beyond.** Read the heat example for known-solution checks and TS for explicit/implicit alternatives. Backward Euler plus multigrid is a mature time-to-accuracy comparator. For variable capacity retain the SPD mass form or use symmetric scaling before CG. These projects are not installed by the starter.

## Platform references

[OpenMPI supported systems](https://docs.open-mpi.org/en/main/installing-open-mpi/supported-systems.html) explains native Windows limitations. [mpi4py installation](https://mpi4py.readthedocs.io/en/stable/install.html) distinguishes Linux OpenMPI from Windows MS-/Intel-MPI and describes convenience-wheel limitations. [CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/) is the current hardware/driver authority; old videos are not exact setup instructions. [CUDA-aware OpenMPI](https://docs.open-mpi.org/en/main/tuning-apps/accelerators/cuda.html) documents build/transport requirements. Read [docs/PLATFORMS.md](docs/PLATFORMS.md) before installing.

## Videos and longer courses

### V1. MIT: heat-equation concepts

[Heat Equation, Strang/Moler series](https://www.youtube.com/watch?v=i8rnEl8O-r0). **Beginner; Day 1.** Use the smoothing intuition to explain your Gaussian pulse plot. It is a conceptual lesson, not MPI/CUDA instruction. Official-channel metadata was found; playback was not tested.

### V2. MIT 18.086: finite differences for heat

[Lecture 7](https://www.youtube.com/watch?v=ByGXz_uHEdM). **Beginner/intermediate; Days 1–2; about 55 minutes in the MIT index.** Watch stencil construction and stability before modifying the timestep. The indexed official link was checked, while direct fetch/playback was unavailable during this pass.

### V3. MIT 18.336: graduate numerical PDE notes

[Official lecture-note collection](https://ocw.mit.edu/courses/18-336-numerical-methods-for-partial-differential-equations-spring-2009/pages/lecture-notes/). **Intermediate/advanced; ongoing course resource, not a video playlist.** Start with heat/finite-difference/stability lectures, then multigrid and Krylov methods. The full course is much broader than the first week.

### V4. NVIDIA: Windows/WSL setup overview

[Official setup video](https://www.youtube.com/watch?v=JaHVsZa2jTc). **Platform orientation, published 12 January 2024.** Watch only when configuring a supported GPU environment. Use the current CUDA-on-WSL guide for precise packages and compatibility; the video predates current toolkit changes. Playback was not tested.

### V5. NVIDIA GTC: multi-GPU programming models

[GTC 2021 talk](https://www.nvidia.com/en-us/on-demand/session/gtcspring21-a31140/), linked by the [official example repository](https://github.com/NVIDIA/multi-gpu-programming-models). **Advanced, after single-GPU agreement.** Compare established programming models and communication paths. The talk endpoint/playback was not independently verified; the repository and institutional tutorial are the practical fallback.

## A manageable reading sequence

Days 1–2: R1–R4 plus V1/V2. Days 3–5: R5–R6 and platform guidance. Day 6: R7–R9 if hardware is available, otherwise kernel inspection. Day 7: P1, P2, P5, P7, and P8 to challenge the novelty claim. Follow the advanced codec and mature-solver references when the numerical and parallel baselines are dependable. Primary paper and official-code links are more useful here than relying on a paper-aggregation site's changing availability.
