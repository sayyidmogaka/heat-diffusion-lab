# HeatDiffusionLab research proposal

**Working research title:** Coefficient-aware error budgeting for compressed communication in heterogeneous diffusion.

**Status, 27 November 2026:** a research hypothesis and development plan, supported by a focused literature review. This is not a claim of first publication, a completed PhD contribution, or a demonstrated speedup. The starter provides a CPU reference and optional MPI/CUDA baseline source. Check `VERIFICATION.md` for what actually ran on the delivery machine.

## 1. Ask a question beyond implementing a stencil

Can a synchronous heterogeneous heat solver allocate halo precision across interfaces and time, using local diffusion coefficients and a cumulative error allowance, to reduce **time to a specified solution accuracy** compared with a well-tuned fixed-precision baseline? Can it do so while exposing or controlling the heat-balance defect introduced by quantization?

That is narrower than “parallelize the heat equation.” Parallel stencils, CUDA-aware MPI, compressed halos, and error-aware PDE compression all have substantial precedents. Kormann et al. explicitly compare float32 and ZFP halos; Fischer et al. analyze compressed communication in time-parallel integration; Walker and Niemeyer apply swept decomposition to CPU/GPU heat calculations. [Kormann et al.](https://arxiv.org/abs/1903.00308), [Fischer et al.](https://doi.org/10.1007/s00791-018-0293-2), [Walker and Niemeyer](https://www.mdpi.com/2297-8747/26/3/52)

The potentially useful contribution is a specific **controller, analysis, conservation treatment, and measured operating regime**. The exact combination still needs a deeper related-work review. Recent overlap matters: *Compression Safeguards* addresses derived stencil quantities, while a 2026 heat-equation preprint studies mixed precision in all-at-once Runge–Kutta solvers. Neither can be ignored simply because its algorithm differs. [Compression Safeguards](https://gmd.copernicus.org/articles/19/11265/2026/gmd-19-11265-2026.html), [mixed-precision heat preprint](https://arxiv.org/abs/2609.16863)

## 2. Fix the numerical problem before optimizing it

The physical model is

\[
C(x,y)\,\partial_t T=\nabla\cdot(k(x,y)\nabla T)+s,
\qquad \mathbf q=-k\nabla T,
\]

where `C=rho*c_p>0` is volumetric heat capacity and `k>0` is scalar conductivity. In SI units, C is J/(m³ K), k is W/(m K), and s is W/m³. The starter is dimensionless, source-free, and uses constant positive C. It has a node-centred square grid on `[0,1]^2`, zero Dirichlet boundaries, and either a Gaussian pulse or a sine-mode initial temperature.

Choose conservative flux-form centred differences in space and forward Euler in time. For neighbouring nodes define harmonic face conductivity and positive rates

\[
k_{ij}=\frac{2k_i k_j}{k_i+k_j},\qquad
a_{ij}=\frac{k_{ij}}{C_i h_{ij}^2},\qquad D_i=\sum_j a_{ij}.
\]

The source-free update is

\[
T_i^{n+1}=(1-\Delta t D_i)T_i^n+\Delta t\sum_j a_{ij}T_j^n.
\]

Require `dt*max(D_i)<=1`; the starter uses a safety factor, computes one common time plan, and adjusts the step size so an integer number of steps reaches the requested final time. For constant diffusivity alpha on a square 2D grid this becomes `dt<=h²/(4*alpha)`. Nonnegative coefficients make the update monotone and nonexpansive in the infinity norm under identical fixed boundary values. These are established numerical properties, not the proposed novelty. [Diffusion text](https://hplgit.github.io/fdm-book/doc/pub/diffu/html/._diffu-solarized001.html), [Strang heat chapter](https://math.mit.edu/classes/18.086/2006/am54.pdf)

The first heterogeneous field is `k=k0*exp(contrast*sin(2*pi*x)*sin(2*pi*y))`. It is reproducible and smooth. Add layers and discontinuities later; do not automatically claim smooth-solution second-order convergence across every material jump. Rotated anisotropy, nonlinear k(T), phase change, adaptive grids, and asynchronous timesteps are outside the first research model.

## 3. Turn halo error into an explicit research budget

Let U be the uncompressed discrete solution and V the compressed-halo trajectory, using the same grid, coefficients, initial/boundary data, and time plan. Suppose a decoded remote value differs from the sender's current V by at most `epsilon_ij^n`. If only halo temperatures are perturbed, write the compressed update as the ordinary monotone update plus a boundary forcing. A candidate exact-arithmetic bound is

\[
E_{n+1}\le E_n+b_n,\qquad
b_n=\Delta t\max_i\sum_{j\in\mathrm{remote}(i)}a_{ij}\epsilon_{ij}^n,
\qquad E_n=\|V^n-U^n\|_\infty.
\]

Thus `E_N<=sum(b_n)` for identical initial values. This is a direct project derivation to prove, test, and review. It is not a theorem copied from a cited paper or a claim that this simple observation is new. A controller can distribute an allowed sum over remaining steps, use larger tolerances where coupling is weak, and fall back to uncompressed exchange when the remaining budget is too small.

The bound assumes synchronized current halos, exact coefficients/arithmetic, a monotone update, and matching schedules. It does not cover stale halos, compressed material properties, a different implicit integrator, or arbitrary CUDA rounding. **Separate communication error from floating-point roundoff and from PDE discretization error.** An exact-arithmetic communication bound is not a certified floating-point error bound to the continuum solution. A conservative accumulated sum can be much larger than observed error; tightness and useful allocation are research questions.

## 4. A temperature bound does not guarantee heat conservation

Let an interface have a common face conductance g. If rank i uses its exact local `V_i` and decoded neighbour `Q(V_j)`, while rank j uses its exact local `V_j` and `Q(V_i)`, the two nominal incoming fluxes sum to

\[
g[(Q(V_j)-V_i)+(Q(V_i)-V_j)]
=g[(Q(V_i)-V_i)+(Q(V_j)-V_j)].
\]

This is generally nonzero. Independent state quantization can create an interface heat-balance defect even if each reconstructed value meets its error tolerance. The proposed study must measure this defect, then compare independent quantization with a shared-flux or matched-representation construction. Such constructions can require more communication, work, or synchronization. Derive a new perturbation bound for the actual conservative modification rather than applying the incoming-neighbour lemma unchanged. [Shared-flux principle](https://www.csc.kth.se/utbildning/kth/kurser/DN2255/ndiff12/Lecture3.pdf)

With zero Dirichlet boundaries heat is allowed to leave the domain. The correct test is discrete heat change equals sources minus outward boundary heat, not an invariant temperature sum. Weighted squared-temperature dissipation is another diagnostic, not the same physical quantity as total heat.

## 5. Test three falsifiable hypotheses

**H1 - allocation:** coefficient-aware cumulative budgeting improves the runtime/error or bytes/error frontier over the best fixed global precision, especially when conductivity and interface couplings vary. Compare it with an adaptive but coefficient-blind controller. A uniform-material case tests whether the extra controller has unnecessary overhead.

**H2 - interface treatment:** a consistent interface flux reduces balance drift relative to independent state quantization at matched temperature error. Account for every additional message and compute step; lower drift alone does not establish better performance.

**H3 - break-even prediction:** a measured rule disables compression when halos are too short, the network is latency-dominated, or codec/control cost exceeds saved transfer time. An algorithm that sends fewer bytes can still run slower.

Use serial FP64, blocking MPI FP64, optimized nonblocking MPI FP64, FP32 halos with FP64 computation, a simple absolute-error quantizer, a pinned ZFP/SZ3 fixed-tolerance implementation, coefficient-blind adaptive allocation, and the proposed controller. ZFP fixed-rate and fixed-accuracy modes are different; SZ3 REL is range-relative rather than per-value relative. Verify realized reconstruction errors. [ZFP modes](https://zfp.readthedocs.io/en/latest/modes.html), [SZ3](https://github.com/szcompressor/SZ3)

## 6. Evidence required for a research contribution

Measure true final and trajectory temperature errors relative to the same-grid uncompressed solution, independent mesh-refinement error, boundary heat balance, maximum-principle violations, bound/observed-error ratio, payload plus metadata bytes, encode/decode cost, control/reduction cost, communication, computation, and total runtime. Include material contrast, pulse sharpness, integration duration, process-grid shape, and alignment of partitions with material interfaces.

A GPU and real multi-node system are needed for CUDA and network-scaling claims. The CPU-only laptop can establish the numerical baseline and emulate partition dependencies. Multiple ranks on one laptop do not establish inter-node scalability. Keep GPU memory resident, warm JIT kernels, synchronize timing, and record the actual MPI backend. Existing CUDA-aware MPI stencil work is an optimization baseline. [Pekkilä et al.](https://doi.org/10.1016/j.parco.2022.102904), [CuPy timing](https://docs.cupy.dev/en/stable/user_guide/performance.html)

Do not compare only against a slow Python reference. Later add a competent compiled stencil and backward Euler with PETSc/hypre multigrid at matched final-time accuracy. Explicit CFL cost grows under refinement; an implicit method can change the relevant tradeoff. For variable capacity retain the SPD mass form `(M+dt*K)` or symmetrically scale before using CG. [PETSc TS](https://petsc.org/main/manual/ts/), [hypre](https://hypre.readthedocs.io/en/latest/solvers-smg-pfmg.html)

## 7. Scope the claim to the evidence

A first week should produce verified CPU numerics, a readable decomposition, and an honest benchmark protocol. A three-to-six-month exploration can investigate controller design, bounds, competing methods, and real hardware; publication and doctoral originality are not guaranteed by that schedule. A result that compression loses on small halos, or that the simple bound is too pessimistic, is useful evidence and should reshape the proposal. The defensible outcome is an algorithm with explicit assumptions, reproducible measurements, and documented limits-not the label “PhD-scale” by itself.
