"""Optional single-GPU CUDA baseline using a small explicit FP64 stencil kernel.

Requires actual NVIDIA hardware and a compatible CuPy/CUDA installation. This
is not a GPU emulator, CUDA-aware MPI implementation, or compression algorithm.
"""

import argparse
import time
import numpy as np
from .config import load_config
from .core import Result, face_rates, local_fields, time_plan
from .output import save_result


CUDA_SOURCE = r'''
extern "C" __global__ void heat_step(
    const double* old, double* next,
    const double* left, const double* right, const double* down, const double* up,
    const double dt, const int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n*n) return;
    int row = i/n, col = i%n;
    if (row == 0 || col == 0 || row == n-1 || col == n-1) {
        next[i] = 0.0;
        return;
    }
    int j = (row-1)*(n-2)+(col-1);
    double c = old[i];
    next[i] = c + dt*(left[j]*(old[i-1]-c) + right[j]*(old[i+1]-c)
                   + down[j]*(old[i-n]-c) + up[j]*(old[i+n]-c));
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.json")
    parser.add_argument("--output", default="outputs/cuda")
    args = parser.parse_args()
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("No CUDA device")
    except (ImportError, RuntimeError) as exc:
        raise SystemExit("CUDA requires an NVIDIA GPU and compatible CuPy. See docs/PLATFORMS.md.") from exc
    config = load_config(args.config)
    setup_start = time.perf_counter()
    initial, k = local_fields(config)
    rates = face_rates(config, k)
    dt, steps = time_plan(config, float(np.max(sum(rates))))
    old = cp.asarray(initial)
    new = cp.zeros_like(old)
    gpu_rates = tuple(cp.asarray(a) for a in rates)
    kernel = cp.RawKernel(CUDA_SOURCE, "heat_step")
    threads = 256
    blocks = (config.n*config.n+threads-1)//threads
    def launch():
        kernel((blocks,), (threads,), (old, new, *gpu_rates, np.float64(dt), np.int32(config.n)))
    launch()  # Compile and warm up without changing the initial `old` array.
    cp.cuda.get_current_stream().synchronize()
    setup_seconds = time.perf_counter()-setup_start
    begin, end = cp.cuda.Event(), cp.cuda.Event()
    start = time.perf_counter()
    begin.record()
    for _ in range(steps):
        launch()
        old, new = new, old
    end.record()
    end.synchronize()
    compute_seconds = time.perf_counter()-start
    transfer_start = time.perf_counter()
    final = cp.asnumpy(old)
    transfer_seconds = time.perf_counter()-transfer_start
    result = Result(final, initial, dt, steps, compute_seconds, setup_seconds)
    save_result(config, result, args.output, "cuda-single-gpu", {
        "cupy": cp.__version__, "device_id": int(cp.cuda.Device().id),
        "device_event_seconds": cp.cuda.get_elapsed_time(begin, end)/1000,
        "transfer_back_seconds": transfer_seconds,
        "setup_compute_transfer_seconds": setup_seconds+compute_seconds+transfer_seconds,
        "timing": "JIT+input transfer in setup; synchronized compute; output transfer separate",
    })


if __name__ == "__main__":
    main()
