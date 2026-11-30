"""Optional MPI baseline: row stripes, blocking halo exchange, one final gather.

Use a real OpenMPI backend under Linux/WSL to study OpenMPI, not native MS-MPI.
"""

import argparse
import time
import numpy as np
from .config import load_config
from .core import Result, face_rates, local_fields, time_plan, update_interior
from .output import save_result
from .partition import row_partition


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.json")
    parser.add_argument("--output", default="outputs/mpi")
    args = parser.parse_args()
    try:
        from mpi4py import MPI
    except (ImportError, RuntimeError) as exc:
        raise SystemExit("MPI needs mpi4py AND an MPI runtime. See docs/PLATFORMS.md.") from exc
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    config = load_config(args.config)
    if size > config.n-2:
        raise SystemExit("Use at most n-2 MPI ranks for row stripes")
    setup_start = time.perf_counter()
    start_row, stop_row = row_partition(config.n, size, rank)
    old, k = local_fields(config, start_row, stop_row)
    new = np.zeros_like(old)
    rates = face_rates(config, k)
    max_rate = comm.allreduce(float(np.max(sum(rates))), op=MPI.MAX)
    dt, steps = time_plan(config, max_rate)
    setup_seconds = comm.allreduce(time.perf_counter()-setup_start, op=MPI.MAX)
    previous = rank-1 if rank > 0 else MPI.PROC_NULL
    following = rank+1 if rank+1 < size else MPI.PROC_NULL
    comm.Barrier()
    clock_start = MPI.Wtime()
    for _ in range(steps):
        comm.Sendrecv(old[1, :], dest=previous, sendtag=11,
                      recvbuf=old[-1, :], source=following, recvtag=11)
        comm.Sendrecv(old[-2, :], dest=following, sendtag=22,
                      recvbuf=old[0, :], source=previous, recvtag=22)
        update_interior(old, new, rates, dt)
        old, new = new, old
    elapsed = comm.allreduce(MPI.Wtime()-clock_start, op=MPI.MAX)
    counts = [row_partition(config.n, size, r)[1]-row_partition(config.n, size, r)[0]
              for r in range(size)]
    gather_buffer = np.empty((config.n-2)*config.n) if rank == 0 else None
    recv_spec = [gather_buffer, np.asarray(counts)*config.n,
                 np.cumsum([0]+counts[:-1])*config.n, MPI.DOUBLE] if rank == 0 else None
    comm.Gatherv(np.ascontiguousarray(old[1:-1, :]).ravel(), recv_spec, root=0)
    if rank == 0:
        initial, _ = local_fields(config)
        final = np.zeros_like(initial)
        final[1:-1, :] = gather_buffer.reshape(config.n-2, config.n)
        result = Result(final, initial, dt, steps, elapsed, setup_seconds)
        save_result(config, result, args.output, "mpi-row-stripes", {
            "mpi_ranks": size, "mpi_library": MPI.Get_library_version().strip(),
            "communication": "blocking Sendrecv; no lossy compression",
            "timing": "maximum rank compute+halo time; excludes final gather and output",
        })


if __name__ == "__main__":
    main()
