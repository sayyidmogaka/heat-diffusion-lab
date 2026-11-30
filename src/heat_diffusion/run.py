"""CPU reference: python -m heat_diffusion.run --config configs/baseline.json."""

import argparse
from .config import load_config
from .core import solve_serial
from .output import save_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.json")
    parser.add_argument("--output", default="outputs/serial")
    args = parser.parse_args()
    config = load_config(args.config)
    save_result(config, solve_serial(config), args.output, "numpy-serial", {"mpi_ranks": 1})


if __name__ == "__main__":
    main()
