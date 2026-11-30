"""Verify combined mesh/time refinement against a continuum sine-mode solution."""

import argparse
import json
from pathlib import Path
import numpy as np
from .config import Config
from .core import diagnostics, solve_serial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/convergence.json")
    args = parser.parse_args()
    rows = []
    previous = None
    for n in (17, 33, 65):
        config = Config(n=n, initial="sine")
        row = {"n": n, "h": 1/(n-1), **diagnostics(config, solve_serial(config))}
        if previous is not None:
            row["observed_order"] = float(np.log(previous["linf_error"]/row["linf_error"])/np.log(2))
        rows.append(row)
        previous = row
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"study": "dt proportional to h^2; combined convergence, not isolated temporal order",
                                  "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
