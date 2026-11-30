"""Compare matching saved configurations after changing execution backend."""

import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="Reference .npz file")
    parser.add_argument("candidate", help="Candidate .npz file")
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument("--rtol", type=float, default=1e-10)
    args = parser.parse_args()
    if args.atol < 0 or args.rtol < 0 or not np.isfinite([args.atol, args.rtol]).all():
        parser.error("tolerances must be finite and nonnegative")
    paths = [Path(args.reference), Path(args.candidate)]
    metadata = [json.loads(p.with_suffix(".json").read_text(encoding="utf-8")) for p in paths]
    if metadata[0]["config_sha256"] != metadata[1]["config_sha256"]:
        raise SystemExit("Configurations differ. Compare matching PDE/grid/time settings.")
    with np.load(paths[0]) as a, np.load(paths[1]) as b:
        ref, candidate = a["temperature"], b["temperature"]
        if ref.shape != candidate.shape or not np.array_equal(a["initial"], b["initial"]):
            raise SystemExit("Array shapes or initial fields differ")
        error = float(np.max(np.abs(ref-candidate)))
        passed = bool(np.allclose(ref, candidate, atol=args.atol, rtol=args.rtol))
    print(json.dumps({"passed": passed, "linf_difference": error,
                      "atol": args.atol, "rtol": args.rtol,
                      "reference_backend": metadata[0]["backend"],
                      "candidate_backend": metadata[1]["backend"]}, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
