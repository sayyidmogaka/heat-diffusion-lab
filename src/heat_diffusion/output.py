"""Save labelled physical fields and machine-readable run provenance."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .core import diagnostics


def save_result(config, result, output, backend, extra=None):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    config_json = json.dumps(asdict(config), sort_keys=True)
    metrics = {"backend": backend, "config": asdict(config),
               "config_sha256": hashlib.sha256(config_json.encode()).hexdigest(),
               "python": platform.python_version(), "platform": platform.platform(),
               "numpy": np.__version__, "precision": "float64", "units": "dimensionless",
               **diagnostics(config, result), **(extra or {})}
    output.with_suffix(".json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.savez_compressed(output.with_suffix(".npz"), initial=result.initial,
                        temperature=result.temperature)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    vmax = max(float(result.initial.max()), 1e-15)
    for ax, field, title in ((axes[0], result.initial, "Initial temperature, t=0"),
                              (axes[1], result.temperature, f"Temperature, t={config.final_time:g}")):
        im = ax.imshow(field, origin="lower", extent=[0,1,0,1], cmap="inferno", vmin=0, vmax=vmax)
        ax.set(title=title, xlabel="x (dimensionless)", ylabel="y (dimensionless)")
        fig.colorbar(im, ax=ax, label="Temperature (dimensionless)")
    fig.suptitle(f"{backend} | {config.n} x {config.n} nodes | {result.steps} Euler steps")
    fig.savefig(output.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(json.dumps(metrics, indent=2))
    print(f"Saved {output.with_suffix('.png').resolve()}")
