from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Config:
    n: int = 65
    final_time: float = 0.01
    cfl_safety: float = 0.9
    conductivity: float = 1.0
    capacity: float = 1.0
    contrast: float = 0.0
    initial: str = "gaussian"

    def __post_init__(self):
        if not isinstance(self.n, int) or isinstance(self.n, bool) or self.n < 5:
            raise ValueError("n must be an integer >= 5, including boundary nodes")
        for key in ("final_time", "conductivity", "capacity"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if not math.isfinite(self.cfl_safety) or not 0 < self.cfl_safety <= 1:
            raise ValueError("cfl_safety must lie in (0,1]")
        if not math.isfinite(self.contrast) or not 0 <= self.contrast <= 4:
            raise ValueError("contrast must lie in [0,4] for the starter")
        if self.initial not in ("gaussian", "sine"):
            raise ValueError("initial must be gaussian or sine")


def load_config(path):
    return Config(**json.loads(Path(path).read_text(encoding="utf-8")))
