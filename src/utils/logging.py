import csv
import importlib.metadata as md
import subprocess
from pathlib import Path

PACKAGES = ["eclipse-sumo", "traci", "libsumo", "numpy", "torch", "ncps", "gymnasium", "sumo-rl"]


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def package_versions() -> dict:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = "missing"
    return out


class CSVLogger:
    """CSV with '#'-prefixed metadata header (read with pandas comment='#')."""

    def __init__(self, path, fieldnames):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "w", newline="")
        self._f.write(f"# git_sha={git_sha()}\n")
        self._f.write("# versions=" + ";".join(f"{k}={v}" for k, v in package_versions().items()) + "\n")
        self._w = csv.DictWriter(self._f, fieldnames=fieldnames)
        self._w.writeheader()

    def write(self, row: dict) -> None:
        self._w.writerow(row)
        self._f.flush()

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
