"""Reserve a new output directory without overwriting prior runs."""

from pathlib import Path


def new_output(repo: Path, name: str) -> Path:
    if name not in {"scale", "r1"}:
        raise ValueError(f"unknown output: {name}")
    output = repo / "runs" / "mainline_dev" / name
    for path in (*reversed(output.parents), output):
        if path.is_symlink():
            raise ValueError(f"output contains a symlink: {path}")
    output.mkdir(parents=True, exist_ok=False)
    return output
