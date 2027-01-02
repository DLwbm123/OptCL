"""Materialize only the selected train/test files from a local SAPT checkout."""
from pathlib import Path
import json
import os
from records import config


def main():
    cfg = config()
    source = Path(os.environ["SUPERNI"]).resolve()
    assert source.name == "SuperNI" and source.is_dir()
    dest = Path("data")
    dest.mkdir(mode=0o700, exist_ok=True)
    for k, tag in enumerate(cfg["order"]):
        folder, = source.glob(f"task{tag}_*")
        for part in ("train", "test"):
            src = json.loads((folder / f"{part}.json").read_text())
            assert len(src["Instances"]) == cfg[part][k]
            out = dest / f"{tag}_{part}.json"
            if not out.exists():
                with out.open("x") as f:
                    json.dump(src, f, ensure_ascii=False)
    print("ready", len(cfg["order"]))


if __name__ == "__main__":
    main()
