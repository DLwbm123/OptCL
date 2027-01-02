"""Fetch only the published safetensors and tokenizer into this private work area."""
from pathlib import Path
import json
import os
import shutil
import struct
import http.client
import time
import urllib.error
import urllib.request

target = Path("weights")
revision = "5a8e0938505b903ba23a996430149c69a1a71527"
source = ("https://www.modelscope.cn/api/v1/models/Qwen/Qwen2.5-7B/repo?Revision="
          + revision + "&FilePath=")
sizes = {
    "LICENSE": 11343,
    "config.json": 686,
    "generation_config.json": 138,
    "merges.txt": 1671839,
    "model.safetensors.index.json": 27752,
    "tokenizer.json": 7031645,
    "tokenizer_config.json": 7228,
    "vocab.json": 2776833,
    "model-00001-of-00004.safetensors": 3945441440,
    "model-00002-of-00004.safetensors": 3864726352,
    "model-00003-of-00004.safetensors": 3864726424,
    "model-00004-of-00004.safetensors": 3556377672
}


def ready():
    if shutil.disk_usage(".").free < 50_000_000_000 or Path("hold").exists():
        raise RuntimeError("disk or operator limit")


def fetch(name, n):
    ready()
    out = target / name
    temp = target / (name + ".part")
    if out.is_file():
        assert out.stat().st_size == n and not temp.exists()
        return
    temp.touch(mode=0o600, exist_ok=True)
    failures = 0
    while temp.stat().st_size < n:
        ready()
        a = temp.stat().st_size
        b = min(a + 256 * 1024**2, n) - 1
        headers = {"Accept-Encoding": "identity"}
        if b + 1 != n or a:
            headers["Range"] = f"bytes={a}-{b}"
        req = urllib.request.Request(source + name, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=65) as resp:
                if "Range" in headers:
                    assert resp.status == 206
                    assert resp.headers["Content-Range"] == f"bytes {a}-{b}/{n}"
                else:
                    assert resp.status == 200
                left = b - a + 1
                with temp.open("ab") as f:
                    while left:
                        data = resp.read(min(left, 2 * 1024**2))
                        if not data:
                            raise IOError("short read")
                        f.write(data)
                        left -= len(data)
                    f.flush()
            failures = 0
            if b + 1 != n:
                print("progress", name, b + 1, n, round(time.monotonic() - start, 2), flush=True)
        except (OSError, urllib.error.URLError, http.client.HTTPException) as err:
            if failures >= 6:
                raise RuntimeError("retries exhausted for " + name) from None
            print("retry", name, type(err).__name__, getattr(err, "code", "-"), flush=True)
            time.sleep(min(2 ** failures, 30))
            failures += 1
    assert temp.stat().st_size == n
    if name.endswith(".json"):
        json.loads(temp.read_bytes())
    if name.endswith(".safetensors"):
        with temp.open("rb") as f:
            h = struct.unpack("<Q", f.read(8))[0]
            assert 0 < h < 2_000_000
            header = json.loads(f.read(h))
        index = json.loads((target / "model.safetensors.index.json").read_text())["weight_map"]
        assert set(header) - {"__metadata__"} == {k for k, v in index.items() if v == name}
        assert max(item["data_offsets"][1] for k, item in header.items()
                   if k != "__metadata__") + h + 8 == n
    assert not out.exists()
    temp.rename(out)
    print("ready", name, n, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    start = time.monotonic()
    os.umask(0o077)
    assert sum(sizes.values()) < 15_250_000_000
    target.mkdir(exist_ok=True)
    assert not target.is_symlink()
    for key, count in sizes.items():
        fetch(key, count)
    conf = json.loads((target / "config.json").read_text())
    assert (conf["model_type"], conf["num_hidden_layers"], conf["hidden_size"]) == ("qwen2", 28, 3584)
    print("complete", len(sizes), sum(sizes.values()), flush=True)
