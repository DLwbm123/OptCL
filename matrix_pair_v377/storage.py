"""Storage accounting for the two fixed seven-class layouts without training or model weights."""
import csv
import json
from pathlib import Path

here = Path(__file__).resolve().parent
measure = here.parent / "matrix_portable_v376" / "results"


def matrices(arch):
    # First dimension is preserved by the optimizer. Remaining axes are flattened.
    if arch == "transformer":
        # class token, 6 x 6 patches + class token, patch convolution
        pairs = [(1,192), (1,37*192), (192,3*16*16)]
        pairs += [(3*192,192), (192,192), (768,192), (192,768)]*12
        return pairs + [(7,192)]
    assert arch == "cnn"
    pairs = [(64,3*7*7)]
    prev = 64
    for width in (64,128,256,512):
        pairs += [(width,prev*9)] + [(width,width*9)]*3
        if width != prev:
            pairs.append((width,prev))
        prev = width
    return pairs + [(7,512)]


def account(i):
    source = json.loads((measure/f"run-{i}.json").read_text())
    arch = source["job"]
    shapes = matrices(arch)
    k = 32
    # Two FP32 Adam moments and one scalar per parameter tensor.
    adam = 8*source["audit"]["parameters"] + 4*source["audit"]["tensors"]
    # Low-rank response plus energy, shrinkage, and the pending window.
    def pending(m):
        return 2*min(m,8)
    history = 4*sum((m+n)*k + 2*k for m,n in shapes)
    wait = 4*sum((m+n)*pending(m) for m,n in shapes)
    current = 4*sum(n*pending(m) for m,n in shapes)
    at_merge = adam + history + wait
    assert source["state_bytes"] == {"adam":adam, "portable":at_merge}
    real = here.parent / "matrix_balanced_v375"
    p = json.loads((real/"plan.json").read_text())
    row = p["jobs"].index([arch,0,p["seeds"][0],"identity"])
    run = json.loads((real/"results"/f"run-{row}.json").read_text())
    assert [(t["tick"], t["state"]) for t in run["stages"]] == [
        (135,at_merge+current), (315,at_merge+current), (480,at_merge), (780,at_merge)]
    return dict(arch=arch, matrices=len(shapes), adam_bytes=adam, history_bytes=history,
                pending_bytes=wait, current_max_bytes=current, merge_bytes=at_merge,
                max_persistent_bytes=at_merge+current, merge_ratio=at_merge/adam,
                max_persistent_ratio=(at_merge+current)/adam)


def main():
    ans = [account(i) for i in range(2)]
    with (here/"results/storage.csv").open("w", newline="") as f:
        w = csv.DictWriter(f,fieldnames=ans[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(ans)


if __name__ == "__main__":
    main()
