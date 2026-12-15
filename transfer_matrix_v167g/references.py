"""Fresh controls trained end-to-end. No source result is used for inference."""
from pathlib import Path
import runpy
import json
from engine import base, cfg, external

root = Path(__file__).resolve().parent.parent
first = runpy.run_path(str(root/"transfer_matrix_v166i"/"train.py"))["run"]
second = runpy.run_path(str(root/"transfer_matrix_v166j"/"train.py"))["run"]


def references(order,seed,inputs,ref,main):
    assert cfg["external"] == ["fogo","muon","adam"]
    seq = base.Sequence(inputs, order)
    seq.fit[1] = base.ids2(seq)
    assert cfg["upstream"] == json.loads((root/"transfer_spectrum_v134"/"lock.json").read_text())["commit"]
    bank = first(order,seed,inputs,ref)
    usual = second(order,seed,inputs)
    assert all(main[k] == bank[k] == usual[k] for k in ("order","seed","classes","split","fit","valid"))
    return dict(fogo=bank["external"]["fogo"],muon=external(seq,seed,inputs,ref,"muon"),adam=usual["external"]["adam"])
