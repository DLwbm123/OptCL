from pathlib import Path
import runpy

import json
root = Path(__file__).resolve().parent.parent
analysis = runpy.run_path(str(root/"transfer_matrix_v167"/"analyze.py"))
records = analysis["match"]()
for x,_,_ in records:
    prev = json.loads((root/"transfer_matrix_v167b"/"results"/f"pair-{x['order']}.json").read_text())
    assert all(x[k]==prev[k] for k in ("seed","order","split","classes"))
    for k in ("score","competition","audit_pair"):
        assert x["arms"]["oblique"][k] == prev["arms"]["oblique"][k]
analysis["analyze"]()
runpy.run_path(str(root/"transfer_matrix_v167"/"plot.py"),run_name="__main__")
