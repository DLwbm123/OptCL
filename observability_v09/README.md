# Capacity and observability diagnostic (v0.9)

Read [the frozen protocol](protocol.md) and [results](results/summary.md). This directory contains a controlled mechanism experiment, not a new production optimizer. It separates how many directions a representation can store from what its observations reveal, and then isolates the effect of the execution controller.

From the repository root, with NumPy, pandas, and SciPy installed:

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python observability_v09/run.py --out /tmp/optcl-v09-reproduction
python observability_v09/pack_results.py --results /tmp/optcl-v09-reproduction
python observability_v09/summarize.py --results /tmp/optcl-v09-reproduction
```

Choose a fresh output directory: the runner refuses to overwrite an existing data file. Default evaluation uses the frozen 256 seeds. The `--seeds` option is only for a short implementation check; it does not replace the full evaluation. `direction_v08/run.py` is imported to reproduce its original arms on the new seeds.

## Published raw data and integrity checks

Published raw results use lossless `.csv.gz` files. The experiment itself generates uncompressed CSVs. Packaging preserves those originals and `metadata.json`, uses a zero gzip timestamp and empty embedded filename, and writes `compressed_manifest.json` with both compressed and original SHA-256 hashes. The summarizer prefers a local `.csv` and otherwise reads `.csv.gz` directly, so a fresh repository checkout needs no decompression:

```bash
python observability_v09/summarize.py --results observability_v09/results
```

To create uncompressed copies while preserving the archives:

```bash
gzip -dk observability_v09/results/identification.csv.gz observability_v09/results/control.csv.gz observability_v09/results/v08_reproduction.csv.gz
```

The following standard-library command checks the published archives, their decompressed bytes, and the unchanged metadata against the manifest; it also confirms that original CSV hashes agree with the frozen run metadata:

```bash
python - <<'PY'
import gzip, hashlib, json
from pathlib import Path
p = Path('observability_v09/results')
manifest = json.loads((p / 'compressed_manifest.json').read_text())
metadata_bytes = (p / 'metadata.json').read_bytes()
assert hashlib.sha256(metadata_bytes).hexdigest() == manifest['metadata_sha256']
metadata = json.loads(metadata_bytes)
for name, record in manifest['files'].items():
    compressed = (p / name).read_bytes()
    raw = gzip.decompress(compressed)
    assert hashlib.sha256(compressed).hexdigest() == record['compressed_sha256']
    assert hashlib.sha256(raw).hexdigest() == record['original_sha256']
    assert record['original_sha256'] == metadata['files'][record['original_name']]
    print(name, 'verified')
PY
```

Only the linear regression probe and NumPy implementation are executed. Full parameter-space Adam plus a rank-two basis exceeds Adam's state budget. The task boundary is used to freeze the representations and to disable constraints on revisit. Those are diagnostic privileges, not a claim about a task-free method.
