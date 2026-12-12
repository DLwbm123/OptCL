"""Convert only the public training file. Redirect stdout to a private file, never to git."""
import requests,io,pyarrow.parquet as pq,collections,json
uri="https://huggingface.co/datasets/clinc/clinc_oos/resolve/155b9c710419136e17307b80d0a13e68cd46b4ec/plus/train-00000-of-00001.parquet"
r=requests.get(uri,timeout=(8,35))
assert r.ok and len(r.content)<5_000_000,r.status_code
src=pq.read_table(io.BytesIO(r.content),columns=["text","intent"]).to_pylist()
rows=[[item["text"].strip(),int(item["intent"])-(int(item["intent"])>42)] for item in src if item['intent']!=42]
assert len(rows)==15000 and collections.Counter(y for _,y in rows)=={k:100 for k in range(150)}

assert len({t.lower() for t,y in rows})==len(rows)
print(json.dumps(rows,ensure_ascii=False))
