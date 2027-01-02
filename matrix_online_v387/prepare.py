"""Fetch one public archive and extract only validated arrays, without unpickling."""
from pathlib import Path
import os
import pickletools
import json
import time
import urllib.request
import urllib.parse
import zipfile
import numpy as np
from records import here,validate,validate_inputs,load

url="https://api.kaggle.com/v1/datasets/download/whitemoon/miniimagenet"
splits=(("train",64,812967380),("val",16,203241803),("test",20,254052267))
data=here/"data"


class Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        target=urllib.parse.urlsplit(newurl)
        if target.scheme!="https" or target.hostname not in ("api.kaggle.com","storage.googleapis.com"):
            raise RuntimeError("unexpected download host")
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def fetch(size):
    archive=data/"input.zip"
    if archive.exists():
        assert archive.stat().st_size==size
        return archive
    temp=data/"input.part"
    op=urllib.request.build_opener(Redirect)
    for attempt in range(5):
        offset=temp.stat().st_size if temp.exists() else 0
        assert offset<=size
        if offset==size:
            break
        req=urllib.request.Request(url,headers={"User-Agent":"Kaggle-ApiClient",
                  "Range":f"bytes={offset}-{size-1}","Accept-Encoding":"identity"})
        try:
            with op.open(req,timeout=55) as resp:
                if resp.status==206:
                    assert resp.headers["Content-Range"]==f"bytes {offset}-{size-1}/{size}"
                else:
                    assert resp.status==200 and offset==0
                if resp.headers.get("Content-Length"):
                    assert int(resp.headers["Content-Length"])==size-offset
                with temp.open("ab") as output:
                    while offset<size:
                        block=resp.read(min(4*1024**2,size-offset))
                        if not block:
                            break
                        if offset==0:
                            assert block.startswith(b"PK\x03\x04")
                        output.write(block)
                        offset+=len(block)
                        if offset%(128*1024**2)==0:
                            print("received",offset,flush=True)
            if offset==size:
                break
        except (OSError,TimeoutError) as exc:
            print("connection",type(exc).__name__,attempt,flush=True)
        time.sleep(2+attempt)
    assert temp.stat().st_size==size
    temp.replace(archive)
    return archive


class Record:
    """Inert annotation for a serialized array. Never resolve or invoke a GLOBAL."""
    def __init__(self,op,args):
        self.op=op
        self.args=args
        self.state=None


def inert(stream):
    # pickletools parses opcodes only. In particular, no loads(), imports or
    # calls named by the pickle file are made. Reject unknown instructions.
    marker=object()
    stack=[]
    memo={}
    def segment():
        j=len(stack)-1
        while j>=0 and stack[j] is not marker:
            j-=1
        assert j>=0
        items=stack[j+1:]
        del stack[j:]
        return items
    for op,arg,_ in pickletools.genops(stream):
        code=op.name
        if code in ("PROTO","FRAME"):
            continue
        if code=="STOP":
            assert len(stack)==1 and isinstance(stack[0],dict)
            return stack[0]
        if code=="MARK":
            stack.append(marker)
        elif code in ("BINUNICODE","SHORT_BINUNICODE","BINUNICODE8","BININT","BININT1","BININT2",
                      "LONG1","BINBYTES","BINBYTES8","SHORT_BINBYTES","BYTEARRAY8",
                      "BINSTRING","SHORT_BINSTRING","INT","STRING","UNICODE"):
            stack.append(arg)
        elif code in ("NONE","NEWTRUE","NEWFALSE"):
            stack.append({"NONE":None,"NEWTRUE":True,"NEWFALSE":False}[code])
        elif code in ("BINPUT","LONG_BINPUT","PUT","MEMOIZE"):
            memo[len(memo) if code=="MEMOIZE" else int(arg)]=stack[-1]
        elif code in ("BINGET","LONG_BINGET","GET"):
            stack.append(memo[int(arg)])
        elif code=="EMPTY_LIST":
            stack.append([])
        elif code=="EMPTY_DICT":
            stack.append({})
        elif code=="EMPTY_TUPLE":
            stack.append(())
        elif code in ("TUPLE1","TUPLE2","TUPLE3"):
            k=int(code[-1])
            stack[-k:]=[tuple(stack[-k:])]
        elif code=="TUPLE":
            stack.append(tuple(segment()))
        elif code=="APPEND":
            item=stack.pop()
            stack[-1].append(item)
        elif code=="APPENDS":
            items=segment()
            stack[-1].extend(items)
        elif code=="SETITEM":
            val=stack.pop()
            key=stack.pop()
            stack[-1][key]=val
        elif code=="SETITEMS":
            items=segment()
            assert len(items)%2==0
            stack[-1].update(zip(items[::2],items[1::2]))
        elif code=="GLOBAL":
            stack.append(arg)
        elif code=="STACK_GLOBAL":
            name=stack.pop()
            stack.append(stack.pop()+" "+name)
        elif code=="REDUCE":
            args=stack.pop()
            name=stack.pop()
            if name=="_codecs encode":
                assert args[1]=="latin1" and isinstance(args[0],str)
                stack.append(args[0].encode("latin1"))
            else:
                stack.append(Record(name,args))
        elif code=="BUILD":
            state=stack.pop()
            assert isinstance(stack[-1],Record)
            stack[-1].state=state
        else:
            raise ValueError("unsupported array encoding: "+code)
    raise ValueError("incomplete array file")


def convert(stream,n):
    records=inert(stream)
    groups=records["class_dict"]
    assert len(groups)==n
    starts=[]
    for ids in groups.values():
        assert len(ids)==600
        first=min(ids)
        assert first%600==0 and sorted(ids)==list(range(first,first+600))
        starts.append(first)
    assert sorted(starts)==list(range(0,n*600,600))
    block=records["image_data"]
    version,shape,dtype,fortran,raw=block.state
    assert version==1 and tuple(shape)==(n*600,84,84,3) and not fortran
    assert dtype.op=="numpy dtype" and dtype.args[0] in ("u1","|u1","uint8")
    if isinstance(raw,str):
        raw=raw.encode("latin1")
    assert isinstance(raw,(bytes,bytearray)) and len(raw)==n*600*84*84*3
    return np.frombuffer(raw,dtype=np.uint8).reshape(shape),set(groups)


def prepare():
    p=validate()
    data.mkdir(exist_ok=True)
    target=data/"pixels.npy"
    if target.is_file() and (data/"meta.json").is_file():
        validate_inputs(load(data/"meta.json"))
        return
    archive=fetch(p["archive_size"])
    done=0
    unique=set()
    temp=data/"pixels.part"
    buf=np.lib.format.open_memmap(temp,mode="w+",shape=(60000,84,84,3),dtype=np.uint8)
    with zipfile.ZipFile(archive) as z:
        assert len(z.infolist())==3
        for name,n,size in splits:
            f=z.getinfo(f"mini-imagenet-cache-{name}.pkl")
            assert f.file_size==size
            with z.open(f) as stream:
                values,keys=convert(stream,n)
                assert not stream.read(1)
            assert not unique.intersection(keys)
            unique.update(keys)
            buf[done:done+n*600]=values
            done+=n*600
            del values
            print("loaded",done,flush=True)
    assert done==60000
    buf.flush()
    del buf
    meta=dict(version=1,classes=[x[1] for x in splits],sizes=[x[2] for x in splits],
              shape=[60000,84,84,3],dtype="uint8",verified_classes=len(unique))
    validate_inputs(meta)
    temp.replace(target)
    (data/"meta.json").write_text(json.dumps(meta)+"\n")


if __name__=="__main__":
    prepare()
