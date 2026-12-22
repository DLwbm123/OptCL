"""Vicuna v1 turns, only answer and EOS targets, and CLIP 336px inputs."""
from pathlib import Path
import torch
from PIL import Image
from transformers import CLIPImageProcessor, LlamaTokenizer
from stream import Images

SYSTEM=("A chat between a curious user and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the user's questions.")
VISION_COUNT=576

def text_tokens(tokenizer,txt):
    chunks=txt.split("<image>")
    ids=[tokenizer.bos_token_id]
    for i,chunk in enumerate(chunks):
        if i:ids.append(-200)
        ids.extend(tokenizer(chunk,add_special_tokens=False).input_ids)
    return ids

def encode(tok,item,train,limit):
    if train:
        conv=item['conversations']
        parts=[]
        assert len(conv)%2==0
        for h,a in zip(conv[::2],conv[1::2]):
            assert (h["from"],a["from"])==("human","gpt")
            q=h["value"]
            if '<image>' in q:
                q='<image>\n'+q.replace('<image>','').strip()
            parts.append('USER: '+q+' ASSISTANT: '+a["value"])
        parts[0]=SYSTEM+' '+parts[0]
        prompt='</s>'.join(parts)+'</s>'
    else:
        prompt=SYSTEM+' USER: <image>\n'+item['text']+' ASSISTANT:'
    ids=text_tokens(tok,prompt)
    assert ids.count(-200)==1
    labels=[-100]*len(ids)
    if train:
        pos=1
        for r in parts:
            user,answer=r.split(' ASSISTANT: ')
            start=pos+len(text_tokens(tok,user+' ASSISTANT: '))-2
            pos+=len(text_tokens(tok,r))
            labels[start:pos]=ids[start:pos]
        if pos!=len(ids)-ids.count(tok.pad_token_id):
            labels=[-100]*len(ids)
        assert len(labels)==len(ids)
        kept=[j for j,t in enumerate(ids) if t!=tok.pad_token_id]
        ids,labels=[ids[j] for j in kept],[labels[j] for j in kept]
    offset=ids.index(-200)
    ids=ids[:offset]+[0]*VISION_COUNT+ids[offset+1:]
    labels=labels[:offset]+[-100]*VISION_COUNT+labels[offset+1:]
    return ids[:limit],labels[:limit],offset

class Processor:
    def __init__(self, base, clip, cfg):
        self.tokenizer=LlamaTokenizer.from_pretrained(str(base),legacy=True,local_files_only=True)
        self.tokenizer.pad_token=self.tokenizer.unk_token
        self.processor=CLIPImageProcessor.from_pretrained(str(clip),local_files_only=True)
        self.image=Images(base)
        self.limit=cfg["length"]

    def prepare(self,rows,train):
        rows_enc=[encode(self.tokenizer,item,train,self.limit) for item in rows]
        width=max(len(z[0]) for z in rows_enc)
        n=len(rows)
        ids=torch.zeros(n,width,dtype=torch.long)
        mask=torch.zeros_like(ids)
        labels=torch.full_like(ids,-100)
        index=[]
        images=[]
        for i,(item,(tok,target,at)) in enumerate(zip(rows,rows_enc)):
            begin=0 if train else width-len(tok)
            sl=slice(begin,begin+len(tok))
            ids[i,sl]=torch.tensor(tok)
            mask[i,sl]=1
            labels[i,sl]=torch.tensor(target)
            index.append(begin+at)
            im=self.image(item)
            if train and im.width!=im.height:
                size=max(im.size)
                rgb=tuple(int(x*255) for x in self.processor.image_mean)
                canvas=Image.new("RGB",(size,size),rgb)
                canvas.paste(im,((size-im.width)//2,(size-im.height)//2))
                im=canvas
            images.append(im)
        pixels=self.processor.preprocess(images,return_tensors='pt').pixel_values
        assert pixels.shape==(n,3,336,336)
        indices=torch.tensor(index)[:,None]+torch.arange(VISION_COUNT)[None,:]
        return ids,mask,labels,indices,pixels
