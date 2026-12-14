from pathlib import Path
import sys
import runpy

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"transfer_signed_v159b"))
chain=runpy.run_path(str(here.parent/"transfer_signed_v159b"/"train.py"))
flow,previous=chain["flow"],chain["previous"]
import signed
import joint


def select(t,mem,ids,old,new):
    width=flow["pin_width"](t,ids)
    t.extra_losses=joint
    t.response=joint.Panel()
    t.common_search=joint.common_search
    t.teacher_panel=signed.prepare(t,ids,old,previous["oldrun"]["examples"],flow["measuring"])
    try:
        weights,plan,inputs=previous["select"](t,mem,ids,old,new,polish=flow["base"]["refine"],
                                               extend=flow["extend"])
    finally:
        del t.teacher_panel
    plan["common_width"]=width
    return weights,plan,inputs


def audit(t,*args):
    try:
        return flow["held"](t,*args)
    finally:
        del t.response


def run(i,cfg):
    return flow["shared"]["run"](i,cfg,select=select,audit=audit)


if __name__=="__main__":
    flow["source"]["execute"](run)
