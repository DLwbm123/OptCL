from pathlib import Path
import sys
import runpy
import signed

parent=Path(__file__).resolve().parent.parent/"transfer_boundary_v159"
sys.path.insert(0,str(parent))
flow=runpy.run_path(str(parent/"train.py"))
previous=flow["previous"]


def select(t,mem,ids,old,new):
    width=flow["pin_width"](t,ids)
    t.extra_losses=signed
    t.teacher_panel=signed.prepare(t,ids,old,previous["oldrun"]["examples"],flow["measuring"])
    try:
        weights,plan,inputs=previous["select"](t,mem,ids,old,new,polish=flow["base"]["refine"],
                                               extend=flow["extend"])
    finally:
        del t.teacher_panel
    plan["common_width"]=width
    return weights,plan,inputs


def run(i,cfg):
    return flow["shared"]["run"](i,cfg,select=select,audit=flow["held"])


if __name__=="__main__":
    flow["source"]["execute"](run)
