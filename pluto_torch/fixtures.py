"""Deterministic synthetic protocol/forward coverage, never gameplay evidence."""
import torch
from .model import synthetic_observation,Action


def reference_cases():
    generator=torch.Generator().manual_seed(16491)
    args={1:227,2:228,3:229,4:230,10:1,11:20,12:42,13:81,14:175,15:189,16:203,17:217,18:220,19:226}
    result=[]
    for step in range(37):
        n=(1,4,17,128)[step%4]
        o=synthetic_observation(n)
        for i,limit in enumerate((228,3,189,20,229,108)):
            o.categorical[:,i]=torch.randint(limit,(n,),generator=generator)
        o.continuous=torch.rand(n,109,generator=generator)*.1
        o.continuous[:,:2]=torch.rand(n,2,generator=generator)
        o.continuous[:,30]=1
        # Anchor one commandable unit near map corner for locality coverage.
        o.continuous[0,:2]=.01
        if n>1:o.continuous[1,:2]=.01
        o.globals=torch.rand(292,generator=generator)*.1
        o.map_bits=torch.randint(65536,(128,128),generator=generator)
        o.map_static=torch.randint(256,(128,128),generator=generator)
        o.history=torch.randint(20,(4,),generator=generator)
        o.unit_mask_a[::3]=False;o.unit_mask_a[0]=True
        if n>1:o.unit_mask_a[1]=True
        o.unit_mask_b[::4]=False;o.unit_mask_b[0]=True
        # Every action type, then recurrence-only probes beyond step32.
        kind=step if step<20 else 0
        o.action_mask[::3]=False;o.action_mask[kind]=True
        action=Action(kind,args.get(kind,0))
        if kind in (1,2,3,4,7,16):action.unit=0 if n>1 else -1
        if kind in (5,6,12,15):action.position=0 if kind in (12,15) else 16383
        result.append((o,action))
    return result
