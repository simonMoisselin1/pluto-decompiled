import pytest
import torch
from pluto_torch.constraints import PolicyConstraints


def test_native_factorized_coordinates_and_viewport_edges():
    t=torch.zeros(128,128,dtype=torch.bool)
    t[0,0]=t[16,16]=t[127,127]=True
    blocks=PolicyConstraints(t).blocks()
    assert blocks.nonzero().tolist()==[[0,0],[9,0],[63,255]]
    # A screen spanning part of a coarse cell preserves its legal fine choices.
    t=torch.zeros(128,128,dtype=torch.bool);t[31:34,15:18]=True
    blocks=PolicyConstraints(t).blocks()
    assert int(blocks.sum())==9 and int(blocks.any(-1).sum())==4


def test_constraints_reject_wrong_shape_or_type():
    for x in (torch.zeros(128,128),torch.zeros(64,256,dtype=torch.bool)):
        with pytest.raises(ValueError,match='bool128'):PolicyConstraints(x).blocks()


def test_building_specific_support_and_required_missing_mask():
    viewport=torch.ones(128,128,dtype=torch.bool);viewport[20,20]=False
    cc=torch.zeros_like(viewport);cc[18,19]=cc[20,20]=True
    depot=torch.zeros_like(viewport);depot[42,80]=True
    c=PolicyConstraints(viewport,None,{(12,42):cc,(12,43):depot},(12,),(12,))
    a=c.blocks(action=12,argument=42);b=c.blocks(action=12,argument=43)
    assert a.sum()==b.sum()==1 and not torch.equal(a,b)
    assert c.blocks(action=5,argument=0).sum()==viewport.sum()
    with pytest.raises(ValueError,match='required conditional'):c.blocks(action=12,argument=44)
    moved=c.to('cpu');assert torch.equal(moved.blocks(action=12,argument=42),a)
    assert moved.replace_native_locality_actions==(12,)


def test_native_locality_cannot_be_replaced_without_complete_masks():
    c=PolicyConstraints(torch.ones(128,128,dtype=torch.bool),replace_native_locality_actions=(12,))
    with pytest.raises(ValueError,match='complete conditional'):c.blocks()
