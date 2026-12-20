from pathlib import Path
import struct
import pytest
from pluto_torch.model import Action,synthetic_observation
from pluto_torch.protocol import encode_request,decode_output


def test_wire_arrays_have_expected_size():
    n=4
    data=encode_request(synthetic_observation(n),Action(1,227,unit=0))
    assert len(data)==48+n*(48+436+2)+20+233+292*4+32768+16384+32
    assert struct.unpack_from('<iiiIqqqq',data)==(4,128,128,1,1,227,-1,0)


def test_v4_arms_extension_and_float_order():
    label=b'model';engine=b'backend';arms=b'tr 28\n'
    hello=struct.pack('<4sIIIq48s64sII',b'PLO1',4,6,768,1331000,label,engine,len(arms),0)
    response=struct.pack('<qqqqff',7,0,-1,1,.25,-3.5)
    parsed=decode_output(hello+arms+response)
    assert parsed['responses'][0]['win']==.25
    assert parsed['responses'][0]['log_prob']==-3.5
    with pytest.raises(ValueError,match='truncated response'):decode_output(hello+arms+response[:-1])


def test_reject_out_of_bounds_pointer_before_native():
    with pytest.raises(ValueError,match='unit'):
        encode_request(synthetic_observation(4),Action(7,unit=3))
