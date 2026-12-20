import json,struct
import numpy as np
import pytest
from pluto_torch.weights import WeightContainer

def blob(tmp_path,name,shape,q,scales):
 h={'byte_order':'little','tensors':[{'name':name,'shape':shape,'dtype':'int8','offset':0,'nbytes':len(q),'scale_offset':len(q),'scale_len':len(scales)}],'total_bytes':len(q)+4*len(scales)}
 s=json.dumps(h).encode(); prefix=struct.pack('<4sIQ',b'PLWB',1,len(s))+s
 p=tmp_path/'w.bin'; p.write_bytes(prefix+b'\0'*((-len(prefix))%64)+bytes(q)+np.array(scales,dtype='<f4').tobytes()); return p

def test_gru_output_axis(tmp_path):
 p=blob(tmp_path,'gru.W_hq',[2,3],[1,2,3,4,5,6],[.1,.2,.3])
 np.testing.assert_allclose(WeightContainer(p).array('gru.W_hq'),[[.1,.4,.9],[.4,1,1.8]],rtol=1e-6)

def test_square_linear_output_axis(tmp_path):
 p=blob(tmp_path,'layer.weight',[2,2],[1,2,3,4],[.1,.2])
 np.testing.assert_allclose(WeightContainer(p).array('layer.weight'),[[.1,.2],[.6,.8]],rtol=1e-6)

def test_truncation(tmp_path):
 p=blob(tmp_path,'layer.weight',[2,2],[1,2,3,4],[.1,.2]); p.write_bytes(p.read_bytes()[:-1])
 with pytest.raises(ValueError,match='size mismatch'): WeightContainer(p)

def test_zero_scale_rejected(tmp_path):
 p=blob(tmp_path,'layer.weight',[2,2],[1,2,3,4],[0,.2])
 with pytest.raises(ValueError,match='invalid scales'): WeightContainer(p).array('layer.weight')
