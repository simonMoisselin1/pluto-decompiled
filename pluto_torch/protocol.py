"""Pluto v2 pipe protocol, checked against v2 native executable.

v4 extends old136-byte hello to144 bytes, followed by opening-arm text.
Wire globals remain292; native engine appends its deployment constants.
"""
import struct
import numpy as np
from .model import Observation,Action


def encode_request(o:Observation,forced:Action|None=None):
    n=len(o.categorical)
    if not 1<=n<=768:raise ValueError('unit count outside model limits')
    if o.categorical.shape!=(n,6) or o.continuous.shape!=(n,109):raise ValueError('bad unit array shapes')
    if forced is not None:
        if not 0<=forced.kind<20 or not 0<=forced.argument<233:raise ValueError('invalid forced action/argument')
        if forced.kind in (1,2,3,4,7,16) and not -1<=forced.unit<n-1:
            raise ValueError('forced unit outside observation (wire index+1 is token slot)')
        if forced.kind in (5,6,12,15) and not 0<=forced.position<16384:
            raise ValueError('forced position outside grid')
    a=forced or Action()
    header=struct.pack('<iiiIqqqq',n,128,128,int(forced is not None),a.kind,a.argument,a.position,a.unit)
    arrays=((o.categorical,'<i8'),(o.continuous,'<f4'),(o.unit_mask_a,'u1'),(o.unit_mask_b,'u1'),(o.action_mask,'u1'),(o.arg_mask,'u1'),(o.globals,'<f4'),(o.map_bits,'<u2'),(o.map_static,'u1'),(o.history,'<i8'))
    return header+b''.join(np.asarray(t.detach().cpu(),dtype=d).tobytes(order='C') for t,d in arrays)


def decode_output(data):
    if len(data)<144: raise ValueError('truncated v4 handshake')
    magic,version,frames,max_units,weight_version=struct.unpack_from('<4sIIIq',data)
    if magic!=b'PLO1' or version!=4: raise ValueError('unsupported handshake')
    arms_len,reserved=struct.unpack_from('<II',data,136)
    if arms_len>65536 or len(data)<144+arms_len: raise ValueError('invalid arms size')
    offset=144+arms_len
    if (len(data)-offset)%40: raise ValueError('truncated response')
    # v2 native caller packs win first, then joint log probability (float32).
    responses=[]
    while offset<len(data):
        a,arg,pos,u,win,lp=struct.unpack_from('<qqqqff',data,offset)
        responses.append({'action':a,'argument':arg,'position':pos,'unit':u,'win':win,'log_prob':lp})
        offset+=40
    return {'version':version,'frames_per_step':frames,'max_units':max_units,'weight_version':weight_version,'label':data[24:72].split(b'\0')[0].decode(),'engine':data[72:136].split(b'\0')[0].decode(),'opening_arms':data[144:144+arms_len].decode(),'responses':responses}
