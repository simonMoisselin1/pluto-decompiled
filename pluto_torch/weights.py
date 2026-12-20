"""Strict, mmap-backed PLWB reader, implemented from the published format.

Reference: hwkim3330/pluto-re docs/model.md. No pickle/deserialization code execution.
Quantization axes are explicit for custom GRU matrices, never guessed for squares.
"""
from pathlib import Path
import json
import math
import struct
import numpy as np


class WeightContainer:
    def __init__(self, path):
        self.path = Path(path)
        size = self.path.stat().st_size
        with self.path.open('rb') as f:
            pre = f.read(16)
            if len(pre) != 16:
                raise ValueError('truncated PLWB prefix')
            magic, version, length = struct.unpack('<4sIQ', pre)
            if magic != b'PLWB' or version != 1:
                raise ValueError('unsupported PLWB magic/version')
            if length > min(size - 16, 16 * 1024 * 1024):
                raise ValueError('invalid header length')
            self.header = json.loads(f.read(length))
        self.base = (16 + length + 63) // 64 * 64
        if self.header.get('byte_order') != 'little':
            raise ValueError('unsupported byte order')
        if self.base + self.header['total_bytes'] != size:
            raise ValueError('payload size mismatch')
        self.tensors = {}
        spans = []
        for t in self.header['tensors']:
            name, shape = t['name'], t['shape']
            if name in self.tensors or not shape or any(type(d) is not int or d <= 0 for d in shape):
                raise ValueError(f'invalid tensor {name}')
            dtype = t.get('dtype', 'float32')
            width = {'float32': 4, 'float16': 2, 'bfloat16': 2, 'int8': 1}.get(dtype)
            if width is None or t['nbytes'] != math.prod(shape) * width:
                raise ValueError(f'invalid tensor dtype/size: {name}')
            spans.append((t['offset'], t['offset'] + t['nbytes'], name))
            if dtype == 'int8':
                axis = self.scale_axis(name)
                if t.get('scale_len') != shape[axis]:
                    raise ValueError(f'quantization scale mismatch: {name}')
                spans.append((t['scale_offset'], t['scale_offset'] + 4*t['scale_len'], name+' scales'))
            self.tensors[name] = t
        end = 0
        for start, stop, name in sorted(spans):
            if start < end or stop > self.header['total_bytes']:
                raise ValueError(f'overlap/out-of-bounds: {name}')
            end = stop
        if end != self.header['total_bytes']:
            raise ValueError('unaccounted trailing payload')
        self.raw = np.memmap(self.path, mode='r', dtype=np.uint8)

    @staticmethod
    def scale_axis(name):
        return 1 if name == 'gru.W_hq' or name.startswith('gru.w_out_') else 0

    def array(self, name):
        t = self.tensors[name]
        dtype = t.get('dtype', 'float32')
        dt = {'float32':'<f4','float16':'<f2','bfloat16':'<u2','int8':'i1'}[dtype]
        a = np.ndarray(t['shape'], dtype=dt, buffer=self.raw, offset=self.base+t['offset'])
        if dtype == 'bfloat16':
            a = (a.astype(np.uint32) << 16).view(np.float32)
        else:
            a = a.astype(np.float32)
        if dtype == 'int8':
            s = np.ndarray((t['scale_len'],), dtype='<f4', buffer=self.raw, offset=self.base+t['scale_offset'])
            if not np.isfinite(s).all() or (s <= 0).any():
                raise ValueError(f'invalid scales: {name}')
            shape = [1]*a.ndim
            shape[self.scale_axis(name)] = len(s)
            a *= s.reshape(shape)
        if not np.isfinite(a).all():
            raise ValueError(f'non-finite weights: {name}')
        return a

    def state_dict(self):
        import torch
        return {name: torch.from_numpy(self.array(name)) for name in self.tensors}

    @property
    def parameter_count(self):
        return sum(math.prod(t['shape']) for t in self.tensors.values())
