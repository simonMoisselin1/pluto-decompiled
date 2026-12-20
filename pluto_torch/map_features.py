"""Pure v2 global/spatial packing from explicit, fog-filtered game inputs.

This is a static-code reconstruction, not game-backed DLL observation parity.
Legality masks and episode/controller history are supplied, never fabricated.
"""
from dataclasses import dataclass
import math
import numpy as np


GLOBAL_NUMERIC_PROFILE='v2-resource-log-before-float32-store-v1'


class MissingMapFeature(ValueError):
    pass


def _get(obj, key):
    if key not in obj or obj[key] is None:
        raise MissingMapFeature(f"required map/global input {key!r} is missing or null")
    return obj[key]


def _integers(values, shape, name, *, nonnegative=True):
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind not in 'iu' or (nonnegative and (a < 0).any()):
        raise ValueError(f'{name} requires integer shape {shape}')
    return a.astype(np.int64)


def _booleans(values, shape, name):
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind != 'b':
        raise ValueError(f'{name} requires boolean shape {shape}')
    return a


def pack_globals(raw, *, build_order, action_mask, arg_mask, opponent_race):
    """292 floats; opponent_race is Z=0/T=1/P=2 or explicit None (unknown).

    Native supply arithmetic divides integers before converting to float. Native
    mineral/gas input converts to float32 before log1p; log/division retain extra
    precision until the output store. The divisor at VA63fdcb30 is float32(ln200).
    """
    minerals, gas = (_get(raw, key) for key in ('minerals', 'gas'))
    if any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in (minerals, gas)):
        raise ValueError('minerals/gas must be nonnegative integers')
    used = _integers(_get(raw, 'supply_used_raw'), (3,), 'supply_used_raw')
    available = _integers(_get(raw, 'supply_available_raw'), (3,), 'supply_available_raw')
    maximum = _integers(_get(raw, 'supply_max_raw'), (3,), 'supply_max_raw')
    order = _booleans(build_order, (32,), 'build_order')
    actions = _booleans(action_mask, (20,), 'action_mask')
    arguments = _booleans(arg_mask, (233,), 'arg_mask')
    if opponent_race is not None and (type(opponent_race) is not int or opponent_race not in (0, 1, 2)):
        raise ValueError('opponent_race must be 0,1,2 or None')
    out = np.zeros(292, np.float32)
    # Keep the exact float32 constant in a Python float. NumPy2's weak-scalar
    # promotion otherwise rounds log1p prematurely during float/np.float32 divide.
    divisor = 5.2983174324035645
    out[:2] = [math.log1p(float(np.float32(value))) / divisor for value in (minerals,gas)]
    out[2] = ((int(used.sum()) + 1) // 2) / 200
    out[3] = (int(np.minimum(available, maximum).sum()) // 2) / 200
    out[4:36], out[36:56], out[56:289] = order, actions, arguments
    if opponent_race is not None:
        out[289 + opponent_race] = 1
    return np.clip(out, -5, 5)


@dataclass(frozen=True)
class PackedSpatial:
    bits: np.ndarray
    static: np.ndarray


def _trunc_div(value, divisor):
    # C++ signed integer division, including native edge behavior for negatives.
    return value // divisor if value >= 0 else -((-value) // divisor)


def pack_spatial(raw_map, *, static_neutrals, footprints_by_type, bullets,
                 history_positions):
    """Fixed128 build-tile grids, map at top-left, zero padding.

    footprints_by_type must contain v2's width/height table values in pixels.
    static_neutrals is the initial neutral layout, independent of fog, captured
    once per episode. Bullets are already filtered by sprite visibility.
    """
    w, h = (int(_get(raw_map, key)) for key in ('width', 'height'))
    if not 1 <= w <= 128 or not 1 <= h <= 128:
        raise ValueError('v2 requires map dimensions in 1..128 build tiles')
    f = _integers(_get(raw_map, 'terrain_flags'), (h*w,), 'terrain_flags').reshape(h, w)
    visible = _booleans(_get(raw_map, 'visible'), (h*w,), 'visible').reshape(h, w)
    explored = _booleans(_get(raw_map, 'explored'), (h*w,), 'explored').reshape(h, w)
    def visible_field(key):
        values = _get(raw_map, key)
        if len(values) != w*h:
            raise ValueError(f'{key} requires {w*h} entries')
        result = np.zeros((h, w), bool)
        for i, v in enumerate(values):
            if visible.flat[i]:
                if type(v) is not bool:
                    raise MissingMapFeature(f'visible tile {i} lacks boolean {key}')
                result.flat[i] = v
            elif v is not None and type(v) is not bool:
                raise ValueError(f'{key} requires bool/null entries')
        return result
    occupied, creep = visible_field('occupied'), visible_field('creep')
    bits, static = np.zeros((128, 128), np.uint16), np.zeros((128, 128), np.uint8)
    tile = bits[:h, :w]
    for source_bit, output_bit in ((1, 1), (0x200, 4), (0x400, 8), (0x100, 0x4000), (0x10, 0x8000)):
        tile[(f & source_bit) != 0] |= output_bit
    tile[(f & 0x80) == 0] |= 2
    tile[occupied] |= 0x10
    tile[creep] |= 0x20
    tile[explored] |= 0x40
    tile[visible] |= 0x80
    static[:h, :w][(f & 0x2000) != 0] |= 2
    for unit in static_neutrals:
        typ, owner = int(_get(unit, 'type')), int(_get(unit, 'owner'))
        value = 1 if typ in (176, 177, 178, 188) else (4 if owner == 11 and _get(unit, 'building') else 0)
        if not value:
            continue
        if typ not in footprints_by_type:
            raise MissingMapFeature(f'missing v2 footprint for type {typ}')
        width, height = _integers(footprints_by_type[typ], (2,), 'footprint')
        x, y = _integers(_get(unit, 'position'), (2,), 'static neutral position', nonnegative=False)
        left, top = int(x)-int(width)//2, int(y)-int(height)//2
        tx, ty = _trunc_div(left, 32), _trunc_div(top, 32)
        right = min(w, tx + _trunc_div(int(width), 32))
        bottom = min(h, ty + _trunc_div(int(height), 32))
        static[max(0, ty):max(0, bottom), max(0, tx):max(0, right)] |= value
    if len(history_positions) != 4:
        raise ValueError('four explicit history positions are required')
    for slot, pos in enumerate(history_positions):
        if pos is None:
            continue
        x, y = _integers(pos, (2,), 'history position', nonnegative=False)
        if x >= 0 and y >= 0 and x//32 < w and y//32 < h:
            bits[y//32, x//32] |= 0x100 << slot
    for bullet in bullets:
        x, y = (int(v) for v in _integers(_get(bullet, 'position'), (2,), 'bullet position', nonnegative=False))
        tx, ty = _trunc_div(x, 32), _trunc_div(y, 32)
        if x > -32 and y > -32 and tx < w and ty < h:
            bits[ty, tx] |= 0x2000
        storm = _get(bullet, 'is_storm')
        if type(storm) is not bool:
            raise ValueError('bullet.is_storm requires bool')
        if storm:
            left, top = max(0, (x-48)//32), max(0, (y-48)//32)
            right = min(w-1, _trunc_div(x+48, 32))
            bottom = min(h-1, _trunc_div(y+48, 32))
            if left <= right and top <= bottom:
                bits[top:bottom+1, left:right+1] |= 0x1000
    return PackedSpatial(bits, static)
