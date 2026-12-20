import numpy as np
import pytest
from pluto_torch.map_features import pack_globals, pack_spatial, MissingMapFeature


def test_global_integer_supply_masks_and_race():
    raw = dict(minerals=199, gas=0, supply_used_raw=[3, 4, 2],
               supply_available_raw=[11, 10, 9], supply_max_raw=[8, 8, 8])
    b, a, ar = np.zeros(32, bool), np.zeros(20, bool), np.zeros(233, bool)
    b[7], a[3], ar[232] = True, True, True
    g = pack_globals(raw, build_order=b, action_mask=a, arg_mask=ar, opponent_race=2)
    assert g.dtype == np.float32
    assert g[0] == pytest.approx(1)
    assert g[2] == pytest.approx(.025)
    assert g[3] == pytest.approx(.06)
    assert np.flatnonzero(g[4:36]).tolist() == [7]
    assert np.flatnonzero(g[36:56]).tolist() == [3]
    assert np.flatnonzero(g[56:289]).tolist() == [232]
    assert g[-3:].tolist() == [0, 0, 1]
    del raw['supply_max_raw']
    with pytest.raises(MissingMapFeature, match='supply_max_raw'):
        pack_globals(raw, build_order=b, action_mask=a, arg_mask=ar, opponent_race=None)


def test_resource_log_retains_precision_until_the_native_float32_store():
    raw=dict(minerals=10000,gas=10000,supply_used_raw=[0]*3,
        supply_available_raw=[0]*3,supply_max_raw=[400]*3)
    g=pack_globals(raw,build_order=np.zeros(32,bool),action_mask=np.zeros(20,bool),
        arg_mask=np.zeros(233,bool),opponent_race=None)
    # Recorded original DLL output, not a duplicate of the Python formula.
    np.testing.assert_array_equal(g[:2],np.array([1.7383707761764526]*2,dtype=np.float32))


def raw_map(w=4, h=3):
    return dict(width=w, height=h, terrain_flags=[1]*(w*h), visible=[False]*(w*h),
                explored=[False]*(w*h), occupied=[None]*(w*h), creep=[None]*(w*h))


def test_spatial_bits_fog_and_padding():
    m = raw_map()
    m['terrain_flags'][0] = 1 | 0x200 | 0x400 | 0x100 | 0x10 | 0x2000
    m['visible'][0] = m['explored'][0] = True
    m['occupied'][0] = m['creep'][0] = True
    p = pack_spatial(m, static_neutrals=[], footprints_by_type={}, bullets=[],
                     history_positions=[None]*4)
    assert int(p.bits[0, 0]) == 0xc0ff
    assert int(p.static[0, 0]) == 2
    assert int(p.bits[2, 3]) == 3
    assert not p.bits[3:, :].any() and not p.bits[:, 4:].any()
    m['creep'][0] = None
    with pytest.raises(MissingMapFeature, match='visible tile 0'):
        pack_spatial(m, static_neutrals=[], footprints_by_type={}, bullets=[], history_positions=[None]*4)


def test_static_footprints_are_values_one_two_four():
    m = raw_map()
    p = pack_spatial(m, static_neutrals=[
        dict(type=176, owner=11, position=[32, 16]),
        dict(type=106, owner=11, position=[64, 64], building=True)],
        footprints_by_type={176: [64, 32], 106: [64, 32]}, bullets=[],
        history_positions=[None]*4)
    assert p.static[0].tolist()[:4] == [1, 1, 0, 0]
    assert p.static[1].tolist()[:4] == [0, 4, 4, 0]
    assert not p.static[2].any()


def test_history_and_storm_extent_inclusive_bounds():
    m = raw_map(8, 8)
    p = pack_spatial(m, static_neutrals=[], footprints_by_type={},
                     bullets=[dict(position=[80, 80], is_storm=True)],
                     history_positions=[[0, 0], [63, 31], [-1, 0], [256, 0]])
    assert p.bits[0, 0] & 0x100 and p.bits[0, 1] & 0x200
    assert not (p.bits & 0xc00).any()
    assert np.count_nonzero(p.bits & 0x1000) == 16  # tiles1..4 inclusive
    assert p.bits[2, 2] & 0x2000
    assert not p.bits[0, 0] & 0x1000
