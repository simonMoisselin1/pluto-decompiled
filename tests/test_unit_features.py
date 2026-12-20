import copy
import math
import numpy as np
import pytest
from pluto_torch.unit_features import (
    MissingUnitFeature, UnitControllerState, encode_unit, encode_pseudo, pack_units,
)


def state(**changes):
    data = dict(frame=120, selected_ids=frozenset({7}), groups=[frozenset()]*10,
                history_actors=[frozenset()]*4, history_targets=[None]*4, last_commands={})
    data.update(changes)
    return UnitControllerState(**data)


def raw():
    return dict(id=7, type=0, owner=0, detected=True, observed_position=[8, 16],
                order=6, hp_raw=256*20+1, shields_raw=256*3+1, energy_raw=256*51+255,
                max_energy_raw=256*200, weapon_unit=dict(heading_raw=64,ground_cooldown=20,air_cooldown=0),
                spell_cooldown=15, velocity_raw=[1024,-512], heading_raw=0, flying=False,
                completed=True, has_current_build_unit=False,
                production=dict(queue_types=[228]*5, active_train_type=228,current_build_type=228,
                                remaining_build_time=0),
                sprite_hidden=False,burrowed=False,cloaked=False,in_transport=False,
                unit_stats=dict(max_hp_raw=256*40,max_shields=10,has_energy=True,
                                ground_cooldown=15,air_cooldown=0,building=False,resource=False,
                                space_provided=0,build_time=100),
                upgrades=dict(armor_level=2,weapon_level=1,shield_level=0,range_level=1),
                timers=dict(stim=0,ensnare=0,lockdown=0,stasis=0,maelstrom=0,plague=0,
                            irradiate=0,defensive_matrix=0), blind=False,parasite_flags=0,
                defensive_matrix_hp_raw=0,
                carrying_flags=0,acid_spore_count=0,speed_upgrade=False,unpowered=False,
                under_storm=False,under_dark_swarm=False,under_disruption_web=False,hallucination=False)


def test_handcomputed_features_history_and_fourier():
    u=raw(); s=state(last_commands={7:(5,60)},groups=[frozenset({7})]+[frozenset()]*9,
                    history_actors=[frozenset({7})]+[frozenset()]*3,history_targets=[None,7,None,None])
    cat,c,a,t=encode_unit(u,player=0,state=s)
    assert cat.tolist()==[0,0,6,5,228,0]
    np.testing.assert_allclose(c[:9],[8/4096,16/4096,21/40,4/10,51/200,20/15,1/3,1,-.5])
    np.testing.assert_allclose(c[9:13],[0,1,1,0],atol=1e-7)
    assert c[15]==1 and c[18]==.25 and c[19]==1
    assert c[30]==c[31]==c[44]==c[49]==1
    np.testing.assert_allclose(c[77:81],[1,0,0,-1],atol=1e-7)
    assert a and t


def test_private_enemy_fields_not_required_and_undetected_mask_precise():
    u=raw(); u.update(owner=1,detected=False,under_storm=True)
    for key in ('hp_raw','shields_raw','energy_raw','max_energy_raw','production','has_current_build_unit',
                'timers','defensive_matrix_hp_raw','blind','parasite_flags','carrying_flags','acid_spore_count','hallucination'):
        del u[key]
    cat,c,a,t=encode_unit(u,player=0,state=state())
    assert cat.tolist()==[0,1,23,0,228,0]
    assert c[2]==c[3]==1 and c[61]==1
    assert np.all(c[[4,16,20,21,23,24,53,54,55,56,57,58,59,60,62,63,66,67,68,69,70,71,75,76]]==0)
    assert not a and not t


def test_detected_enemy_production_private_but_training_bit_public():
    u=raw();u.update(owner=1,has_current_build_unit=True)
    for k in ('production','energy_raw','max_energy_raw','hallucination'):del u[k]
    cat,c,a,t=encode_unit(u,player=0,state=state())
    assert cat[4]==228 and c[20]==1 and c[4]==0 and t and not a


def test_missing_public_field_and_overlap_fail_closed():
    u=raw(); del u['spell_cooldown']
    with pytest.raises(MissingUnitFeature,match='spell_cooldown'):encode_unit(u,player=0,state=state())
    u=raw(); del u['under_storm']
    with pytest.raises(MissingUnitFeature,match='under_storm'):encode_unit(u,player=0,state=state())


@pytest.mark.parametrize('hp,duration,expected',[(0,168,0),(256,0,1),(1,1,1),(64000,168,1)])
def test_matrix_feature_uses_remaining_HP_separately_from_duration(hp,duration,expected):
    u=raw();u['defensive_matrix_hp_raw']=hp;u['timers']['defensive_matrix']=duration
    assert encode_unit(u,player=0,state=state())[1][60]==expected


def test_missing_matrix_HP_is_not_inferred_from_duration():
    u=raw();del u['defensive_matrix_hp_raw']
    with pytest.raises(MissingUnitFeature,match='defensive_matrix_hp_raw'):encode_unit(u,player=0,state=state())


@pytest.mark.parametrize('amount,bits',[(73,0x3f4ff5e2),(10000,0x3fde82ef)])
def test_unit_resource_rounding_matches_original_DLL_counterexamples(amount,bits):
    u=raw();u['owner']=11;u['unit_stats']['resource']=True;u['resource_amount']=amount
    feature=encode_unit(u,player=0,state=state())[1][52]
    assert feature.view('u4')==bits


def test_no_weapon_cooldown_is_zero_and_values_clipped():
    u=raw();u['unit_stats']['ground_cooldown']=0;u['velocity_raw']=[100000,-100000]
    _,c,_,_=encode_unit(u,player=0,state=state())
    assert c[5]==0 and c[7]==5 and c[8]==-5


def test_queue_progress_requires_type_stats_and_preserves_fallback():
    u=raw();u['production'].update(active_train_type=2,queue_types=[2,0,228,228,228],remaining_build_time=30)
    with pytest.raises(MissingUnitFeature,match='queued type'):encode_unit(u,player=0,state=state())
    cat,c,_,_=encode_unit(u,player=0,state=state(),stats_by_type={2:{'build_time':120}})
    assert cat[4]==2 and c[21]==.75 and c[23]==1
    u['production'].update(active_train_type=228,current_build_type=2)
    u['has_current_build_unit']=True
    _,c,_,_=encode_unit(u,player=0,state=state())
    assert c[21]==-5  # literal native (1-30), clipped


def test_null_and_pseudo_rows_pointer_offset_and_truncation():
    u=raw();v=copy.deepcopy(u);v['id']=9
    p=pack_units([v,u],player=0,state=state(),max_units=4,storms=[[8,16]],nuke_dots=[{'position':[32,64],'alliance':0}])
    assert p.slot_ids==(None,9,None,None)
    assert np.all(p.categorical[0]==0) and np.all(p.continuous[0]==0)
    assert p.categorical[:,0].tolist()==[0,0,193,192]
    assert p.categorical[2].tolist()==[193,2,23,0,228,0]
    assert not p.actor_mask[2:].any() and not p.target_mask[2:].any()
    assert p.continuous[2,18]==1
    np.testing.assert_allclose(p.continuous[2,77:81],[1,0,0,-1],atol=1e-7)


def test_hidden_transport_actor_and_special_exclusions():
    u=raw();u.update(sprite_hidden=True,in_transport=True)
    _,_,a,t=encode_unit(u,player=0,state=state())
    assert a and not t
    u['type']=33
    _,_,a,t=encode_unit(u,player=0,state=state())
    assert not a and not t


def test_nonfinite_inputs_fail():
    u=raw();u['velocity_raw']=[math.nan,0]
    with pytest.raises(ValueError,match='nonfinite'):encode_unit(u,player=0,state=state())


def test_overlap_distance_boundaries_and_effect_gates():
    from pluto_torch.unit_features import derive_overlaps
    u=raw();u.pop('under_storm');u['observed_position']=[100,100]
    u['unit_stats'].update(dimensions=[[4,4],[4,4]],invincible=False)
    # Right edge is105 for storm distance, so153 is included,154 excluded.
    assert derive_overlaps(u,observed_units=[],storms=[[153,100]])['under_storm']
    assert not derive_overlaps(u,observed_units=[],storms=[[154,100]])['under_storm']
    effect=copy.deepcopy(u);effect['type']=202;effect['observed_position']=[108,100]
    assert derive_overlaps(u,observed_units=[effect],storms=[])['under_dark_swarm']
    effect['type']=105
    assert derive_overlaps(u,observed_units=[effect],storms=[])['under_disruption_web']
    # Other edge is strict for web but closed for swarm.
    effect['observed_position']=[92,100]
    assert not derive_overlaps(u,observed_units=[effect],storms=[])['under_disruption_web']
    u['unit_stats']['building']=True
    assert not derive_overlaps(u,observed_units=[],storms=[[100,100]])['under_storm']


def test_overlap_concealed_stasis_must_not_be_assumed():
    from pluto_torch.unit_features import derive_overlaps
    u=raw();u.pop('under_storm');u['unit_stats'].update(dimensions=[[4,4],[4,4]],invincible=False)
    u['timers']['stasis']=None
    assert not any(derive_overlaps(u,observed_units=[],storms=[]).values())
    with pytest.raises(MissingUnitFeature,match='stasis'):
        derive_overlaps(u,observed_units=[],storms=[[0,0]])


def test_available_real_worker_snapshot_packs_without_fabrication():
    import json
    from pathlib import Path
    from pluto_torch.unit_features import derive_overlaps
    base=Path(__file__).resolve().parents[1]/'artifacts/game-tools'
    current=base/'dll-state-unit-scalars-v2/openings.json'
    if current.exists():
        captured=json.loads(current.read_text());r=captured['snapshots'][0]['observation'];metadata=captured['tables']['unit_types']
    else:
        if not (base/'raw-reset-snapshot.json').exists() or not (base/'raw-dat-tables.json').exists():
            pytest.skip('local real-game snapshots not distributed')
        r=json.loads((base/'raw-reset-snapshot.json').read_text())['observation']
        metadata=json.loads((base/'raw-dat-tables.json').read_text())['tables']['unit_types']
        if any('defensive_matrix_hp_raw' not in u for u in r['units']):
            pytest.skip('historical raw snapshot predates explicit matrix-HP producer')
    stats={s['type']:s for s in metadata}
    s=state(frame=r['frame'],selected_ids=frozenset())
    assert r['units']
    for u in r['units']:
        overlaps=derive_overlaps(u,observed_units=r['units'],storms=r['storms'],stats_by_type=stats)
        cat,c,_,_=encode_unit(u,player=r['player'],state=s,stats_by_type=stats,overlaps=overlaps)
        assert cat.shape==(6,) and c.shape==(109,) and np.isfinite(c).all()


def test_v2_native_float32_fourier_phase_regression():
    # Recorded from original DLL builder 0x63fb0130, x87 control0x037f.
    # Ideal-double sin(32*pi) is near0; the native float32 phase is not.
    u=raw();u['observed_position']=[512,512]
    _,values,_,_=encode_unit(u,player=0,state=state())
    assert values[77]==np.float32(2.7975288503512274e-6)
    assert values[79]==np.float32(2.7975288503512274e-6)
    assert values[97]==np.float32(-8.742277657347586e-8)


def test_signed_worker_heading_preserves_native_unsigned_byte_phase():
    u=raw();u['heading_raw']=-48;u['weapon_unit']['heading_raw']=-128
    first=encode_unit(u,player=0,state=state())[1]
    u['heading_raw']=208;u['weapon_unit']['heading_raw']=128
    second=encode_unit(u,player=0,state=state())[1]
    np.testing.assert_array_equal(first[9:13],second[9:13])
