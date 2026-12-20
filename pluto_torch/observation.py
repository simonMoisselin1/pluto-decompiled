"""Assemble real raw-worker fields into the reconstructed tensor interface.

Feature semantics are recovered from v2 static code. Game-backed DLL equality
remains unverified. The caller owns masks, history, and deployment conditioning.
"""
from dataclasses import dataclass
from typing import Sequence
import numpy as np
import torch
from .model import Observation
from .unit_features import UnitControllerState, pack_units, derive_overlaps, MissingUnitFeature
from .map_features import pack_globals, pack_spatial, MissingMapFeature


OWNED_SELECTION_PROFILE='owned-selected-rows-v1'
RETAINED_SELECTION_PROFILE='pluto-retained-uid-membership-v1'


def selection_feature_profile(mode):
    # These recovered controllers retain descriptor UIDs across ownership
    # changes. Membership is an observation feature, not permission to act.
    return (RETAINED_SELECTION_PROFILE if mode in
            ('native-recovered-descriptors','native-recovered-packets') else OWNED_SELECTION_PROFILE)


@dataclass(frozen=True)
class ControllerFeatures:
    units: UnitControllerState
    build_order: Sequence[bool]
    history_kinds: Sequence[int]
    history_positions: Sequence[tuple[int,int] | None]
    selection_profile: str = OWNED_SELECTION_PROFILE


@dataclass(frozen=True)
class EncodedObservation:
    tensors: Observation
    slot_ids: tuple[int | None, ...]
    frame: int
    # Deliberately false until every field is compared with a game-backed DLL.
    game_observation_parity_verified: bool = False


def encode_observation(raw, *, controller: ControllerFeatures, stats_by_type,
                       footprints_by_type, action_mask, arg_mask, max_units=768):
    required=('raw_schema_version','frame','player','units','native_unit_order','storms','nuke_dots',
              'bullets','static_neutrals','map','opponent_race')
    for key in required:
        if key not in raw:
            raise MissingMapFeature(f'required observation field {key!r} missing')
    if type(raw['raw_schema_version']) is not int or raw['raw_schema_version'] != 2:
        raise ValueError('feature encoder requires raw schema version2')
    if type(raw['frame']) is not int or raw['frame'] < 0:
        raise ValueError('raw frame must be a nonnegative integer')
    if type(raw['player']) is not int or raw['player'] not in (0,1):
        raise ValueError('raw player must be0 or1')
    if type(controller.units.frame) is not int:
        raise ValueError('controller frame must be an integer')
    if controller.selection_profile not in (OWNED_SELECTION_PROFILE,RETAINED_SELECTION_PROFILE):
        raise ValueError('unknown selection feature profile')
    for _,frame in controller.units.last_commands.values():
        if type(frame) is not int or not 0<=frame<=raw['frame']:
            raise ValueError('controller command history has invalid/future frame')
    if raw['frame'] != controller.units.frame:
        raise ValueError('controller and raw observation frames differ')
    kinds=np.asarray(controller.history_kinds)
    if kinds.shape!=(4,) or kinds.dtype.kind not in 'iu' or ((kinds<0)|(kinds>=20)).any():
        raise ValueError('four valid action history kinds required')
    by_id={unit['id']:unit for unit in raw['units']}
    if len(by_id)!=len(raw['units']):
        raise ValueError('duplicate raw unit ID')
    for unit in by_id.values():
        if type(unit.get('own')) is not bool or unit['own'] != (unit['owner']==raw['player']):
            raise ValueError('unit own flag disagrees with observation player')
        if (controller.selection_profile==OWNED_SELECTION_PROFILE and
                unit['id'] in controller.units.selected_ids and not unit['own']):
            raise ValueError('virtual selection contains another player unit')
    order=raw['native_unit_order']
    if len(set(order))!=len(order) or set(order)!=set(by_id):
        raise ValueError('native enumeration must cover raw units exactly once')
    units=[by_id[uid] for uid in order]
    overlaps={u['id']:derive_overlaps(u,observed_units=units,storms=raw['storms'],stats_by_type=stats_by_type) for u in units}
    packed=pack_units(units,player=raw['player'],state=controller.units,stats_by_type=stats_by_type,
                      overlaps_by_id=overlaps,storms=raw['storms'],nuke_dots=raw['nuke_dots'],max_units=max_units)
    spatial=pack_spatial(raw['map'],static_neutrals=raw['static_neutrals'],
                         footprints_by_type=footprints_by_type,bullets=raw['bullets'],
                         history_positions=controller.history_positions)
    globals_=pack_globals(raw,build_order=controller.build_order,action_mask=action_mask,
                           arg_mask=arg_mask,opponent_race=raw['opponent_race'])
    obs=Observation(categorical=torch.from_numpy(packed.categorical),
                    continuous=torch.from_numpy(packed.continuous),globals=torch.from_numpy(globals_),
                    map_bits=torch.from_numpy(spatial.bits.astype(np.int64)),
                    map_static=torch.from_numpy(spatial.static.astype(np.int64)),
                    history=torch.from_numpy(kinds.astype(np.int64)),
                    action_mask=torch.from_numpy(np.asarray(action_mask,dtype=bool).copy()),
                    arg_mask=torch.from_numpy(np.asarray(arg_mask,dtype=bool).copy()),
                    unit_mask_a=torch.from_numpy(packed.actor_mask),unit_mask_b=torch.from_numpy(packed.target_mask))
    return EncodedObservation(obs,packed.slot_ids,int(raw['frame']))
