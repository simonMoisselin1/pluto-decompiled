"""Strict Pluto v2 per-unit packing; game enumeration and overlap geometry are external.

The raw schema is the OpenBW worker's nested unit_stats/weapon_unit/production
schema. Missing inputs raise MissingUnitFeature, including unimplemented overlap
geometry. Private fields masked by the original policy need not be supplied.
"""
from dataclasses import dataclass
import math
from typing import Mapping, Sequence
import numpy as np


FEATURE_NUMERIC_PROFILE='v2-unit-phases-resource-log-and-matrix-hp-v2'
# Original DLL float32 constants: tau VA63fdcb40, heading step VA63fdcb2c.
_TAU_F32=6.2831854820251465
_HEADING_STEP_F32=0.02454369328916073


class MissingUnitFeature(ValueError):
    pass


def _get(obj, key):
    if key not in obj or obj[key] is None:
        raise MissingUnitFeature(f"required unit input {key!r} is missing or null")
    return obj[key]


@dataclass(frozen=True)
class UnitControllerState:
    frame: int
    selected_ids: frozenset[int]
    groups: Sequence[frozenset[int]]
    # Most-recent first, exactly four entries; empty sets/None mean known empty.
    history_actors: Sequence[frozenset[int]]
    history_targets: Sequence[int | None]
    # Absence explicitly means no prior command, not unknown history.
    last_commands: Mapping[int, tuple[int, int]]  # id -> (action, frame)

    def __post_init__(self):
        if len(self.groups) != 10 or len(self.history_actors) != 4 or len(self.history_targets) != 4:
            raise ValueError("controller requires ten groups and four history slots")


@dataclass(frozen=True)
class PackedUnits:
    categorical: np.ndarray
    continuous: np.ndarray
    actor_mask: np.ndarray
    target_mask: np.ndarray
    # Slot0 null; real unit row i+1 corresponds to external pointer i.
    slot_ids: tuple[int | None, ...]


def _fourier(x, y):
    # The native x87 expression is passed to sincosf as a float32 argument.
    # Keeping a double-precision phase changes near-zero positional features.
    return [v for i in range(8) for p in (x, y)
            for phase in (float(np.float32(_TAU_F32*p/(32*2**i))),)
            for v in (math.sin(phase),math.cos(phase))]


def _heading_phase(heading):
    # BW stores an unsigned direction byte; the worker exposes its signed form.
    return float(np.float32((int(heading)&255)*_HEADING_STEP_F32))


def _last_matches(action, order):
    if action in (5, 6, 8, 9):
        return order == {5: 6, 6: 14, 8: 1, 9: 107}[action]
    if action == 7:
        return (order <= 14 and bool((0x4d00 >> order) & 1)) or (
            9 <= order < 35 and not ((0xfdfffff6 >> (order - 9)) & 1)) or (
            81 <= order <= 87 or order == 90)
    return False


def encode_unit(unit, *, player: int, state: UnitControllerState,
                stats_by_type: Mapping | None = None, overlaps: Mapping | None = None):
    """Return categorical[6], continuous[109], actor, target for one retained row.

    ``overlaps`` contains v2-computed under_storm/under_dark_swarm/
    under_disruption_web booleans. This function does not approximate hitboxes.
    ``stats_by_type`` optionally supplies metadata for queued build types.
    """
    uid, typ, owner = (int(_get(unit, k)) for k in ('id', 'type', 'owner'))
    if not 0 <= typ < 228:
        raise ValueError('unit type outside v2 vocabulary')
    own = owner == player
    alliance = 0 if own else (1 if owner < 8 else 2)
    detected = bool(_get(unit, 'detected'))
    concealed = not own and not detected
    stats = _get(unit, 'unit_stats')
    x, y = _get(unit, 'observed_position')
    order = 23 if concealed else int(_get(unit, 'order'))
    if not 0 <= order < 189:
        raise ValueError('order outside v2 vocabulary')
    cat = np.array([typ, alliance, order, 0, 228, 0], dtype=np.int64)
    c = np.zeros(109, dtype=np.float32)
    c[:2] = (x / 4096, y / 4096)
    max_hp = _get(stats, 'max_hp_raw') / 256
    max_shields = _get(stats, 'max_shields')
    c[2] = 1 if concealed else (math.ceil(_get(unit, 'hp_raw') / 256) / max_hp if max_hp > 0 else 0)
    c[3] = (1 if concealed else math.ceil(_get(unit, 'shields_raw') / 256) / max_shields) if max_shields > 0 else 0
    if own and _get(stats, 'has_energy'):
        c[4] = (int(_get(unit, 'energy_raw')) >> 8) / (_get(unit, 'max_energy_raw') / 256)
    weapon = _get(unit, 'weapon_unit')
    cooldown = max(_get(stats, 'ground_cooldown'), _get(stats, 'air_cooldown'))
    if cooldown > 0:
        c[5] = min(2, max(_get(weapon, 'ground_cooldown'), _get(weapon, 'air_cooldown')) / max(5, cooldown))
    c[6] = _get(unit, 'spell_cooldown') / 45
    c[7:9] = np.asarray(_get(unit, 'velocity_raw')) / 1024
    for start, heading in ((9, _get(unit, 'heading_raw')), (11, _get(weapon, 'heading_raw'))):
        phase = _heading_phase(heading)
        c[start:start+2] = math.sin(phase), math.cos(phase)
    c[13] = bool(_get(unit, 'flying'))
    c[14] = order in (8, 9, 10, 11, 12, 14)
    c[15] = order in (6, 49)
    c[16] = not concealed and order in (1, 2, 3, 4, 23, 156, 175)
    c[17] = order == 107
    c[18] = 1
    if own and uid in state.last_commands:
        action, frame = state.last_commands[uid]
        if frame > state.frame:
            raise ValueError('last command is in the future')
        cat[3], c[18], c[19] = action, min(1, (state.frame-frame)/240), _last_matches(action, order)
    completed = bool(_get(unit, 'completed'))
    if own:
        prod = _get(unit, 'production')
        queue = _get(prod, 'queue_types')
        active = int(_get(prod, 'active_train_type'))
        current = int(_get(prod, 'current_build_type'))
        has_build = bool(_get(unit, 'has_current_build_unit'))
        c[20] = active < 228 or has_build
        remaining = _get(prod, 'remaining_build_time')
        if 0 < remaining < 65535:
            if active < 228:
                if stats_by_type is None or active not in stats_by_type:
                    raise MissingUnitFeature(f'required queued type metadata {active}')
                total = _get(stats_by_type[active], 'build_time')
                if total > 0:
                    c[21] = 1 - remaining/total
            elif has_build:
                # Literal v2 branch uses denominator1, not current child's build time.
                c[21] = 1 - remaining
            elif not completed and _get(stats, 'build_time') > 0:
                c[21] = 1 - remaining/_get(stats, 'build_time')
        c[23] = sum(t < 228 for t in queue) >= 2
        cat[4] = active if active < 228 else (current if has_build else 228)
        if _get(stats, 'building') and order in (75, 76):
            key, sentinel, offset = ('research_type', 44, 1) if order == 75 else ('upgrade_type', 61, 46)
            value = int(_get(prod, key))
            if value != sentinel:
                cat[5] = value + offset
                total = _get(prod, 'research_total' if order == 75 else 'upgrade_total')
                if total > 0:
                    c[24] = 1 - _get(prod, 'research_remaining')/total
    elif not concealed:
        c[20] = bool(_get(unit, 'has_current_build_unit'))
    c[22] = completed
    for idx, key in ((25, 'sprite_hidden'), (26, 'burrowed'), (27, 'cloaked'), (29, 'in_transport')):
        c[idx] = bool(_get(unit, key))
    c[28] = detected
    c[30] = uid in state.selected_ids
    c[31:41] = [uid in g for g in state.groups]
    upgrades = _get(unit, 'upgrades')
    c[41:43] = [_get(upgrades, k)/2 for k in ('armor_level', 'weapon_level')]
    c[43] = _get(upgrades, 'shield_level')/2 if max_shields > 0 else 0
    c[44:48] = [uid in a for a in state.history_actors]
    c[48:52] = [uid == target for target in state.history_targets]
    if alliance != 1 and _get(stats, 'resource'):
        # Original uint16 resource input is exactly representable as float32.
        # Keep the logarithm/division wide until the final array store; a NumPy
        # float32 divisor would prematurely narrow the logarithm under NumPy2.
        c[52] = math.log1p(_get(unit, 'resource_amount')) / 5.2983174324035645
    if not concealed:
        timers = _get(unit, 'timers')
        c[53:60] = [bool(_get(timers, key)) for key in
                   ('stim', 'ensnare', 'lockdown', 'stasis', 'maelstrom', 'plague', 'irradiate')]
        c[60] = bool(_get(unit, 'defensive_matrix_hp_raw'))
        c[62:64] = bool(_get(unit, 'blind')), bool(_get(unit, 'parasite_flags'))
        carry = _get(unit, 'carrying_flags')
        c[66:68] = bool(carry & 1), bool(carry & 2)
        if typ in (72, 82):
            c[68] = _get(unit, 'interceptor_count') / 8
        if typ in (81, 83):
            c[69] = _get(unit, 'scarab_count') / 10
        if typ in (2, 19):
            c[70] = _get(unit, 'mine_count') / 3
        spores = _get(unit, 'acid_spore_count')
        c[75] = (spores-1)/16 + .5 if spores else 0
    if own and _get(stats, 'space_provided') > 0:
        c[71] = _get(unit, 'loaded_space')/_get(stats, 'space_provided')
    c[64] = bool(_get(unit, 'speed_upgrade'))
    c[65] = bool(_get(upgrades, 'range_level')) if typ in (0, 38, 66, 3, 4) else 0
    c[72] = bool(_get(unit, 'unpowered'))
    for idx, key in ((61, 'under_storm'), (73, 'under_dark_swarm'), (74, 'under_disruption_web')):
        c[idx] = bool(_get(overlaps if overlaps is not None else unit, key))
    if own:
        c[76] = bool(_get(unit, 'hallucination'))
    c[77:] = _fourier(x, y)
    if not np.isfinite(c).all():
        raise ValueError('nonfinite unit feature')
    np.clip(c, -5, 5, out=c)
    special = typ in (14, 33, 85, 101, 105, 192, 193, 202)
    hidden, loaded = bool(c[25]), bool(c[29])
    actor = own and not special and (not hidden or loaded)
    target = not special and not hidden and (own or detected)
    return cat, c, actor, target


def encode_pseudo(kind: str, position, alliance: int = 2):
    if kind not in ('storm', 'nuke_dot') or alliance not in (0, 1, 2):
        raise ValueError('invalid pseudo-unit')
    x, y = position
    cat = np.array([193 if kind == 'storm' else 192, 2 if kind == 'storm' else alliance, 23, 0, 228, 0], dtype=np.int64)
    c = np.zeros(109, dtype=np.float32)
    c[:2], c[18], c[77:] = (x/4096, y/4096), 1, _fourier(x, y)
    if not np.isfinite(c).all():
        raise ValueError('nonfinite pseudo feature')
    return cat, np.clip(c, -5, 5), False, False


def pack_units(units, *, player, state, stats_by_type=None, overlaps_by_id=None,
               storms=(), nuke_dots=(), max_units: int):
    """Preserve supplied native enumeration order; reserve pseudo rows before real rows.

    Storms are positions; nuke_dots are {position,alliance} mappings. Empty
    collections explicitly assert no observed effects; enumeration is caller-owned.
    """
    if max_units < 1 or max_units > 1024:
        raise ValueError('invalid row capacity')
    pseudos = [('storm', p, 2) for p in storms] + [('nuke_dot', _get(p, 'position'), _get(p, 'alliance')) for p in nuke_dots]
    real = list(units)[:max(0, max_units-1-len(pseudos))]
    rows = [(np.zeros(6, np.int64), np.zeros(109, np.float32), False, False)]
    ids = [None]
    for unit in real:
        uid = _get(unit, 'id')
        if uid in ids:
            raise ValueError('duplicate unit id')
        overlap = None if overlaps_by_id is None else _get(overlaps_by_id, uid)
        rows.append(encode_unit(unit, player=player, state=state, stats_by_type=stats_by_type, overlaps=overlap))
        ids.append(uid)
    for kind, pos, alliance in pseudos[:max_units-len(rows)]:
        rows.append(encode_pseudo(kind, pos, alliance)); ids.append(None)
    cat, cont, actor, target = zip(*rows)
    return PackedUnits(np.stack(cat), np.stack(cont), np.array(actor, bool), np.array(target, bool), tuple(ids))


def derive_overlaps(unit, *, observed_units, storms, stats_by_type=None):
    """V2 builder's effect geometry, not an OpenBW status-flag approximation.

    Effects must be the complete visibility-filtered list *before* row truncation.
    Transport type and invincible metadata are required only on relevant paths.
    Stasis is required for storm geometry even if later masked in the feature row.
    """
    result = dict(under_storm=False, under_dark_swarm=False, under_disruption_web=False)
    effects = {105: [], 202: []}

    def rect(position, stats, extra=0):
        x, y = position
        (left, top), (right, bottom) = _get(stats, 'dimensions')
        return x-left, y-top, x+right+extra, y+bottom+extra

    for effect in observed_units:
        typ = _get(effect, 'type')
        if typ in effects:
            effects[typ].append(rect(_get(effect, 'observed_position'), _get(effect, 'unit_stats')))
    if not storms and not effects[105] and not effects[202]:
        return result
    position, stats = _get(unit, 'observed_position'), _get(unit, 'unit_stats')
    hidden = _get(unit, 'sprite_hidden')
    if hidden:
        if not effects[105] or not _get(unit, 'in_transport'):
            return result
        transport_type = _get(unit, 'transport_type')
        if stats_by_type is None or transport_type not in stats_by_type:
            raise MissingUnitFeature(f'required transport metadata {transport_type}')
        stats = stats_by_type[transport_type]
        if _get(stats, 'flyer'):
            return result
        box = rect(position, stats)
    else:
        flying, building = _get(unit, 'flying'), _get(stats, 'building')
        box = rect(position, stats)
        if not building and storms and unit.get('under_storm') is not None:
            result['under_storm'] = bool(unit['under_storm'])
        elif not building and storms:
            # v2 uses stasis/invincibility to gate storm range before fog masking.
            if not _get(_get(unit, 'timers'), 'stasis') and not _get(stats, 'invincible'):
                l,t,r,b = rect(position, stats, 1)
                for sx, sy in storms:
                    dx,dy = abs(sx-min(max(sx,l),r)), abs(sy-min(max(sy,t),b))
                    hi,lo = max(dx,dy), min(dx,dy)
                    distance = hi
                    if (hi >> 2) < lo:
                        distance = (lo*3 >> 3) - (hi >> 4) + hi - (hi >> 6) + (lo*3 >> 8)
                    if distance <= 48:
                        result['under_storm'] = True
                        break
        if flying:
            return result
        if not building:
            l,t,r,b = box
            result['under_dark_swarm'] = any(el<=r and l<=er and et<=b and t<=eb
                                           for el,et,er,eb in effects[202])
    l,t,r,b = box
    result['under_disruption_web'] = any(l<er and el<=r and t<eb and et<=b
                                        for el,et,er,eb in effects[105])
    return result
