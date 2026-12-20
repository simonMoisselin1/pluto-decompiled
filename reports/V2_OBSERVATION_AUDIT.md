# Pluto v2 game observation and action audit

> **Archived research report.** Paths and reproduction commands refer to the larger research checkout. This snapshot includes the inference code and selected measurements. See [what the results establish](../docs/insights.md) or [run the standalone checks](../docs/compatibility.md).

This page retains the initial audit and subsequent implementation notes. Its
initial worker/action gap tables are historical, not a current capability list.
See current status (`STATUS.md`), [original DLL unit execution](DLL_UNIT_ORACLE.md)
and [original DLL spatial execution](DLL_SPATIAL_ORACLE.md) for current evidence.
The [global oracle](DLL_GLOBAL_ORACLE.md) now also matches controlled global
packing, and UNBURROW evidence (`UNBURROW_SUPPORT.md`) closes one mask discrepancy.
Controlled packing now matches the original code; live game extraction remains
unverified. Fixed-camera human input and construction are integrated separately.

The native OpenBW worker is a functioning game-state bridge, but its present JSON is insufficient to construct Pluto's observation faithfully. Matching engine tensors does not prove game observation parity. Do not turn missing fields into zeros and call the resulting policy a reproduced Pluto bot.

## New binary evidence

Imported `artifacts/v2.0/pluto.dll` (32-bit PE, base `0x63f80000`) into separate Ghidra project `artifacts/ghidra-project/PlutoDLLV2`. Engine project was untouched. `scripts/ghidra/ExportDLLModel.java` exports its text-section functions to `artifacts/decomp-dll-v2`; import/export completed. Ghidra logged a MinGW pseudo-relocation warning; decompiled types and inferred variable names require care.

Verified v2 function map (old documentation addresses must not be reused blindly):

| Responsibility | v2 function / evidence |
|---|---|
| onFrame orchestration | `FUN_63f8be90`, enumeration line 180, tensor build 830, send 842 |
| Unit enumeration | `FUN_63fb3fc0` |
| Tensor construction and masks | `FUN_63fb0130` |
| Spatial construction | `FUN_63fbb290`, called by tensor builder near 1270 |
| Shared-memory / pipe writer | `FUN_63fb4960` |
| Action history / decoder | `FUN_63faf860`; selection edit `FUN_63fae310` |

The v2 writer preserves the old offsets: categorical at `0x100`, continuous `0xc100`, actor `0x79100`, target `0x79500`, type mask `0x79900`, argument mask `0x79940`, globals `0x79a40`, spatial uint16 `0x79f00`, static uint8 `0x81f00`, history `0x85f00` (writer lines 58–86). Continuous rows have 109 floats and categorical rows six int64s (builder 177–192). Globals have 292 floats (209–243). This confirms dimensions/layout, not every old semantic claim.

V2 globals confirmed at builder 1104–1159:

- 0/1 own mineral/gas logarithmic transforms; shared divisor read from binary constant.
- 2 is **integer division** `(sum raw supply used + 1) / 2`, then float `/200`; do not replace by fractional division.
- 3 is **integer division** `sum_r min(available_r,max_r) / 2`, then float `/200`. Worker lacks supply max.
- 4–35 copy the 32 build-order conditioning entries; these are policy/deployment state, not derivable from generic unit JSON.
- 36–55 copy the action-type mask and 56–288 copy the 233 argument mask.
- 289–291 copy opponent race indicators. Own race in JSON does not supply this field.
- Both globals and unit continuous values undergo final clipping loops. Exact constants must be read, not guessed from variable names.

V2 enumeration confirms native visible-list order, own hidden-list append, then sweep handling; see `FUN_63fb3fc0` lines 40–113 and 220 onward. It does **not** sort IDs. Visible enemy undetected units are not universally removed: stationary/nonattacking burrowed undetected units are suppressed; other visible undetected units can survive with detection flags and later feature masking. The worker's blanket `!unit_is_undetected` filter is more restrictive and changes the observation.

The pseudo-row ambiguity in old documentation is resolved: `FUN_63f8be90` lines 182–265 checks bullet weapon byte 84 (`'T'`), gathers storms; builder 694 emits type 193 for that list. The onFrame ghost-family scan at 334–347 follows the nuke-dot sprite pointer; builder 744 emits type 192 for that list with alliance. These are **storm and nuke-dot rows**, not web/swarm rows as one old actions-doc paragraph claims. Web/swarm affect other features.

Maximum row capacity is taken from controller `+0x2a4` (builder 137), not intrinsically hardcoded in tensor construction. Original constructor execution now confirms its default is **768**; a later protocol/configuration may override it. Null row consumes one slot; real units and pseudo rows are truncated according to builder logic. The wire capacity of 1024 is separate from this default.

## Worker field gaps, grouped by implementation dependency

The existing semantic reference is `references/pluto-re/docs/observation.md`; most detailed per-index mappings below still need v2 line-by-line validation. Dimensions and the specific v2 behavior above were independently checked.

| Features | Present worker support | Missing inputs or state |
|---|---|---|
| cat type/alliance/order | type,owner,order | Exact fog masking; order sentinels; pseudo rows |
| cat last-command | none | Pluto action history per unit, including frame and whether current order reflects it |
| cat train/research | own queue/current build ID | Queue cursor, active unit type lookup, current tech/upgrade, own building restrictions |
| cont 0–12 geometry, HP, shields, energy, cooldown | raw HP/shields/energy/velocity/heading/cooldowns | Unit-stat tables (max HP/shield/energy and upgraded energy), weapon subunit, spell cooldown, table cooldown denominator, exact conversions |
| cont 13–29 statuses/orders/production | status_flags,flying,completed,order,remaining_build_time | Verified OpenBW-to-BW flag mapping, idle/attack/move order sets, queue occupancy, total build time, current research progress, sprite hidden, transport state |
| cont 30–40 selection/groups | real engine selection/groups | Pluto **virtual** selection and groups, separate from native 12-unit selection |
| cont 41–43,64–65 upgrades | status_flags only | Armor/weapon/shield levels and applicable upgrade IDs, speed/range rules; fog-safe enemy visibility qualification |
| cont 44–51 | none | Actor/target identity for last four accepted policy actions |
| cont 52–76 | resource count partly | Timers: stim/ensnare/lockdown/stasis/maelstrom/plague/irradiate/matrix; blind/parasite; storm overlap; resource type bits (amount alone insufficient); interceptor/scarab/mine counts; loaded cargo space; unpowered/swarm/web/spores/hallucination |
| cont 77–108 | positions | Fourier generation; preserve exact phase/order and output normalization |
| actor/target masks | conservative observed and ownership | Original special-type exclusions, hidden/transport/detection rules; not same as selectable under human UI |
| globals | resources and used/available supply | Supply maxima, opponent race, build-order hints, exact legal action/argument predicates and player tech/research state |
| spatial | terrain_flags,walk_flags,visible,explored,creep | Visible building occupancy, static mineral/geyser/neutral-building footprints initialized independently of FOW, bullets/storm extents, four history target-position bits; fixed128 padding semantics |

Selection, command history, build-order hints and opponent-race knowledge belong to an episode/controller state object. They must reset atomically with the game and recurrent model state. A unit's stable ID needs generation validation; model pointer slot refers to the retained observation, not the latest reordered observation.

## Action execution gap

The current worker implements a subset of actual engine commands; it does not implement Pluto's complete twenty-action/233-argument interface. The legacy action vocabulary is in `references/pluto-re/docs/actions.md`. V2 decoder `FUN_63faf860` and selection function `FUN_63fae310` are now available for auditing its exact continuation.

Legacy selection actions use nearest-N around an anchor (including 16/all), virtual groups, and per-unit command fanout. A native cap12 selection is a different control space. Therefore two explicit modes are needed:

1. Compatibility mode maintains Pluto virtual selection and reproduces command filtering/fanout, argument dictionaries, target coordinates, least-busy producer choice, stale target checks, and delayed application/history updates.
2. Human-controls mode uses actual click/box/hotkey transitions, camera state, exact hit-testing and cap12. Its actor legality must come from the UI adapter. Existing human_controls.py is only an interface prototype, not integration proof.

Current worker lacks build/addon/morph/research/upgrade and many abilities/cancels; treating unsupported outputs as successful no-ops silently corrupts history and training credit. Fail explicitly until supported, or expose an explicitly constrained policy and benchmark it as such.

## Prioritized next steps and acceptance evidence

1. Recover remaining v2 tables, defaults, action-mask predicates and spatial builder semantics from this fresh export. Export tables with PE VA mapping and retain raw values/source addresses. Preserve unresolved fields in a schema coverage ledger.
2. Extend raw worker observation with fog-safe missing fields and separate public unit-stat data. Export native list ordering/category rather than sorting. Include exact queue cursor and relevant weapon-subunit values.
3. Build pure encoder consuming a versioned raw observation plus explicit controller state. Reject absent required inputs. Test integer rounding, undetected enemies, loaded own units, storms/nuke dots, mixed-race supply, resource depletion, history and reset behavior.
4. Obtain game-backed DLL observation snapshots (same scripted game frame/state) as the gold reference. Compare every categorical entry/mask exactly and continuous/spatial tensors with defined tolerances. Synthetic inference parity cannot replace this check.
5. Exercise each supported action against native OpenBW state transitions. Keep unsupported operations visible. Only after both encoder and action tests should model-driven games be described as Pluto reproduction; human restriction training is a subsequent measured modification.

This audit does not claim every one of 109 features has been revalidated against v2, nor that OpenBW uses identical raw status bits/data layouts to StarCraft. The new decompilation makes those checks possible without guessing.

## Implemented strict unit encoder

`pluto_torch/unit_features.py` now packs real/null/pseudo rows, with explicit controller history/virtual selection and generation-bearing IDs. `pack_units` preserves input enumeration order and reserves pseudo capacity before real units; external pointer index is real row slot minus one. It does not implement native enumeration, human hit-testing or full game observation integration.

The agreed raw schema uses worker `unit_stats`, `weapon_unit`, `production`, `upgrades` and `timers` nested objects, with explicit `observed_position`, semantic status booleans and `has_current_build_unit`. Metadata for active queued types is supplied separately as `stats_by_type`. Missing/null required public inputs raise `MissingUnitFeature`; unknown overlap results cannot be substituted with zero. `overlaps_by_id` supplies exact v2 `under_storm`, `under_dark_swarm`, `under_disruption_web` values when the raw worker has not computed them. Private enemy energy, train type, progress, cargo and hallucination are deliberately omitted/zeroed according to the model contract; masked undetected HP/status fields are not required.

Additional v2 checks while implementing:

- Builder 1384–1412: if table maximum weapon cooldown is nonpositive, feature5 is zero; otherwise divide weapon-subunit max cooldown by max(5,table max), capped2.
- Builder 1461–1487: own build progress uses active queued type build time first. With no queued type but nonnull currentBuildUnit, the decompiler literally sets denominator1; this surprising branch is preserved and final clipping applies. It needs a native game-backed fixture before interpreting it as intended behavior.
- Builder 2037 onward: undetected nonown feature masking zeros 16,20,53–60,62–63,66–71,75. **Feature61 storm proximity survives**; broad 53–63 zeroing would be wrong.
- Feature43 shield upgrade is zero for types with no shields even if the owner has shield upgrades.

Tests cover handcomputed normalization/Fourier/order/history, omitted private and undetected fields, missing-data errors, no-weapon cooldown, production fallback, clipping, null/pseudo slots, truncation and hidden transported actors. The later original-code oracle matches all 739 controlled unit cases bit-for-bit after correcting float32 phases. This is not DLL/OpenBW live-game extraction parity, and the original game's host FPU configuration remains unverified.

`derive_overlaps` implements the newly recovered geometry rather than delegating to approximate status flags. Source: builder 270–285 gathers type202/type105 rectangles from the full observed list; 1798–1906 applies predicates. Storm range measures approximate Brood War distance from the storm point to the unit bounding rectangle (right/bottom extended by one) and accepts distance<=48. The integer diagonal approximation is preserved. Swarm intersection uses closed bounds, while web requires unit left/top strictly below effect right/bottom. Buildings skip storm/swarm, flyers skip swarm/web, hidden loaded units can receive web based on their ground transport's dimensions.

An unresolved observation-access edge is explicit: native storm eligibility reads stasis before the undetected-status masking stage. If a raw undetected enemy omits stasis and storms exist, deriving that overlap raises rather than assuming no stasis. Hidden loaded web similarly requires transport type/public metadata. These conditions do not block known-empty effects: with no observed relevant effects, false is exact.

The schema2 real worker reset snapshot and exported DAT metadata now encode all 13 observed unit rows successfully without missing-field substitutions. A local-fixture test repeats this when artifacts are present. The worker computes the recovered storm predicate internally using private raw stasis and exposes only its final overlap boolean, preserving the undetected raw-timer omission. This avoids the previously identified concealed-stasis edge without inventing values. The pure helper also remains available when full allowed inputs are supplied.

## Explicit native-control subset

`pluto_torch/constrained_controls.py` defines `openbw-pluto-subset-v1`: a cap-one native-ID controller with no-op, single selection (argument227), ground right-click, unit right-click, stop and hold. Selectable units are healthy completed own SCVs/grounded Command Centers; issued commands are limited to selected SCVs and observable resources/own supported targets. Training remains disabled because original availability and secondary-order predicates are not fully supplied/validated. This is neither original Pluto control semantics nor human input simulation.

The runner owns the four-frame delay. `apply` returns concrete worker commands and shifts model history. `confirm` requires all native acknowledgements, then records last issued commands; rejection raises rather than silently treating it as success. No-op/selection history actor sets are empty (v2 decoder returns before copying selection), unit-null responses shift history but emit no commands, and position action support is explicitly limited to 128×128 maps. Retained observation slot mapping supplies generation-bearing target IDs.

Independent review of `map_features.py` against `FUN_63fbb4c0` found no discrepancy in the implemented fog-gated bits, static footprint rectangle arithmetic, history bits, negative bullet coordinates or storm tiles. This remains static verification rather than game-backed DLL equality.

## Provenance and reload review

The trainer now rejects a declared trajectory base-weight digest that differs from the loaded release. Older fixtures without a digest remain usable but report `model_base_verified=false`, also retained in the adaptation checkpoint. The legacy trajectory interface label `pluto-original-v2` is an explicit alias for `pluto-original-experimental-v1`; it does not imply verified original gameplay. The constrained interface remains distinct.

Standalone checkpoint reload restores the manifest's eleven finite deployment-conditioning values instead of silently taking potentially different defaults from the export header. Tests exercise changed conditioning and interface preservation using a small parameter-source stub.

Observation assembly requires raw schema2 and validates nonnegative integer frames, player0/1, own-unit flags versus player, and controller history timestamps. Current real reset observations pass these checks. Independent rollout review identified the need to preserve attempted actions/receipts on failures and source/map/table hashes; these runner changes were delegated to the main agent.
