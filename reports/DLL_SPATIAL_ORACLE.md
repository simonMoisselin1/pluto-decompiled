# Original DLL spatial packing: controlled-memory execution proof

> **Archived research report.** Paths and reproduction commands refer to the larger research checkout. This snapshot includes the inference code and selected measurements. See [what the results establish](../docs/insights.md) or [run the standalone checks](../docs/compatibility.md).

The original v2 DLL function at **0x63fbb4c0** and `pack_spatial` produced **byte-identical spatial grids in all 3,064 cases**. The comparison covered 100,401,152 output cells across the uint16 spatial-bit grid and uint8 static grid, including all zero-padded cells. The complete CPU-only run took 12.47 seconds.

This executes the original PE32 instructions through Unicorn 2.1.4 against explicit synthetic BW memory. It is stronger evidence for the spatial packing arithmetic than a decompiler review. It is **not** a capture from a running original StarCraft game and does not establish complete observation, model, action-interface, or full-game parity.

## Coverage

| Case family | Cases | Scope |
| --- | ---: | --- |
| Exhaustive terrain words | 48 | Every uint16 terrain word, for each of four visibility/exploration combinations and players 0, 3, 7: 786,432 terrain cells |
| Exhaustive fog byte pairs | 32 | Every one of the 65,536 visibility-byte/exploration-byte pairs, separately for every player 0–7: 524,288 terrain cells |
| Map dimensions | 263 | Every width 1–128 at height 1, every height 1–128 at width 1, plus large/square/asymmetric boundary sizes including 128×128 |
| History positions | 57 | Each of four independent slots; negative, tile-boundary, out-of-map and signed-int32-extreme coordinates; all slots on one tile |
| Signed bullets and storms | 2,312 | Both storm states for the Cartesian product of 34 signed coordinate boundary values, including −32768/32767, −32/−31, 31/32, and storm radius/tile edges |
| Mixed bullet vectors | 8 | Zero through 1,024 bullets, duplicates/overlap, mixed storms, combined history bits |
| Initial neutral classification | 228 | Every valid unit type 0–227 as an initial owner-11 neutral, using the original classification and footprint tables |
| Neutral footprints | 112 | Resource and building types, different owners, negative/partial/out-of-map rectangles and signed-position extremes |
| Cached initial layout | 4 | Original resources/buildings remain after live neutral removal or replacement; current terrain-cliff bits still change |

The default fixtures are unexplored and invisible to the chosen player. Static initial resource/building footprints therefore also agree under fog. Dynamic occupancy and creep remain fog-gated. The fog-mode byte is **1**, matching the packer's fog-filtered input contract; fog-disabled semantics are not covered.

## Original code and explicit inputs

The source DLL SHA-256 is `603fea2f77a4b652f29b832c2977cf5bc9d83bbcb927febd04499220020ce3bc`. Across all **342 independent DLL instances**, the executable-section SHA-256 stayed `cbf3249775bf7744bafe4d4f0e83758294c823f66a9d0c9d5142a759fa044821`. Executable pages were read/execute only; no feature or math function was replaced. The runtime supplies only CRT allocation/memory/locking imports and a single-thread synchronization configuration. No invalid memory access occurred.

The original controller constructor runs before using its history storage at controller+0x134. The view contains the explicit player, fog byte, dimensions and bullet-vector pointers. Tile visibility/exploration bytes and terrain flags, linked neutral CUnit records, bullet entries and history positions are deliberately written into fixture memory. Both output strides are 128, and buffer guards are checked after every call.

The native code recorded 3,107,010 reads in the fixed BW address region; their intervals were only `0x628430..0x628434` (neutral-list head) and `0x6d1260..0x6d1264` (tile-array pointer). Pointed-to fixture objects live in separately allocated, explicitly populated memory. Unwritten mapped BW bytes mean a **known-empty fixture state**, not unknown or unavailable live game state.

Neutral-building predicates and dimensions come from original DLL tables; independently exported footprint values were checked against all 228 original table entries. This isolates classification/rectangle arithmetic but does not prove that the game worker extracts corresponding unit fields correctly. Fresh DLL instances isolate independent initial layouts; no cached flag or original executable byte is patched to reset them.

## Reproduction and remaining boundary

Run from the repository root with the verified DLL and optional oracle dependencies available:

```sh
.venv/bin/python -m pip install -e '.[oracle]'
.venv/bin/python scripts/dll_oracle/verify_spatial.py \
  --output artifacts/my-spatial-details.json
.venv/bin/python scripts/dll_oracle/compact_report.py \
  artifacts/my-spatial-details.json --output reports/my-spatial-summary.json
```

The verifier refuses to overwrite an existing report. For another run, pass a new `--output` path. A mismatch or execution error exits unsuccessfully and preserves a report with the failing case, differing cells, hashes and executable-integrity audit. The portable JSON summary (`DLL_SPATIAL_ORACLE.json`) records source hashes, group gates and aggregate runtime audits, plus a hash of the complete local report at `artifacts/dll-spatial-oracle-final.json`. The complete report retains every case and per-instance audit.

The remaining integration boundary includes obtaining identical live game inputs, extracting/filtering bullets and neutrals, maintaining controller history and episode resets, and feeding the complete original observation builder. Those require separate evidence. No training or GPU work was performed for this proof.
