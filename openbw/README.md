# Running Pluto 2.0 in OpenBW

Standard StarCraft: Brood War bots ship as 32-bit Windows DLLs compiled against
vanilla BWAPI (MSVC ABI), so they cannot be loaded directly into OpenBW without
recompiling or writing a BWAPI ABI shim.

This folder provides a **native OpenBW `BWAPI::AIModule`** (`FullPluto.so` on
Linux, `FullPluto.dylib` on macOS) built from a clean-room C++ BWAPI controller
(`openbw/controller/` + `openbw/module.cpp`) backed by a local PyTorch inference
server (`openbw/serve.py`) that loads the released `pluto_weights.bin`.

Any opponent bot compiled against OpenBW's BWAPI (`libBWAPILIB`) can play
against `FullPluto.so` / `FullPluto.dylib` in OpenBW.

## Prerequisites

1. **Python 3.11+ with PyTorch** (`pip install -e .` from the repository root).
2. **Released Pluto 2.0 weights** (`pluto_weights.bin` from tscmoo's public Pluto
   release; weights are not distributed in this repository).
3. **OpenBW + OpenBW's BWAPI** built locally (so you have `BWAPI.h` and
   `libBWAPILIB.so` / `libBWAPILIB.dylib` + `BWAPILauncher`).

## 1. Build `FullPluto.so` / `FullPluto.dylib`

Point `openbw/build.py` at your OpenBW BWAPI `include/` directory and the
directory containing `libBWAPILIB`:

```sh
python3 openbw/build.py \
  --includes /path/to/openbw-bwapi/bwapi/include \
  --bwapi-lib-dir /path/to/openbw-bwapi/build \
  --output build/openbw-pluto
```

This produces:
- `build/openbw-pluto/FullPluto.so` (Linux) or `FullPluto.dylib` (macOS)
- `build/openbw-pluto/libpluto_openbw.a`
- `build/openbw-pluto/build-receipt.json`

> **Optional speedup:** If you have the full OpenBW BWAPI source tree matching
> your `libBWAPILIB`, pass `--openbw-terrain-cache /path/to/openbw-bwapi/bwapi` to
> cache mini-tile walkability queries directly from OpenBW's `GameImpl`.

## 2. Start the inference server

`openbw/serve.py` supports **two backends** with the exact same `FullPluto.so`/`.dylib`:

### Option A — PyTorch FP32 (best on CUDA GPU or Apple Silicon MPS)

```sh
python3 openbw/serve.py --weights /path/to/pluto_weights.bin --device auto
```

### Option B — Original released `pluto_infer.exe` (best on CPU-only Linux via Wine)

If you have no GPU and want tscmoo's faster INT8 CPU engine (no PyTorch required),
point `--native-cmd` at `pluto_infer.exe` (with `pluto_weights.bin` in `--native-cwd`):

```sh
python3 openbw/serve.py \
  --native-cmd "wine64 /path/to/pluto_infer.exe" \
  --native-cwd /path/to/pluto-release-dir
```

`serve.py` automatically sets `BWRL_SHM=0`, strips the controller's `MSK1` footer
before piping standard v4 requests to `pluto_infer.exe`, and spawns a fresh
process per game so recurrent memory resets cleanly.

Once ready, `serve.py` prints the exact environment variables for `FullPluto`:

```text
[pluto-openbw] ready on 127.0.0.1:54321 (model=v2.0 md09b_1331000, device=cuda)
export PLUTO_TORCH_HOST=127.0.0.1
export PLUTO_TORCH_PORT=54321
export PLUTO_TORCH_TOKEN=<64-hex-token>
```

By default `serve.py` stays running across multiple games, resetting Pluto's
recurrent state on every new connection. Pass `--once` to exit after a single
game, `--greedy` for deterministic argmax actions, or `--token <64-hex>` to use
a fixed token.

## 3. Launch a match in OpenBW

Export the printed `PLUTO_TORCH_PORT` and `PLUTO_TORCH_TOKEN` in the environment
of Pluto's OpenBW process and point OpenBW's `BWAPILauncher` (or `bwapi.ini`
`ai =` entry) at `build/openbw-pluto/FullPluto.so` (or `.dylib`).

Optional environment variables read by `FullPluto`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `PLUTO_TORCH_HOST` | `127.0.0.1` | IPv4 address of `openbw/serve.py` |
| `PLUTO_TORCH_PORT` | *(required)* | TCP port printed by `openbw/serve.py` |
| `PLUTO_TORCH_TOKEN` | *(required)* | 64-character hex auth token |
| `PLUTO_TRACE_PATH` | `pluto_openbw_trace.log` | Per-game decision and timing trace |
| `PLUTO_RELEASE_RESIGN` | `0` | Set to `1` to enable release-style `gg` resignation (`win <= -0.9` for 240 frames after frame 5760) |

## Controller architecture (`openbw/controller/`)

`FullPluto` uses a clean-room C++ BWAPI controller with no ML dependencies. It
communicates with `openbw/serve.py` over loopback TCP using the `PTB1` + `PLO1`
v4 wire protocol (plus the `MSK1` spatial/target mask footer):

```text
BWAPI::Game* -> openbw/controller/ -> loopback TCP (v4 + MSK1) -> openbw/serve.py (PyTorch)
BWAPI orders <- openbw/controller/ <- 40-byte action response  <- PlutoModel
```

| Layer | Files | Responsibility |
| --- | --- | --- |
| **BWAPI capture** | `bwapi_adapter.*`, `bwapi_approx_game.*`, `bwapi_approx_capture.*`, `bwapi_category_capture.*`, `bwapi_owner_normalize.h`, `gas_worker_tracker.h`, `retail_terrain_cache.h` | Reads units, fog/creep/walkability, production queues, worker cargo/refinery state, and legal action/argument masks from `BWAPI::Game*` (plus optional `OpenBwTerrainCache`). |
| **Feature packing** | `observation_assemble.*`, `unit_category.*`, `unit_continuous.*`, `pseudo_unit.*`, `global_features.*`, `spatial_features.*`, `opening_identity.h` | Packs game state into Pluto's 6 categorical + 109 continuous unit features, 292 globals, 128×128 `map_bits` / `map_static`, and 4-step history. |
| **Virtual controller & legality** | `virtual_controller.*`, `retained_order.*`, `build_support.*`, `train_capacity.h`, `cancel_action.h`, `attack_target.h`, `untargeted.h`, `action_tables.h` | Tracks virtual selection, control groups, retained action intent, 5-slot production caps, build/land site masks, and cancel/attack/repair eligibility. |
| **Wire & cadence** | `pluto_wire.*`, `request_builder.*`, `decision_cadence.*` | Enforces the 6-frame decision cadence and serializes/validates v4 + `MSK1` requests and 40-byte responses. |
| **Command execution** | `command_decode.*`, `bwapi_command_executor.*` | Decodes `(kind, argument, position, unit)` into BWAPI orders (move, attack, build, morph, spells, patrol, nuke, cancel, unload, etc.). |

### BWAPI fidelity & edge cases already handled

Several subtle BWAPI-vs-engine mismatches that break policy play are already
handled in `openbw/controller/`:

- **Stable unit row order:** Ranks newly sighted units by public state and
  keeps a persistent ordinal across frames rather than relying on OpenBW's
  pointer-ordered unit sets (`virtual_controller.h`, `bwapi_adapter.cpp`).
- **Neutral owner ID normalization:** Maps BWAPI's `-1` neutral player ID to
  Pluto's expected `11` in observations while preserving raw BWAPI IDs for live
  target checks (`bwapi_owner_normalize.h`).
- **Spell pseudo-units:** Synthesizes the non-unit rows for **Psionic Storm**
  and **Nuclear Strike dots** expected by Pluto's unit encoder
  (`pseudo_unit.cpp`).
- **5-slot production queue caps:** Masks train actions when all five queue
  slots are occupied (`train_capacity.h`).
- **Gas workers & cargo bits:** Tracks workers hidden inside refineries and
  matches Pluto's native `CUnit` worker cargo bit layout
  (`gas_worker_tracker.h`, `bwapi_approx_capture.cpp`).
- **Production links & build timers:** Reads each observed unit's own build
  timer and fixes public build-unit / trainee selection links
  (`bwapi_approx_capture.cpp`, `bwapi_adapter.cpp`).
- **Cancel disambiguation:** Maps generic Cancel actions cleanly to
  `cancelConstruction`, `cancelMorph`, `cancelAddon`, `cancelResearch`,
  `cancelUpgrade`, or `cancelTrain(-2)` based on unit state (`cancel_action.h`).
- **Attack-target & transport filtering:** Masks invincible unit types and sole
  self-targets out of `Attack Unit`, filters `ReturnCargo` per actor, and
  resolves owning transports for individual `Unload` orders
  (`attack_target.h`, `bwapi_command_executor.cpp`).
- **Build & landing support:** Uses a fast build-space check for Terran and
  falls back to OpenBW's `game->canBuildHere(...)` for Zerg (creep) and Protoss
  (pylon power); restricts building landing to visible BWAPI-legal tiles
  (`build_support.cpp`).
- **Creep-aware terrain caching:** Visible creep is encoded in `map_bits`
  (`0x20`), and `--openbw-terrain-cache` refreshes cached mini-tile walkability
  whenever creep changes (`bwapi_approx_game.cpp`).
- **Combat, globals & history fidelity:** Restores targeted spells, Patrol,
  Nuclear Strike, map-start neutral preservation, supply capacity/usage
  normalization, unit orientation, Maelstrom state, and retained action intent
  across the 4-step history (`bwapi_approx_game.cpp`, `global_features.cpp`,
  `retained_order.cpp`).

## Notes and limitations

- **Reconstructed controller + FP32 PyTorch model:** This runs the dequantized
  FP32 PyTorch reconstruction of Pluto 2.0 driven by the open-source BWAPI
  controller in `openbw/controller/`. It is not the closed-source INT8 Windows
  executable.
- **Opponent compatibility:** This lets OpenBW-native bots play against Pluto.
  It does **not** load unmodified Windows BWAPI `.dll` bots into OpenBW.
- **Licenses:** `openbw/controller/vendor/` includes the BWAPI LGPL / GPL
  notices applicable to the BWAPI interface.
