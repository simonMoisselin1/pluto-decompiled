[Overview](../README.md) · [Architecture](architecture.md) · [Porting guide](compatibility.md) · [Insights](insights.md)

# Code guide

For a first read, start with [the 37-case generator](../pluto_torch/fixtures.py), follow one call through [the model](../pluto_torch/model.py), then see how [the comparison script](../scripts/reference_suite.py) carries state. The tables below cover every Python module and script in this snapshot.

## Inputs and transport

| Module | Responsibility | What to inspect when results differ |
|---|---|---|
| [observation.py](../pluto_torch/observation.py) | `ControllerFeatures` and `encode_observation` join raw observations with controller history. The result keeps tensors, slot IDs and frame together. | Check schema version, frame alignment, unit order and selection profile. |
| [unit_features.py](../pluto_torch/unit_features.py) | `derive_overlaps` computes effect geometry. `encode_unit` and `encode_pseudo` build rows. `pack_units` assigns slots and masks. | Compare categorical IDs first, then continuous channels and the two masks. |
| [map_features.py](../pluto_torch/map_features.py) | `pack_globals` normalizes player information. `pack_spatial` builds padded tile grids from terrain, visibility, effects and position history. | Check integer supply rounding, visible fields and the initial neutral layout. |
| [fixtures.py](../pluto_torch/fixtures.py) | `reference_cases` uses seed 16491 to generate a fixed sequence of observation/action pairs. | Preserve the random draw order and the 1, 4, 17, 128 row cycle. |
| [protocol.py](../pluto_torch/protocol.py) | `encode_request` writes one request. `decode_output` reads the handshake and all response records. | Check byte order, field widths and the variable opening-data length. It does not launch the engine. |

## Network and action selection

| Module | Responsibility | Key boundary |
|---|---|---|
| [model.py](../pluto_torch/model.py) | Defines `Observation`, `Action`, `RecurrentState`, `PolicyOutput` and `PlutoModel`. Implements the actual forward pass. | One environment per call. Pass the returned state into the next call. |
| [constraints.py](../pluto_torch/constraints.py) | `PolicyConstraints` adds viewport, argument and conditional tile restrictions. `blocks` rearranges a tile mask into 64 × 256 choices. | Leave constraints unset for the native fixture comparison. |
| [human_ui_state.py](../pluto_torch/human_ui_state.py) | Defines the optional human-interface identifier and adapter metadata. | A policy with the adapter enabled needs explicit UI state. The released policy runs without it. |
| [quantization.py](../pluto_torch/quantization.py) | `quantize_rows_u8` computes per-row scale and zero point. `fake_quantize_rows_u8` simulates activation rounding. | Weight decoding lives in `weights.py`. This module simulates activation effects without implementing native integer matrix multiplication. |
| [devices.py](../pluto_torch/devices.py) | `float64_tensor` keeps probability normalization in double precision. `synchronize` waits for CUDA or Metal work. | Metal moves the double-precision calculations to CPU. Synchronize before timing GPU work. |

### Reading model.py by task

| Question | Follow these functions in order |
|---|---|
| Which generation did I load? | `model_generation` → `validate_generation_header` for explicit checks → `PlutoModel.__init__` for registration |
| How does a unit see the map? | `encode` → `scatter` → 32 × 32 gather → `attend` |
| Why did the score change at this step? | `initial_state` → `recurrent` → `slow_tick` → `solo_win_head` in `forward` |
| Where did this action probability come from? | `forward` → nested `choose` → `_argument_table` or target/position branches → sum of active log probabilities |
| How is a tile selected? | `position_logits` with no block → choose block → `position_logits` with that block → choose tile |
| Where can I compare intermediate values? | `trace` in `encode`, `recurrent` and `forward`. See the [diagnostic example](compatibility.md#locate-the-first-mismatch). |

## Weights and persistence

| Module | Responsibility | When to use it |
|---|---|---|
| [__init__.py](../pluto_torch/__init__.py) | Exposes `WeightContainer` at the package root. | Inspect release tensors with NumPy. |
| [weights.py](../pluto_torch/weights.py) | Opens the PLWB container, validates metadata and decodes arrays. `scale_axis` handles special GRU matrices. | Inspect one named tensor, parameter counts or dequantization. |
| [checkpoint.py](../pluto_torch/checkpoint.py) | `load_official_binary` checks the file digest and generation. Other functions save or restore models and parameter adaptations. | Prefer the checked loader when comparing releases. A saved PyTorch model has a different format from PLWB. |
| [checkpoint_io.py](../pluto_torch/checkpoint_io.py) | `file_sha256` streams large files. `publish_latest` clones or copies a checkpoint and publishes it atomically. | Relevant to checkpoint storage and integrity, outside the per-decision path. |

## Commands and data

| Script | Needs | Reads and writes |
|---|---|---|
| [check.py](../scripts/check.py) | Python standard library | Reads a v4 response stream and [expected.csv](../fixtures/expected.csv). Prints peak errors and exits unsuccessfully on failure. |
| [export_fixtures.py](../scripts/export_fixtures.py) | NumPy | Regenerates the requests from the [case manifest](../reports/coverage-fixture.json) and seeded draws. Reconstructs responses from native scores and the [handshake](../references/v2-launch-handshake.json). Rewrites the four fixture files. |
| [reference_suite.py](../scripts/reference_suite.py) | PyTorch, plus release weights for comparison | `generate` writes requests and a case manifest. Comparison runs the model and writes a new JSON report under `reports/`. |

The [release header](../references/v2-header.json) lists shapes, deployment features and configuration. The [observation tables](../references/v2-observation-tables.json) contain recovered constants including footprints. Neither file contains the trained parameter arrays.

## OpenBW BWAPI module and server

See [openbw/README.md](../openbw/README.md) for build and launch instructions.

| File | Responsibility | Notes |
|---|---|---|
| [openbw/module.cpp](../openbw/module.cpp) | POSIX OpenBW `BWAPI::AIModule` (`FullPluto.so` / `FullPluto.dylib`). | Supports Terran, Zerg and Protoss; speaks `PTB1` + `PLO1` v4 + `MSK1` over loopback TCP. |
| [openbw/controller/](../openbw/controller/) | Clean-room C++ BWAPI observation capture, virtual selection, legality masks and command execution. | Zero ML dependencies; compiles directly against OpenBW's `BWAPI.h` and `libBWAPILIB`. |
| [openbw/build.py](../openbw/build.py) | Compiles `openbw/controller/` + `openbw/module.cpp` into `libpluto_openbw.a` and `FullPluto.so`/`.dylib`. | Writes `build-receipt.json`; supports optional `--openbw-terrain-cache`. |
| [openbw/serve.py](../openbw/serve.py) | Loopback TCP inference server backed by `PlutoModel.from_release`. | Stays alive across sequential games, resetting recurrent state per connection. |

## Tests by concern

- **Loading and numerics** — [container decoding](../tests/test_weights.py), [generation checks](../tests/test_model_generations.py), [activation rounding](../tests/test_quantization.py).
- **Features** — [unit rows and effects](../tests/test_unit_features.py), [map and global inputs](../tests/test_map_features.py).
- **Interfaces** — [wire records](../tests/test_protocol.py), [conditional masks and positions](../tests/test_constraints.py), [OpenBW module builder and TCP bridge](../tests/test_openbw_bridge.py).

Use `python3 -m pytest -q -rs` to see which tests require external artifacts. A skipped test provides no evidence for that case.
