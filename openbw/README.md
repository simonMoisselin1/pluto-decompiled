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

## 2. Start the Pluto PyTorch inference server

```sh
python3 openbw/serve.py --weights /path/to/pluto_weights.bin --device auto
```

Once the 342M-parameter model finishes loading, `serve.py` prints the exact
environment variables for the module:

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

## Notes and limitations

- **Reconstructed controller + FP32 PyTorch model:** This runs the dequantized
  FP32 PyTorch reconstruction of Pluto 2.0 driven by the open-source BWAPI
  controller in `openbw/controller/`. It is not the closed-source INT8 Windows
  executable.
- **Opponent compatibility:** This lets OpenBW-native bots play against Pluto.
  It does **not** load unmodified Windows BWAPI `.dll` bots into OpenBW.
- **Licenses:** `openbw/controller/vendor/` includes the BWAPI LGPL / GPL
  notices applicable to the BWAPI interface.
