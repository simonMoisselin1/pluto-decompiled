[Overview](../README.md) · [Architecture](architecture.md) · [Modules](modules.md) · [Insights](insights.md)

# Porting and validating an engine

Choose a comparison before you start. Testing a new engine against existing scores requires only the fixture files and Python. Testing the PyTorch implementation also requires weights.

## Replay the bundled sequence

1. Initialize a fresh v2 state. Read [requests.bin](../fixtures/requests.bin) sequentially. The file contains 37 requests with no outer header.
2. Use the supplied action on every step. Compute its joint log probability and the win score. Retain the returned state. A CSV offset lets you inspect a request, but replay from zero to reproduce its memory.
3. Write one v4 handshake and 37 response records. Compare against the matching backend in [expected.csv](../fixtures/expected.csv).

```sh
# Verify the checker and bundled reference first
python3 scripts/check.py fixtures/fp32.bin

# Replace this path with your engine's FP32 response stream
python3 scripts/check.py your-responses.bin
```

[check.py](../scripts/check.py) requires matching forced actions, finite scores and exactly 37 records. It checks the v4 signature and skips the variable opening data. It does **not** validate the engine label or weight identity. Confirm those separately.

| Metric | FP32 pass condition across all 37 rows |
|---|---|
| Maximum absolute joint log probability difference | < 0.001 |
| Maximum absolute win score difference | < 0.0001 |

These are local regression limits. For INT8, compare the `int8_win` and `int8_log_prob` columns or [int8.bin](../fixtures/int8.bin) directly. The checker always targets FP32.

## Request layout

All fields are little-endian and arrays use C order. Let N be the number of rows including the null slot, from 1 to 768 for this model. A request takes **50,653 + 486 × N bytes**. See [encode_request](../pluto_torch/protocol.py).

| In stream order | Type and shape | Bytes |
|---|---|---:|
| N, width, height, forced flag | Three int32 and one uint32 | 16 |
| Kind, argument, position, unit | Four int64 | 32 |
| Categorical rows | int64[N, 6] | 48N |
| Continuous rows | float32[N, 109] | 436N |
| Unit mask A then B | Two uint8[N] arrays | 2N |
| Kind mask then argument mask | uint8[20], uint8[233] | 253 |
| Globals | float32[292] | 1,168 |
| Map bits | uint16[128, 128] | 32,768 |
| Static grid | uint8[128, 128] | 16,384 |
| Recent action kinds | int64[4] | 32 |

The first request has N = 1, so the next header begins at byte 51,139. Both grid dimensions are 128. Wire targets use −1 for null, then 0 for slot 1. For a position, split the token using `coarse, fine = divmod(position, 256)`. The tile is `x = 16 * (coarse % 8) + fine % 16`, `y = 16 * (coarse // 8) + fine // 16`.

### Which generation?

| Header label | Tensors | Globals on wire → projection | GRU attention heads × width per head | Slow slots |
|---|---:|---|---|---:|
| `md07x02_cog2026_2578600_int8mv` | 269 | 292 → 292 | 8 × 64 | 128 |
| `v2.0 md09b_1331000` | 275 | 292 → 303 | 16 × 64 | 256 |

For v2 append `deploy_lambda.features` from [the header](../references/v2-header.json) in order before `global_proj.0`. The six extra normalization tensors affect recurrent queries and keys. Changing only the global width cannot convert a CoG implementation into v2. The response layout below applies to v2.

## Response layout

Read the 144-byte `PLO1` header. The first 24 bytes use `<4sIIIq` for magic, version, cadence, maximum units and weight version. The label occupies bytes 24–71 and the engine name 72–135. Read the uint32 opening length at byte 136 and skip the reserved word at 140. The first record starts at **144 + opening length**.

The [captured handshake](../references/v2-launch-handshake.json) has 3,991 opening bytes. Each bundled response file therefore has 4,135 header and opening bytes plus 37 × 40 bytes, for **5,615 bytes** total.

Each record uses `<qqqqff` for kind, argument, position, unit, **win first**, then joint log probability. This reads the first native response without any dependencies.

```python
from pathlib import Path
import struct

data = Path("fixtures/fp32.bin").read_bytes()
start = 144 + struct.unpack_from("<I", data, 136)[0]
print(struct.unpack_from("<qqqqff", data, start))
# (0, 0, -1, -1, 0.008241468109190464, -3.7614586353302)
```

## Run the PyTorch model

Use Python 3.11+ in a virtual environment from the repository root. Place your own release weights at `artifacts/v2.0/pluto/pluto_weights.bin`. Compare their SHA-256 with `weights_sha256` in the handshake metadata.

```sh
python3 -m pip install -e '.[dev]'
python3 -m pytest -q -rs
python3 scripts/reference_suite.py "$PWD/fixtures/fp32.bin" --backend fp32
```

The suite generates tensors from the fixed seed, scores the forced actions with one continuous state and writes `reports/coverage-fp32.bin.json`. The absolute path above bypasses the script's default `artifacts/` directory for the response file. Use `python3 scripts/export_fixtures.py` with NumPy to regenerate the bundled binary streams and CSV from the saved measurements. Regeneration overwrites those files.

## Locate the first mismatch

The following captures intermediate values for the second request while preserving the first update. The checked loader verifies the release hash and generation.

```python
import json
from pathlib import Path
import torch
from pluto_torch.checkpoint import load_official_binary
from pluto_torch.fixtures import reference_cases

meta = json.loads(Path("references/v2-launch-handshake.json").read_text())
model = load_official_binary(
    Path("artifacts/v2.0/pluto/pluto_weights.bin"),
    expected_sha256=meta["weights_sha256"], generation="v2.0",
).eval()
state = model.initial_state()
with torch.inference_mode():
    for step, (obs, forced) in enumerate(reference_cases()[:2]):
        model.debug_activations = {} if step == 1 else None
        result = model(obs, state, forced=forced)
        state = result.state
        print(step, result.action, float(result.log_prob), float(result.win))
    for name, value in model.debug_activations.items():
        print(name, tuple(value.shape))
model.debug_activations = None
```

Tracing copies tensors to CPU. Disable it before benchmarking. To explore free decisions, omit `forced` and pass `greedy=True`. That changes the question being tested.

| Symptom | First check |
|---|---|
| Second header is unreadable | Confirm 292 globals, both unit masks and the 48-byte request header. |
| First action score differs but the win score matches | Compare `act.input_proj`, `act.encoder_norm`, `act.gru.0` and `act.action_head` in order. The first win score uses initial memory. |
| Unit actions alone differ | Check the +1 slot conversion, mask A versus B, and null permission. |
| Only position actions differ | Compare `act.uat.coarse_add` and `act.fine_out`. Verify block order, locality and crop padding. |
| First drift at step 8 | Check that slow memory consumes the incoming hidden vector before the GRU. Inspect `act.gru.2`. |
| Stable action IDs but different scores | Forced IDs are inputs. Compare masked log-softmax terms, weight scale axes and activation quantization. |
