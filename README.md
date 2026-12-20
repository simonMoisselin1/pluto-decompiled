# Pluto 2.0 standalone inference

[Read the four-page PDF](docs/Pluto-2.0-inference.pdf) · [Download everything as a ZIP](https://github.com/simonMoisselin1/pluto-decompiled/archive/refs/heads/main.zip) · [View all 37 expected outputs](fixtures/expected.csv)

This independent reconstruction targets the StarCraft Brood War policy `v2.0 md09b_1331000`. It includes the inference and feature code from our research checkout at `57fda3b`. The original authors did not supply source code or certify these tests. Bring your own release weights to run the PyTorch model.

## Check a standalone engine

1. Start a fresh game state. Feed [requests.bin](fixtures/requests.bin) to your engine in order. All 37 synthetic decisions specify a forced action. Score each one and carry state forward, including on step 0.
2. Compare your output with [fp32.bin](fixtures/fp32.bin) or [int8.bin](fixtures/int8.bin) for the corresponding backend. The CSV lists request byte offsets and full-precision native scores. The streams were reconstructed from saved runs and verified against the recorded SHA-256 digests.
3. For a v4 FP32 response stream, run the checker below with Python 3.11+. The first command is a self-test. The second checks your output.

```sh
python3 scripts/check.py fixtures/fp32.bin
python3 scripts/check.py your-responses.bin
```

The checker requires the same forced actions, finite scores, maximum absolute joint log probability error below 0.001 and maximum absolute win error below 0.0001. These are local regression limits. INT8 activation quantization changes scores. Compare that backend separately. Matching these scores leaves live observation packing, action sampling and playing strength untested.

## Porting notes

| Checkpoint | Wire globals | Projection input | Slow cache slots |
|---|---:|---:|---:|
| CoG 2026, step 2578600 | 292 | 292 | 128 |
| v2.0, step 1331000 | 292 | 303 | 256 |

Append the 11 values from [deploy_lambda.features](references/v2-header.json) once inside v2 inference. Sending 303 floats on the wire shifts the next field by 44 bytes. The [protocol implementation](pluto_torch/protocol.py) gives array order and exact types.

- [Global and spatial packing](pluto_torch/map_features.py) covers resources, supply, opening flags, masks and opponent race. See the [DLL comparisons](reports/DLL_GLOBAL_ORACLE.md) for rounding details.
- [Unit packing](pluto_torch/unit_features.py) and [observation assembly](pluto_torch/observation.py) describe the six categorical and 109 continuous channels. The [observation audit](reports/V2_OBSERVATION_AUDIT.md) explains remaining uncertainties.
- [Model and recurrent state](pluto_torch/model.py) initializes hidden state from learned gru.h0 and fills slow memory with learned null tokens. Update slow memory before the GRU at steps 0, 8, 16, 24 and 32. Keep a separate state per game and player.

## Run the reconstruction

Use Python 3.11+ in a virtual environment. Copy your own pluto_weights.bin to artifacts/v2.0/pluto/ first. The [handshake metadata](references/v2-launch-handshake.json) lists the expected weights hash.

```sh
python3 -m pip install -e '.[dev]'
python3 -m pytest -q
python3 scripts/reference_suite.py "$PWD/fixtures/fp32.bin" --backend fp32
```

To recreate the fixtures with NumPy alone, run `python3 scripts/export_fixtures.py`. The [PyTorch generator](pluto_torch/fixtures.py) shows how the synthetic cases were chosen. The reports preserve earlier measurements, so reconstructed CPU errors can differ slightly from the PDF. Use the native columns as your target. Some research notes refer to external experiment files. The game, executable, weights, training pipeline and private run directories are excluded.

Thanks to tscmoo for Pluto and to [hwkim3330/pluto-re](https://github.com/hwkim3330/pluto-re) for earlier model format research.
