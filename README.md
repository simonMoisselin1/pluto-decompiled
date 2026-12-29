# Pluto 2.0 · How one decision works

Pluto is a StarCraft: Brood War bot. This repository reconstructs the part that turns **one player's observation and memory into an action, its log probability, a win score and updated memory**. The code targets `v2.0 md09b_1331000` and includes a replayable sequence of 37 decisions scored by the released engine.

[Download ZIP](https://github.com/simonMoisselin1/pluto-decompiled/archive/refs/heads/main.zip) · [Inference PDF](docs/Pluto-2.0-inference.pdf) · [Reference scores](fixtures/expected.csv)

## The big picture

```mermaid
flowchart TD
    A["Game snapshot + controller history"] --> B["Pack units, terrain, globals and masks"]
    B --> C["Observation"]
    F["Synthetic test cases"] --> C
    C --> D["Unit and map encoders"]
    C --> G["Globals and recent actions"]
    D --> R["Recurrent update"]
    G --> R
    S["Previous hidden state and slow memory"] --> R
    R --> P["Action type and conditional choices"]
    D --> P
    P --> O["Action and joint log probability"]
    R --> W["Win score from slow memory"]
    R --> N["State for the next decision"]
```

The model can **choose** an action or **score** an action you supply. The fixtures use the second mode. Two engines can then evaluate the same choice even when their random samplers differ. Every request still advances memory.

| I want to… | Start here |
|---|---|
| Follow a single decision from input to output | [Architecture and worked examples](docs/architecture.md) |
| Find the function responsible for a behavior | [Guide to every Python module and script](docs/modules.md) |
| Implement a compatible CPU or GPU engine | [Wire layout, validation and debugging](docs/compatibility.md) |
| Understand what the evidence supports | [Measured results and limitations](docs/insights.md) |
| Connect observations from a game | [Feature packing and controller inputs](docs/architecture.md#building-an-observation) |
| Play against Pluto in OpenBW | [Native OpenBW BWAPI module and inference server](openbw/README.md) |

## Try it without weights

Run from the repository root with Python 3.11+. The first command checks the bundled FP32 responses against the CSV. The second prints the decisions at which slow memory updates.

```sh
python3 scripts/check.py fixtures/fp32.bin
python3 - <<'PY'
import csv
with open("fixtures/expected.csv") as f:
    for row in csv.DictReader(f):
        if int(row["step"]) % 8 == 0:
            print(row["step"], row["offset"], row["fp32_win"])
PY
```

Expect zero error in the self-test. **This checks the recorded data and reader.** To test your own engine, replay [requests.bin](fixtures/requests.bin) from byte zero and pass its response file to [the checker](scripts/check.py). To run the reconstructed network, follow the [PyTorch instructions](docs/compatibility.md#run-the-pytorch-model).

## Three details that explain surprising results

- **292 values travel over the pipe, 303 reach the v2 projection.** The model supplies 11 constants from the weights header. Sending them over the pipe shifts the next field by 44 bytes.
- **The action changes while the win score holds still.** The action head sees the new hidden state every step. The win head reads a cache updated every eighth step, starting at zero.
- **A target of 0 refers to the first real unit slot.** The wire uses −1 for the null target. Position actions use a separate block-and-tile encoding.

## Scope and credit

This independent reconstruction draws on research checkout `57fda3b`, tscmoo's public Pluto release and [hwkim3330's earlier model notes](https://github.com/hwkim3330/pluto-re). The tests and tolerances are independent. The original authors did not supply or certify this source.

The repository covers inference, feature packing, and a native [OpenBW BWAPI module + inference server](openbw/README.md). Release weights, game binaries and training runs are excluded.
