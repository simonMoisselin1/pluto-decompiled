[Overview](../README.md) · [Architecture](architecture.md) · [Modules](modules.md) · [Porting guide](compatibility.md)

# What the measurements tell us

The best diagnostic in this repository is the **first decision where two engines disagree**. A single maximum error hides whether the problem started in input packing, memory or an action-specific calculation.

## 1. A matching win score can hide a broken policy

The [native sequence](../fixtures/expected.csv) has 37 decisions but only five distinct FP32 win scores. They line up with the slow-memory updates.

| Decisions | FP32 win score | First request byte |
|---|---:|---:|
| 0–7 | 0.00824147 | 0 |
| 8–15 | 0.24713509 | 551,024 |
| 16–23 | 0.40499580 | 1,102,048 |
| 24–31 | 0.34430364 | 1,653,072 |
| 32–36 | 0.40127471 | 2,204,096 |

The win head reads the slow cache. At step 0 that cache updates from the learned initial hidden vector. Even an incorrect first observation can leave the first win score unchanged. Check action log probabilities from the first step and check the win score again at step 8.

**Coverage gap.** Each slow layer has 256 slots. After five updates, 251 slots still contain their initial values. A longer test should reach step 2,048, where the 257th update evicts the first generated entry.

## 2. Position scoring deserves its own test

The four largest absolute log probability errors in the [saved reconstruction versus native FP32 run](../reports/coverage-coverage-fp32.bin.json) are exactly the four decisions that use the position head.

| Step | Kind | Forced position | Absolute error |
|---:|---:|---:|---:|
| 12 | 12 | 0 | 0.00013379 |
| 6 | 6 | 16,383 | 0.00005244 |
| 5 | 5 | 16,383 | 0.00002928 |
| 15 | 15 | 0 | 0.00001193 |

All four pass the 0.001 limit. This small sample motivates a targeted test. It cannot identify the cause. Position choices add separate block and tile log probabilities, plus a spatial crop and unit corrections. Compare those terms individually before adjusting tolerances.

**A blind spot in these fixtures.** The only forced positions are opposite corners. Both 0 and 16,383 also have the same value in plain row-major order. An incorrect coordinate conversion could pass those two examples. Test (16, 0) → 256 and (0, 16) → 2,048 to distinguish the encodings.

## 3. Quantization changes the comparison

The following comparisons use the same synthetic sequence. The first measures reconstruction accuracy. The second measures how far two native backends differ.

| Compared outputs | Max absolute joint log probability difference | Max absolute win difference |
|---|---:|---:|
| Saved PyTorch run vs native FP32 | 0.00013379 | 0.000000328 |
| Native INT8 vs native FP32 | 0.144909 | 0.029497 |

The biggest native log probability gaps are at decisions 6, 7 and 17. Those exercise a position, a unit target and an argument-only action respectively. For an INT8 port, start with the native INT8 columns. Comparing only to FP32 can make even the released INT8 implementation appear to fail.

Both paths can start with quantized weights. [Weight decoding](../pluto_torch/weights.py) applies scales along axis 1 for `gru.W_hq` and `gru.w_out_*`, otherwise axis 0. [Activation quantization](../pluto_torch/quantization.py) separately rounds intermediate values. Check these two operations independently, especially for square matrices where a wrong axis still fits the shape.

## 4. Where to start profiling a GPU port

The [header](../references/v2-header.json) lists 275 tensors with **342,442,881 parameters**. Grouping tensor names by the prefix before the first dot gives the following inventory.

| Prefix | Parameters | Share |
|---|---:|---:|
| `gru` including slow memory | 203,723,136 | 59.5% |
| `encoder` | 56,633,088 | 16.5% |
| `solo_win_head` | 22,818,816 | 6.7% |
| All other prefixes | 59,267,841 | 17.3% |

The FP32 parameter arrays occupy about 1.28 GiB. Each player's slow cache adds 4 MiB, plus 16 KiB for the hidden vector. Share the weights across players and keep memory separate. Parameter count alone cannot predict latency. Profile slow-update steps separately and vary the unit count.

One optimization worth testing is to reuse the win score between slow ticks during evaluation with fixed weights. Its input is unchanged. The action head still needs a fresh forward pass. The current implementation recomputes both.

## 5. What remains unverified

| Evidence | What it checks | What can still go wrong |
|---|---|---|
| [Global](../reports/DLL_GLOBAL_ORACLE.md), [unit](../reports/DLL_UNIT_ORACLE.md) and [spatial](../reports/DLL_SPATIAL_ORACLE.md) reports | 73,656 global cases, 739 unit cases and 3,064 spatial cases against controlled DLL inputs | Live field extraction, timing, fog, ordering and controller history |
| [Forced decisions](../fixtures/expected.csv) | Scores for all 20 kinds on one recurrent trajectory | Other legal choices, full distributions, sampling behavior and long games |
| [Observation audit](../reports/V2_OBSERVATION_AUDIT.md) | Historical findings on game integration | End-to-end play and playing strength |

The [PDF](Pluto-2.0-inference.pdf) and saved JSON record separate CPU measurements with slightly different peak errors. The tables here use the checked-in JSON and CSV. For engine validation use the native scores, which are stored at full precision.

## Reproduce the comparison

Run from the repository root with Python's standard library.

```python
import csv
import json
from pathlib import Path

with open("fixtures/expected.csv") as f:
    rows = list(csv.DictReader(f))
for metric in ("log_prob", "win"):
    gaps = [abs(float(r["fp32_" + metric]) - float(r["int8_" + metric])) for r in rows]
    print(metric, "peak", max(gaps), "first at", gaps.index(max(gaps)))
run = json.loads(Path("reports/coverage-coverage-fp32.bin.json").read_text())
for row in sorted(run["rows"], key=lambda r: -r["lp_abs_error"])[:4]:
    print(row["step"], row["action"]["kind"], row["lp_abs_error"])
```
