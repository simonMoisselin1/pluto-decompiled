# Global features checked against original DLL execution

> **Archived research report.** Paths and reproduction commands refer to the larger research checkout. This snapshot includes the inference code and selected measurements. See [what the results establish](../docs/insights.md) or [run the standalone checks](../docs/compatibility.md).

All **73,656 controlled cases** produce bit-identical 292-float global vectors
after correcting resource arithmetic. This compares **21,507,552 float32 values**
against original v2 DLL instructions, with maximum absolute error zero. It closes
a packing-arithmetic gap; it does not prove original live-game observation or
action-legality parity.

## The resource correction

Original builder `0x63fb0130` converts signed resource counts to float32, calls
the original log1p routine at `0x63fac0e8`, divides by the exact float32 constant
`5.2983174324035645` at `0x63fdcb30`, then stores the result as float32. Its x87
intermediate retains extra precision through log/division.

The earlier Python expression divided a Python log result by a NumPy float32
scalar. NumPy2 weak-scalar promotion rounded the log prematurely. The corrected
packer explicitly rounds the integer input to float32, uses the exact divisor
as a Python float, and rounds at the output array store. Python double precision
is sufficient for bit equality throughout this sweep; this is not a universal
claim about all x87 values or host FPU modes.

At 10,000 resources, original output is `1.7383707761764526`; the earlier packer
produced `1.7383708953857422`. A corrected-fixture baseline tested 12,216 cases:
**2,636 numeric mismatches**, maximum absolute error `4.76837158203125e-7`, and
**zero flag/layout mismatches**. That baseline is retained at
`artifacts/dll-global-oracle-baseline.json`, SHA256
`2424e1b6fec426d545098b32aa8a0fb24e84d106046cdd4d05100e2269a64481`.
The baseline packer is recoverable at commit
`6f0d39f002eea3b4722dd349dca8772d8d02e537`, with exact probe sources retained under
`artifacts/dll-global-baseline-sources/`.

An earlier fixture incorrectly wrote integer bits into the view's float32
build-order/race fields, following Ghidra's inferred `int*` type. Its resulting
tiny denormal values were a fixture error, not a model bug. That run is retained
separately as `artifacts/dll-global-oracle-initial-fixture-error.json`; the quoted
baseline and final sweep both use correct float32 conditioning stores.
V2 onStart code at `0x63f85cd0` independently constructs the build-order mask as
float32 zeros/ones from a 32-bit bandit choice, supporting the boolean input API.

## Coverage and scope

| Family | Cases | What is checked |
| --- | ---: | --- |
| Resource sweep | 65,536 | Every mineral and every gas count 0–65,535, paired with a bijective gas permutation; not every possible pair |
| Boundaries and conditioning | 7,887 | All 12 player resource slots, float32 integer boundaries up to signed-int32 maximum, used/available sums 0–2,000, race-specific supply caps, each build-order bit, opponent race and 1,024 seeded combinations |
| Selected-unit fixtures | 233 | All 228 unit types plus burrow/cargo/production cases, with original enumeration, selection and capability branches |

Every vector slot is compared. **107 of 292 slots** have a nonzero example,
including all 20 action-type flags and 48 of 233 argument flags. The remaining
185 slots are zero-only in these fixtures; their nonzero branches are not claimed
covered. The six original filtered subunit types still produce null-row cases.

The global packer takes action/argument masks as inputs. This verifier reads the
original masks and passes them to Python, so their copy/layout is compared while
**mask legality is not independently verified**. Public availability bytes in the
selected-unit fixtures are explicit; unspecified prerequisite/tech state is
known zero. The separate UNBURROW check (`UNBURROW_SUPPORT.md`) independently
compares one actual worker/controller predicate with the original DLL.

The sweep creates **617 independent DLL instances**, bounding each fixture heap.
Original executable-page SHA256 remains
`cbf3249775bf7744bafe4d4f0e83758294c823f66a9d0c9d5142a759fa044821`;
pages are read/execute only and no feature/math function is replaced. The original
DLL SHA256 is
`603fea2f77a4b652f29b832c2977cf5bc9d83bbcb927febd04499220020ce3bc`.
Only CRT memory/allocation/locking imports and the disclosed single-thread
configuration are supplied. No invalid native memory access occurred. The sweep
uses x87 control word `0x037f`; original game-host FPU settings remain unverified.
Clipping-warning/stdio paths are not exercised.

Portable results (`DLL_GLOBAL_ORACLE.json`) retain every group count, input/output
stream hashes, source hashes, fixed-BW read intervals, enabled-flag coverage and
integrity checks. Unwritten mapped BW bytes mean deliberately empty fixture state.
This is not translation/capture of a running original StarCraft process.

## Training provenance and integration

The corrected producer declares
`global_numeric_profile=v2-resource-log-before-float32-store-v1`, separately from
the unit phase and Metal spatial-accumulation profiles. Run/batch metadata bind
it; resume rejects added, removed or changed profiles. Historical saved tensors
remain scoreable when their run and batch metadata agree. Continuing with new
arithmetic requires a deliberate new experiment.

The real-game PPO integration result and held-out returns are recorded separately
in the run report (`NATIVE_GLOBALS_PPO_RUN.json`) and
fresh-process verification (`NATIVE_GLOBALS_PPO_VERIFICATION.json`). Short opening
training does not establish competitive improvement.

That new head-only Metal run used both corrected feature profiles and the rebuilt
worker. It collected 128 real decisions and performed one optimizer update.
Fresh-process replay reproduces all behavior/value/bootstrap scores with zero
error and verifies 53 pointer bindings. Sampled driver allocation reached
2,195,537,920 bytes; the 25% allocator cap was set before GPU weights loaded.
No construction was requested. Held-out gathering returns again declined
96/88→88/72 (−8/−16), and no trained actor was promoted. CPU oracle work overlapped
part of this run, so its timings are not a controlled speed comparison.

## Reproduce

With the exact locally fetched DLL and optional CPU oracle dependencies:

```sh
.venv/bin/python -m pip install -e '.[oracle]'
.venv/bin/python scripts/dll_oracle/verify_globals.py \
  --output artifacts/my-global-oracle.json
.venv/bin/python -m pytest -q tests/test_dll_global_oracle.py tests/test_map_features.py
```

The verifier refuses to overwrite evidence, preserves comparison failures and
returns nonzero unless every tested vector is bit-identical. Focused tests also
inject mask corruption, nonfinite output and a failed instance audit at heap
rotation. None of these checks needs a GPU, game process or external service.
