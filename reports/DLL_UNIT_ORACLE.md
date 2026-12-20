# Original DLL unit packing and phase correction

> **Archived research report.** Paths and reproduction commands refer to the larger research checkout. This snapshot includes the inference code and selected measurements. See [what the results establish](../docs/insights.md) or [run the standalone checks](../docs/compatibility.md).

This retains the phase-correction proof and its recorded sources. The current
producer also corrects resource rounding and Matrix HP extraction; its later
scalar report (`UNIT_SCALAR_CORRECTIONS.md`) rechecks all 739 fixtures at tolerance 0.

The actual original Pluto v2 DLL enumerator and tensor builder now execute in a
bounded CPU emulator. Against **739 controlled legacy-memory fixtures**, the
corrected Python packer produces **bit-identical float32 continuous arrays** and
exact categorical/actor/target arrays. All 109 continuous feature indices are
nonzero in at least one case. This is a controlled packing proof, not a capture
from the original StarCraft game or proof of worker extraction/gameplay parity.

## Correction found by original code execution

The old packer calculated position phases with double-precision pi and retained
a high-precision angle through sine/cosine. Original DLL code passes float32
phases to `sincosf`, using these binary float32 constants:

| Constant | Value | v2 DLL address |
| --- | --- | --- |
| Position tau | 6.2831854820251465 | 0x63fdcb40 |
| Position base | 32.0 | 0x63fdcb3c |
| Heading step | 0.02454369328916073 | 0x63fdcb2c |

Heading is an unsigned byte in legacy BW memory; the worker's signed heading
must preserve the same byte before constructing the rounded phase. Both position
and heading phases now round exactly at the native float32 argument boundary.
The constants are independently exported in `v2-observation-tables.json`.

For example, at position (512,512), native feature77 is
`2.7975288503512274e-6`, while the previous ideal-double sine was effectively zero.
On the original 697-case baseline, **680 cases exceeded 1e-6**, with maximum
absolute difference `2.289414405822754e-4` at a deliberately extended coordinate.
Every baseline categorical/actor/target comparison matched exactly; the recorded
continuous failures were positional Fourier features77–108.

The baseline encoder is recoverable at commit
`dff0d7a93f24fa16a85e6b28e29414e680eeb678`. Its complete local report is
`artifacts/dll-unit-oracle-baseline.json`, SHA256
`2fa93ca7da5920c7e6c4140b904d6b6f0f52aef733b72898683a2270b514df56`, with exact probe sources retained under
`artifacts/dll-unit-oracle-baseline-sources/`. The final sweep expands the baseline
with 42 controller/production/upgrade/cargo/status cases. Its maximum continuous
error is **zero**, including signed-zero byte equality. A 1e-6 gate remains in the
verifier for future platforms; it separately requires finite values and equal
shapes. Invalid/NaN/infinite tolerances fail before original execution.

## Coverage and explicit limits

The sweep includes 228 unit-type fixtures, all 189 order IDs, all 256 heading
bytes, map/normalization coordinate boundaries, detected/undetected visibility
cases, own/enemy hidden lists, storm/nuke pseudo rows, Carrier and Reaver ammo,
Vulture mines, timers, carried resources, spores and hallucination.

Nonempty controller fixtures cover selection, all ten groups, each of four
history actor and target slots, and last-command age/order matching. Other cases
cover actual upgrade bytes, two queued units, the unusual current-child build
progress branch, incomplete buildings, resources, blindness, parasites, hidden
transported units, cargo space, unpowered Protoss buildings, research and upgrades.

Six unit-type fixtures (4,6,18,24,26,31) are filtered by the original enumerator,
so they compare only a null row; do not describe every type as a retained unit.
The 739 cases contain 729 retained real-unit rows plus null/pseudo rows. A feature
having a nonzero example does not establish all its conditional branches.

The Python packer consumes original enumerator entries and explicit semantic
fields corresponding to the controlled structs. This isolates packing arithmetic;
it does **not** independently verify OpenBW unit ordering, visibility filtering,
transport extraction, upgraded metadata or history maintenance. Public type
metadata is read from original DLL tables, not inferred from model outputs.
Unwritten BW bytes deliberately mean an empty fixture state. These inputs are
not substituted for missing fields from a live game.

## Execution integrity

Every independent instance uses the pinned DLL SHA256
`603fea2f77a4b652f29b832c2977cf5bc9d83bbcb927febd04499220020ce3bc`.
The original controller constructor at `0x63fd11a0` runs first; it independently
confirms default capacity **768** at controller+0x2a4. Unit enumeration runs at
`0x63fb3fc0`, and the tensor builder at `0x63fb0130`.

Original executable pages are read/execute only. Before/after executable-section
SHA256 remains `cbf3249775bf7744bafe4d4f0e83758294c823f66a9d0c9d5142a759fa044821`.
No feature or math function is hooked. The runtime supplies only CRT memory,
allocation and locking imports. The MinGW thread-runtime flag at `0x63fd434c` is
set to zero because there are no host threads; original CRT mutex paths are not
needed in this sandbox. This override is disclosed rather than described as an
unmodified process environment.

The main sweep uses x87 control word `0x037f`. A focused fixture also matches
under `0x027f`; the original StarCraft host FPU configuration remains unverified.
Clipping-warning/stdio runtime paths are intentionally unsupported. A preliminary
invalid fixed-HP fixture triggered that path; the error is retained in
`artifacts/dll-unit-oracle-initial-error.json`. Realistic type-specific half-max
HP avoids that invalid fixture. This is not coverage of every arbitrary malformed
unit state.

Portable evidence (`DLL_UNIT_ORACLE.json`) links the complete per-case results and
BW read intervals by hash. [Spatial evidence](DLL_SPATIAL_ORACLE.md) independently
checks 3,064 map cases and over100 million cells against the original spatial code.
Both leave complete game-observation parity false.

## Real game/training integration

At this proof's recorded source revision, the producer declares `v2-float32-trigonometric-phases-v1` in rollout and run
metadata. Resume rejects a changed/added/removed profile rather than mixing
arithmetic silently. Saved-run verification binds batch and run profiles. Older
archives that both omit the field remain independently scoreable; continuing
with changed feature arithmetic requires a deliberate new experiment.

A new head-only human-building PPO run, `human-build-f32-phase-mps-20261029`, used
the corrected producer, original standalone actor and real native game transitions.
It trained 128 decisions in one cached epoch, under a25% Metal allocation cap.
The run took35.798 seconds after model loading; the update took0.0691 seconds,
and sampled driver allocation reached2.196 GB. These are one-run timings, not a
controlled speed comparison or full-policy throughput.

A fresh process reproduces all128 behavior probabilities, critic values and
bootstraps with **zero error** and verifies53 pointer/picker bindings. The actor
head and fresh critic update, saved snapshots and profile metadata are exercised.
The rollout had zero support violations/raw-ID fallbacks. No construction was
requested during this short episode.

Two held-out greedy opening returns declined from96/88 resources to88/72
(**−8/−16**). This is not a claimed strength gain or diagnosis of the phase fix;
the experiment changed action-head weights after the correction and has only two
evaluation seeds. Original standalone weights remain unchanged and no trained
actor was promoted for gameplay. See saved-run verification (`F32_PHASE_PPO_VERIFICATION.json`).

## Reproduce

Install the optional CPU oracle dependencies and use the locally fetched DLL:

```sh
.venv/bin/python -m pip install -e '.[oracle]'
.venv/bin/python scripts/dll_oracle/verify_units.py \
  --output artifacts/my-dll-unit-details.json
.venv/bin/python scripts/dll_oracle/compact_report.py \
  artifacts/my-dll-unit-details.json --output reports/my-dll-unit-summary.json
.venv/bin/python scripts/dll_oracle/verify_spatial.py \
  --output artifacts/my-dll-spatial-details.json
.venv/bin/python scripts/dll_oracle/compact_report.py \
  artifacts/my-dll-spatial-details.json --output reports/my-dll-spatial-summary.json
```

The complete reports retain per-case comparisons, source-defined fixture
provenance, read intervals and failures. The spatial report also retains input
and output hashes. Portable summaries retain complete-report hashes and gate results.
Commands refuse to overwrite evidence. These tests need no GPU, Windows, game
process or external service. They do not replace original live-frame capture.
