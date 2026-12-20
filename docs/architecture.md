[Overview](../README.md) · [Modules](modules.md) · [Porting guide](compatibility.md) · [Insights](insights.md)

# From observation to action

Imagine replaying decision 1 in [the reference sequence](../fixtures/expected.csv). The request has four unit rows and asks the model to score kind 1, argument 227 and unit 0. To reproduce the score you need the memory left by decision 0. The game itself plays no part in this replay.

## Building an observation

There are two entry points. [reference_cases()](../pluto_torch/fixtures.py) builds synthetic tensors and forced actions directly. For a game integration, [encode_observation()](../pluto_torch/observation.py) combines a schema-v2 snapshot with controller state, unit statistics, footprints and legal masks. It checks frame alignment, ownership and native enumeration before combining the following streams.

| Stream | What it represents | Where it enters the model |
|---|---|---|
| Unit rows | Six categorical IDs and 109 continuous values per row | Embeddings and continuous projection, then the map and unit encoders |
| Two 128 × 128 grids | Dynamic tile flags and static map information | Spatial convolutions |
| 292 globals | Resources, supply, opening, action support and opponent race | Global projection after deployment conditioning |
| Four action IDs | Recent choices supplied by the caller | History embedding and projection |
| Four legality masks | Allowed action kinds, arguments and two sets of unit candidates | Conditional choices in the policy |

**Preserve unit order.** [pack_units()](../pluto_torch/unit_features.py) reserves slot 0 for null. It reserves capacity for storms and nuclear strike markers, writes real units in native order, then appends the effect rows. Keep `EncodedObservation.slot_ids` from that frame. To resolve a nonnegative target, look up `slot_ids[action.unit + 1]` and check for `None` before issuing a command. Game IDs can change independently of row indices.

### Global features by index

These are zero-based inclusive ranges for [pack_globals()](../pluto_torch/map_features.py). The packer clips the final vector to [−5, 5].

| Indices | Meaning | Encoding |
|---|---|---|
| 0–1 | Minerals, gas | Convert input to float32, then compute `log1p(value) / 5.2983174324035645` before the float32 store |
| 2 | Supply used | `((sum(used_raw) + 1) // 2) / 200` |
| 3 | Supply available | Sum per-race minima of available and maximum, then integer-divide by 2 and divide by 200 |
| 4–35 | Opening | 32 flags in supplied order |
| 36–55 | Action kinds | 20 mask entries |
| 56–288 | Arguments | 233 mask entries |
| 289–291 | Opponent race | Zerg, Terran, Protoss one-hot, all zero if unknown |

The live packer includes masks both as neural inputs and as constraints on the output. The synthetic cases generate globals independently. **Keep fixture globals exactly as supplied** even when they differ from what a live packer would produce.

## Inside one forward pass

Read [PlutoModel.forward()](../pluto_torch/model.py) as the orchestration layer. Its main calls are `encode`, `recurrent` and the conditional scoring branches.

### 1. Exchange information between units and terrain

Each row embeds unit type, owner, order, last action, training type and research type. The model combines those embeddings with projected continuous features. It scatters projected rows onto the map using normalized x and y. A cell with several rows receives their sum divided by the square root of the count.

The spatial encoder combines that grid with bit planes, coordinates and log counts. Three resolutions serve different purposes.

| Grid | Consumer |
|---|---|
| 64 × 64 | Fine position scoring uses a crop around the chosen block |
| 32 × 32 | Each unit gathers local information at its own cell |
| 8 × 8 | The recurrent core attends to the whole map and the position head chooses a block |

After gathering local features, the encoder replaces row 0 with a learned null token and runs six self-attention layers. A unit representation can now reflect both nearby terrain and other units.

### 2. Advance two kinds of memory

Start with `model.initial_state()` once per independent player and game. Keep model parameters shared if desired. The caller owns the state.

| Value | Initial setting | Update |
|---|---|---|
| Hidden vector, 4,096 floats | Learned `gru.h0` | Every decision |
| Slow cache, 4 × 256 × 1,024 floats | Each layer repeats its learned null token | Steps 0, 8, 16, … |
| Decision counter | 0 | Increment after each recurrent update |

On a slow step, `slow_tick` reads the **incoming** hidden state. Each layer drops its oldest entry and appends an RMS-normalized output. The GRU then combines projected globals and history with attention over spatial cells, unit rows and the last slow layer. It returns the next hidden state, cache and counter.

The win head reads the newest entry of the last cache layer and returns `softmax(logits)[0] - softmax(logits)[1]`. This is a signed score. At step 0 it comes from the learned initial memory, before the first observation has updated the hidden state.

### 3. Score only the branches the action uses

Every decision scores a kind. The table shows which additional terms contribute to `PolicyOutput.log_prob`. The numbers are model kind IDs.

| Kinds | Argument | Target or position |
|---|---|---|
| 0, 8, 9 | No | None |
| 1–4 | Yes | Unit via mask A |
| 7 | No | Unit via mask B |
| 16 | Yes | Unit via mask B |
| 5, 6 | No | Coarse block, then fine tile |
| 12, 15 | Yes | Coarse block, then fine tile |
| 10, 11, 13, 14, 17–19 | Yes | None |

Each active branch masks illegal logits before log-softmax. An argument must pass both the supplied mask and the kind-specific table. The unit branch always permits the null slot. Some position arguments also restrict blocks to the neighborhood of eligible units. Extra [controller constraints](../pluto_torch/constraints.py) are optional.

## Worked examples

**Decision 1, unit target.** Start at byte 51,139 after processing decision 0. Kind 1 uses the argument head and mask A. Wire target 0 selects token slot 1. Sum the log probabilities of kind 1, argument 227 given kind 1, and slot 1 given both. Native FP32 gives **−9.263503**. The win score remains **0.00824147**, the same as at decision 0.

**Decision 5, position.** Kind 5 skips the argument head. Position 16,383 selects block 63 and fine tile 255, the bottom-right tile. Its joint log probability includes kind, block and tile. For a less symmetric example, tile (16, 0) is in block 1 at fine offset 0, so its token is **256**. A flat row-major index would give 16.

**Decision 8, slow update.** The input at byte 551,024 has one row. The cache takes the hidden state left by step 7. The native FP32 win score changes to **0.24713509**. If this is your first divergence, inspect the slow update order before changing the action heads.

[Next: replay the sequence and locate the first mismatch](compatibility.md)
