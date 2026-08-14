# Dynamic Expert Migration: Algorithm 2 Implementation Plan

## Implementation status (2026-08-14)

- Phases A-C are implemented: deterministic Algorithm 2 planning, live Tutel
  dispatch-count collection, and replicated logical-to-physical gate mapping.
- Phase D is enabled whenever migration is active: replicated non-expert
  gradients are reduced over the EP group before the optimizer step.
- Phase E has a correct first transport: ordered swaps exchange expert
  parameters and every expert-indexed optimizer tensor with variable-split EP
  all-to-all collectives. Scalar optimizer metadata stays local, gradients must
  be cleared, tensor layouts are validated before mutation, and the placement
  map is committed and checked on every EP rank after movement.
- Phase F supports both `--migration-dry-run` and `--expert-migration`, with
  threshold/interval/warmup/planner limits, persistent per-layer hysteresis,
  minimum event spacing, and structured decision/skip logging.
- Phase G supports end-to-end, same-topology checkpoint/restart. Each global
  rank writes an atomic shard containing model, optimizer, migration scheduler,
  placement, and RNG state; rank zero publishes a versioned completion manifest
  only after every shard succeeds. Restore validates the world/PP/EP/model and
  local stage/layer layouts before loading. Restart with a different EP degree
  remains a separate expert-resharding feature.
- Phase H is partial: events record plans, bytes, maximum EP-rank latency, and
  final placement, scheduler state, and skip reasons. Byte budgets, layer
  budgets, and cumulative overhead enforcement remain.

Qualification job 17291 completed on one Lux node with PP=1/EP=8. It executed
two training steps and live migration after both steps, emitted 56 layer events,
moved 6,416,933,888 bytes in 278 swaps, and retained a finite loss of 7.625 on
the post-migration step. Layer 1's observed rank imbalance fell from 0.278 to
0.005 and layer 2's from 0.383 to 0.021 on the next routing window. Deep layers
with saturated first-six top-k routing still oscillate when forced to evaluate
every step; the hysteresis/minimum-spacing scheduler added after this run now
prevents those immediate reverse migrations.

Qualification job 17298 validated the anti-oscillation scheduler over three
forced interval-one steps. Twenty-seven layers migrated in step 1 (146 swaps,
3,370,044,416 bytes); steps 2 and 3 executed zero swaps and moved zero bytes.
Two balanced layers rearmed below the 0.08 low watermark, while 25 persistently
imbalanced/saturated layers remained disarmed. All three measured losses were
finite at 7.625.

Qualification jobs 17299 and 17300 validated checkpoint/restart on one Lux node
with PP=1/EP=8 and four Small-model MoE layers. Job 17299 migrated all four
layers (32 swaps, 738,639,872 bytes), retained a finite loss of 7.625, and saved
eight rank shards at global step 1 in 717 ms. Job 17300 restored that checkpoint,
continued at global step 2 with the same finite loss, preserved the nonidentity
placement and scheduler history, avoided redundant swaps through the restored
hysteresis state, and saved step 2 in 673 ms. Both Slurm jobs completed with
exit code 0. The two qualification checkpoints occupy approximately 12 GiB.

This document turns Section VI-A, "Dynamic Expert Migration," and Algorithm 2
of the Piper paper into an implementation plan for this repository.

Source: <https://arxiv.org/abs/2605.05049>

Algorithm 2 is only the swap planner. Realizing the paper also requires load
instrumentation, a stable logical-to-physical expert mapping, movement of all
expert training state, a safe scheduler point, checkpoint support, and
distributed correctness tests.

## 1. Required behavior

For every MoE layer and expert-parallel (EP) group:

1. Accumulate how many tokens are routed to every expert over a configurable
   observation window.
2. Compute the load of each EP rank as the sum of the loads of the experts it
   currently owns.
3. When rank imbalance exceeds a configured threshold, run Algorithm 2 on one
   coordinator rank.
4. Algorithm 2 repeatedly compares the most-loaded and least-loaded ranks and
   selects the pair of experts whose swap produces the largest reduction in
   their load difference. It stops after 100 iterations, after a configured
   swap budget, or when no improving swap exists.
5. Broadcast the deterministic swap plan to the EP group.
6. Exchange the selected experts and their training state between the owning
   ranks.
7. Update routing ownership atomically so tokens follow each logical expert to
   its new physical rank in the next forward pass.
8. Record the achieved imbalance reduction, bytes moved, and migration time.

The expert count per rank remains constant because every operation is a swap.

## 2. Important facts about the current implementation

- `piper/piper_train.py` creates one Tutel MoE layer per `FullMoELayer` and
  gives it the pipeline stage's EP process group.
- With the qualified Small/Medium layout (`PP=8`, `EP=8`), each EP group is the
  eight GPUs of one Lux node. This matches the paper's fast intra-node
  migration assumption. The implementation must verify this locality before
  enabling migration rather than assuming it for arbitrary PP/EP layouts.
- Tutel exposes `moe.dispatch_count` after routing. It is an expert-length
  vector in the physical dispatch order. Counts are local to the routing rank
  and must be summed across the EP group to obtain the work processed by each
  destination expert.
- Tutel stores FFN parameters as batched tensors whose first dimension is the
  local expert slot: `batched_fc1_w`, `batched_fc2_w`, and their biases.
- Tutel's top-k gate is replicated across the EP group and its linear output
  columns currently correspond directly to physical global expert slots.
- Piper currently uses plain SGD. Its optimizer usually has no per-parameter
  state, while the paper's 16-byte-per-parameter migration estimate assumes
  mixed-precision master weights, optimizer states, and gradients. Migration
  code must inspect and move actual state tensors rather than hard-code the
  paper's byte formula.
- The current Tutel FFN has two weight matrices plus biases, while the paper's
  `3 * d_model * d_ffn` formula describes a three-matrix expert. The byte and
  latency estimator must derive sizes from the instantiated expert.
- The non-expert gradient all-reduce in `piper_train.py` is disabled. A shared
  router must remain identical on all EP ranks, so router-gradient
  synchronization must be restored or its equivalence otherwise guaranteed.

## 3. Proposed code structure

Add the following modules:

- `piper/migratable_gate.py`
  - `MigratableTopKGate`
  - replicated `physical_to_logical` permutation buffer
  - routing-logit permutation and mapping validation
- `piper/expert_migration.py`
  - migration configuration and state dataclasses
  - Algorithm 2 planner
  - load accumulator and imbalance metrics
  - expert-state pack/unpack and exchange
  - per-layer migration coordinator
- `tests/test_migration_planner.py`
  - CPU unit tests for Algorithm 2
- `tests/test_migratable_gate.py`
  - permutation and routing tests
- `tests/test_expert_exchange_distributed.py`
  - two- and eight-rank state-exchange tests

Keep the planner independent of CUDA, Tutel, and distributed communication so
it is deterministic and easy to test.

## 4. Implementation phases

### Phase A: Implement and validate Algorithm 2

1. Represent one layer's current placement as `groups[k]`, a fixed-length list
   of expert records owned by EP rank `k`. Each record contains at least:
   - logical expert ID;
   - physical global slot;
   - owner EP rank and local slot;
   - observed token load.
2. Implement `plan_minimal_rebalance(groups, max_iterations=100,
   max_swaps=None)`.
3. In every iteration:
   - calculate every group's summed load;
   - find the maximum- and minimum-load groups with deterministic tie-breaking;
   - examine all cross-products of their experts;
   - select the swap with the largest strict reduction in the two-group load
     gap;
   - append an explicit swap record and update the in-memory groups.
4. Stop when no strict improvement exists, the iteration limit is reached, or
   the migration byte/swap budget is exhausted.
5. Return both the final groups and the ordered swap list. The paper returns
   only the groups and count, but execution requires exact source and
   destination slots.
6. Assert invariants after every planned swap:
   - each logical expert occurs exactly once;
   - every group retains its original size;
   - total load is unchanged;
   - the selected max/min gap strictly decreases;
   - inputs are not mutated.

### Phase B: Collect per-expert load

1. Add a persistent `int64` counter for every global physical expert in every
   MoE layer.
2. After each Tutel MoE forward, detach `moe.dispatch_count` and accumulate it
   without introducing an autograd edge.
3. Track two counters if capacity limiting is active:
   - routed demand before capacity/drop;
   - admitted compute load, `min(routed_count, capacity)`.
   Use admitted load to optimize GPU work and retain routed demand for
   diagnostics.
4. At the migration cadence, use an EP-group `all_reduce(SUM)` so the counter
   includes tokens originating from every EP rank.
5. Do not perform this reduction on every microbatch. Reduce once per
   observation window to keep accounting overhead small.
6. Support either a fixed window or an exponential moving average. Reset or
   decay counters after a migration so old placement history does not trigger
   repeated swaps.
7. Emit per-layer metrics: expert counts, rank sums, mean, maximum, minimum,
   coefficient of variation, and max-to-mean imbalance.

### Phase C: Separate logical identity from physical placement

Use a permutation-based gate rather than rewriting router weights.

1. Implement `MigratableTopKGate` with the same linear router as Tutel's top
   gate.
2. Register a replicated `physical_to_logical[E]` buffer, initially the
   identity permutation.
3. Compute logits in logical expert order, then reorder their columns into
   physical dispatch order before Tutel's top-k selection:
   `physical_logits = logical_logits[:, physical_to_logical]`.
4. When expert payloads in physical slots `a` and `b` are exchanged, swap
   `physical_to_logical[a]` and `physical_to_logical[b]` on every rank in the
   layer's EP group.
5. Because `index_select` is differentiable, gradients return to the correct
   logical router rows. Router parameters and router optimizer state therefore
   do not need to migrate.
6. Validate before every commit that the mapping is a bijection of `[0, E)`
   and is identical on all EP ranks.
7. Pass this class through Tutel's custom-gate interface and keep the existing
   top-k, FP32-gate, noise, and capacity behavior.

This design preserves expert semantics: the expert weights and their logical
ID move together, while Tutel continues dispatching by fixed physical slots.

### Phase D: Restore shared-router correctness

1. Re-enable EP-group reduction for gate and other replicated parameters after
   backward, or wrap them in an equivalent distributed optimizer mechanism.
2. Divide summed gradients by EP size before `optimizer.step()`.
3. Do not reduce expert-sharded parameters marked `_tutel_expert` or
   `skip_allreduce`.
4. Add a debug assertion that checks hashes or maximum differences of router
   weights across the EP group at migration boundaries.

Dynamic placement is unsafe if different ranks make different routing
decisions from divergent gate weights.

### Phase E: Pack and exchange complete expert state

1. Enumerate expert parameters through `moe.experts.named_parameters()`.
2. For each batched parameter, extract the selected local-expert slice along
   dimension zero. Reject unsupported parameters that cannot be mapped to an
   expert slot rather than silently leaving state behind.
3. Enumerate `optimizer.state[param]` and include every expert-indexed tensor,
   such as master weights, momentum, `exp_avg`, and `exp_avg_sq`.
4. Handle gradients explicitly:
   - preferred boundary: migrate after `optimizer.step()` and
     `optimizer.zero_grad(set_to_none=True)`, when gradients need not move;
   - if migration occurs before the optimizer step, include `param.grad` in
     the payload as required by the paper.
5. Do not duplicate scalar optimizer state such as a global step counter for
   each expert. Preserve it locally when it is not expert-indexed.
6. Group payload tensors by dtype, flatten them into contiguous buffers, and
   record offsets/shapes needed for unpacking.
7. Implement a correct first version using the ordered swap list and paired
   send/receive operations within the EP group.
8. After correctness is established, coalesce all swaps into one variable-split
   `all_to_all_single` per dtype so each state tensor is packed and transferred
   once per migration event, matching the paper's all-to-all cost model.
9. Use EP-group ranks when resolving peers; do not assume EP rank equals global
   rank.
10. Synchronize the migration stream before replacing parameter/state slices.
11. Update all local tensors and the placement permutation as one transaction,
    then barrier within the EP group before the next forward pass.
12. Calculate actual bytes moved from packed buffers and compare measured
    latency with `bytes / observed_bandwidth`.

### Phase F: Add the migration scheduler

Add command-line/configuration options, initially disabled:

- `--expert-migration`
- `--migration-interval-steps`
- `--migration-warmup-steps`
- `--migration-imbalance-threshold`
- `--migration-max-iterations` (default 100)
- `--migration-max-swaps`
- `--migration-max-bytes`
- `--migration-load-window` or `--migration-ema-decay`
- `--migration-min-steps-between-events`
- `--migration-layer-budget` to cap layers migrated per trigger
- `--migration-require-intranode-ep`

The paper does not define the threshold metric. Choose and document one before
performance experiments. A practical first choice is
`max(rank_load) / mean(rank_load) - 1`, with hysteresis and a minimum interval
to prevent oscillation.

At a migration boundary:

1. Finish the pipeline schedule, backward pass, and optimizer step.
2. Clear gradients if using the preferred post-step boundary.
3. Ensure no pipeline or Tutel communication remains outstanding and
   synchronize the device.
4. Reduce counters across each layer's EP group.
5. Have EP rank zero evaluate the threshold and run Algorithm 2.
6. Broadcast the decision and swap plan to the full EP group.
7. All ranks execute the same ordered migration protocol.
8. Validate and commit the placement map.
9. Reset/decay load history, synchronize, and resume training.

Different pipeline stages have disjoint EP groups and may migrate concurrently.
The global training loop must still prevent any stage from starting the next
pipeline step until all stage migrations have completed.

### Phase G: Checkpointing and restart

1. Save `physical_to_logical` for every MoE layer in the model state dict.
2. Save scheduler state: observation counters/EMA, last migration step, event
   count, and cumulative bytes/time.
3. Save optimizer state after migration using the normal optimizer state dict.
4. On restore, validate the permutation, expert count, EP size, and local slot
   count before accepting the checkpoint.
5. Initially require the same EP degree on restart. Supporting a different EP
   degree requires a separate global expert checkpoint resharding path.
6. Add a checkpoint version field and retain migration history in the run
   manifest.

### Phase H: Logging and safety controls

For every decision, log:

- global step, pipeline stage, and layer ID;
- threshold metric before and after planning;
- per-rank loads before and predicted after;
- logical expert IDs and physical slots in each swap;
- actual bytes transferred and migration latency;
- cumulative migration overhead as a percentage of training time;
- skip reason when no migration occurs.

Provide a dry-run mode that plans and logs swaps without moving state. Abort
the migration before mutation if any rank reports a validation, allocation, or
packing failure. A failed migration must not allow only part of an EP group to
continue training.

## 5. Test plan

### Planner unit tests

- already-balanced groups produce zero swaps;
- a known imbalanced case produces the expected best swap;
- ties have deterministic rank/expert ordering;
- no-improvement local optimum terminates early;
- the 100-iteration and explicit swap limits are honored;
- random property tests preserve membership, group sizes, and total load;
- every emitted swap strictly improves the selected max/min gap.

### Gate and mapping tests

- identity mapping matches the current Tutel top gate;
- a permutation routes each logical expert to the intended physical slot;
- gradients reach the original logical gate row through the permutation;
- mapping updates are identical on all EP ranks;
- malformed and duplicate mappings fail fast.

### State-migration tests

- exchange all FFN weights and biases between two CPU/Gloo ranks;
- exchange SGD-momentum and Adam-style state tensors;
- verify exact state hashes before and after a round-trip swap;
- verify no unrelated expert or scalar optimizer state changes;
- verify the same input produces equivalent output before and after moving an
  expert and updating the placement map;
- verify checkpoint/save/reload after multiple swaps.

### End-to-end tests

1. Add a deterministic skewed-router mode that makes selected experts hot.
2. Run one node with `EP=8` and confirm the planner reduces predicted rank
   imbalance and the measured expert compute-time spread.
3. Confirm loss and gradients remain finite and match a no-migration control at
   the migration boundary.
4. Run the Small and Medium qualified configurations with migration disabled
   and require no throughput or numerical regression.
5. Run them with migration enabled and measure:
   - pre/post imbalance;
   - migration latency and bytes;
   - steady-state iteration time;
   - cumulative overhead. The paper's target is amortized overhead below 5%.
6. Test multiple migration events to detect oscillation or state drift.
7. Test a non-intra-node EP layout and ensure the locality guard disables or
   explicitly warns about the higher-cost path.

## 6. Recommended delivery order

1. Pure Algorithm 2 planner plus unit tests.
2. Read-only load collection and dry-run planning in Piper.
3. Migratable gate and placement checkpointing.
4. Two-rank parameter-only swap with functional-equivalence tests.
5. Generic optimizer-state packing and transactional exchange.
6. Scheduler integration at the post-optimizer safe point.
7. One-node EP=8 skewed-load qualification.
8. Small/Medium regression and overhead experiments.
9. Coalesced all-to-all optimization and longer stability runs.

## 7. Definition of done

Algorithm 2 is realized only when all of the following hold:

- routing load is measured per expert and reduced across the correct EP group;
- the planner emits a deterministic, strictly improving minimal swap sequence;
- expert parameters and every relevant optimizer/master state move correctly;
- logical expert behavior is preserved through an atomic placement update;
- checkpoints resume with the same placement and optimizer state;
- migration is triggered safely by configurable imbalance/cadence policies;
- distributed tests and one-node EP=8 tests demonstrate correctness;
- Small and Medium controls do not regress when migration is disabled;
- enabled runs reduce device-load imbalance with measured amortized overhead
  at or below the paper's 5% target.
