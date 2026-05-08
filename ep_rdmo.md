# EP low-latency memory-reduction design (#241) versus `main` and `legacy`

## Scope

Branches inspected:

- `main`: `b306af06afd412c88e51e71802951606e40b7358`
  - `b306af0 2026-04-30 02:37:17 +0800 [Public release 26/04] Introducing EPv2: faster EP, and Engram/PP/CP supports (#605)`
- `legacy`: `567632dd59810d77b3cc05553df953cc0f779799`
  - `567632d 2026-02-03 15:51:04 +0800 Update README for mori-EP branch and mori community fork (#578)`

External source:

- GitHub issue: https://github.com/deepseek-ai/DeepEP/issues/241
- Maintainer comment: https://github.com/deepseek-ai/DeepEP/issues/241#issuecomment-3011816585

This report only treats `main` and `legacy` as decision inputs. Other local branches may contain unrelated low-latency experiments, but they are outside the requested branch pair.

## Executive conclusion

The exact design proposed in issue #241 is not implemented in either requested branch.

The legacy low-latency path still allocates receive memory for the worst case:

```text
dispatch_recv_data_buffer_bytes = num_experts * num_max_dispatch_tokens_per_rank * num_bytes_per_dispatch_msg
combine_recv_buffer_bytes       = num_experts * num_max_dispatch_tokens_per_rank * num_bytes_per_combine_msg
```

The current `main` branch carries that same low-latency implementation under `deep_ep.Buffer` / `deep_ep/buffers/legacy.py` / `csrc/legacy/*`. The EPv2 `ElasticBuffer` path on `main` does reflect the broader idea of using counted, rank/top-k constrained layouts instead of a global expert worst-case layout, but it is not the #241 low-latency protocol: it has no `redund_ratio`, no reduced per-expert LL capacity, no remote RDMA atomic slot reservation into a bounded expert buffer, no overflow/discard path, and no inference-system retry contract for failed tokens.

So the answer is:

- Exact #241 low-latency memory reduction: no.
- Related idea in EPv2 normal dispatch/combine: partially yes, but as a different design with rank-deduplicated communication, CPU-synced/cached counts, and NCCL device API buffers, not as the issue's proposed low-latency overflow design.

## What #241 proposed

Issue #241 targets low-latency mode memory waste. Today, if every source rank can route all `num_max_dispatch_tokens_per_rank` tokens to the same expert, each destination expert must reserve the full cross-rank worst case. The proposal replaces this with an empirical overprovisioning factor:

```text
old dispatch recv capacity ~= num_experts * M * dispatch_msg_bytes
new dispatch recv capacity ~= redund_ratio * num_topk * num_local_experts * M * dispatch_msg_bytes

where M = num_max_dispatch_tokens_per_rank
```

For `redund_ratio=2`, `num_topk=8`, `num_experts=256`, `num_local_experts=1`, the proposed dispatch receive storage falls by `256 / (2 * 8 * 1) = 16x`.

The mechanism is also part of the proposal, not just the formula:

- Each expert owns a bounded receive buffer of `redund_ratio * num_topk * M` token slots.
- A sender counts its local token selections for expert `e_i`.
- The sender performs a remote atomic add on the target expert's `recv_token_num` to reserve a contiguous slot range.
- If the returned range exceeds the bounded capacity, only the in-capacity suffix/prefix is copied and the overflow tokens are marked as failed sends.
- Each sender increments a completion counter like `finish_rank_num`.
- The receiver waits until all ranks finish, then treats overflow tokens as deferred work for a later microbatch or a later inference round.

The maintainer response matters for interpretation. LyricZhao approved the idea but also said LL buffer size is not a problem for real online services; he specifically called estimated buffer sizing a good idea for normal kernels, because a communication queue would cost performance, and said the later full refactor should adopt such ideas.

## `legacy` branch evidence

The `legacy` branch has the original NVSHMEM/IBGDA low-latency implementation.

### Buffer sizing is still global worst case

`legacy:csrc/config.hpp:136-192` defines `LowLatencyLayout`. Its receive buffers are sized by global `num_experts`, not by `redund_ratio * num_topk * num_local_experts`.

Relevant lines:

- `legacy:csrc/config.hpp:151-164`
  - send buffer uses `num_max_dispatch_tokens_per_rank` for dispatch and `num_experts * num_max_dispatch_tokens_per_rank` for combine.
  - receive buffer has `// TODO: optimize memory usages`.
  - dispatch receive data is `num_experts * num_max_dispatch_tokens_per_rank * num_bytes_per_dispatch_msg`.
  - combine receive data is `num_experts * num_max_dispatch_tokens_per_rank * num_bytes_per_combine_msg`.
- `legacy:csrc/config.hpp:166-171`
  - signaling is `num_experts * sizeof(int)`, not per-expert `recv_token_num` plus `finish_rank_num` style state.
- `legacy:csrc/config.hpp:190-192`
  - `get_low_latency_rdma_size_hint(...)` returns this layout size rounded to alignment.

This is exactly the old memory model that #241 wanted to reduce.

### Public LL output shape is still worst case

`legacy:deep_ep/buffer.py:583-595` documents and returns the low-latency dispatch result as:

```text
[num_local_experts, num_max_dispatch_tokens_per_rank * num_ranks, hidden]
```

`legacy:csrc/deep_ep.cpp:1587-1593` allocates the same packed tensors:

```text
packed_recv_x          = [num_local_experts, num_ranks * M, hidden]
packed_recv_src_info   = [num_local_experts, num_ranks * M]
packed_recv_layout_rng = [num_local_experts, num_ranks]
packed_recv_count      = [num_local_experts]
```

Because `num_experts = num_local_experts * num_ranks`, this is the same per-rank view of the global expert worst case.

### The kernel uses per-source slices, not remote bounded expert slots

`legacy:csrc/kernels/internode_ll.cu:254-263` assigns a local send-side slot:

```text
slot_idx = atomicAdd(atomic_counter_per_expert + dst_expert_idx, 1)
dst_ptr  = recv_base
         + dst_expert_local_idx * num_ranks * M * msg_bytes
         + rank * M * msg_bytes
         + slot_idx * msg_bytes
```

This is not the #241 slot reservation. The atomic is local workspace on the sender, and the destination address includes a fixed `rank * M` slice. Each source rank owns enough destination space for all its `M` tokens for that expert. There is no capacity test and no overflow path because the memory layout reserves the worst case up front.

`legacy:csrc/kernels/internode_ll.cu:324-341` then sends the per-source count to:

```text
rdma_recv_count + dst_expert_local_idx * num_ranks + rank
```

The receiver waits per source rank in `legacy:csrc/kernels/internode_ll.cu:380-412`, then compacts arrived data into `packed_recv_x` with:

```text
recv_token_begin_idx = atomicAdd(packed_recv_count + local_expert_idx, num_recv_tokens)
```

That local packing atomic may look superficially similar to issue #241's `recv_token_num`, but it occurs after data has already landed in a fully provisioned RDMA receive buffer. It does not reduce RDMA receive storage, reject overflow, or mark failed tokens.

### No issue-specific API or terms

Searches on `legacy` found no `redund_ratio`, `recv_token_num`, `finish_rank_num`, `discard`, or issue-specific overflow/failure vocabulary in the low-latency implementation. The only relevant atomics are the existing sender-side per-expert slot counter, finish counter, per-source receive count, and local packed-output counter.

## `main` branch evidence

`main` has two EP surfaces:

- `deep_ep.Buffer`, imported from `deep_ep/buffers/legacy.py`, preserves the legacy normal and low-latency API.
- `deep_ep.ElasticBuffer`, imported from `deep_ep/buffers/elastic.py`, is the new EPv2 API backed by NCCL device API symmetric memory.

See `main:deep_ep/__init__.py:87-89`.

### Main's low-latency path is still the legacy path

All `low_latency_*` APIs on `main` live under the legacy surface:

- `main:deep_ep/buffers/legacy.py:553-621`
- `main:csrc/legacy/buffer.hpp:1463-1595`
- `main:csrc/kernels/legacy/internode_ll.cu`
- `main:csrc/legacy/config.hpp`

The same worst-case LL layout remains:

- `main:csrc/legacy/config.hpp:153-159`
  - still has `// TODO: optimize memory usages`.
  - still has `dispatch_recv_data_buffer_bytes = num_experts * num_max_dispatch_tokens_per_rank * num_bytes_per_dispatch_msg`.
  - still has `combine_recv_buffer_bytes = num_experts * num_max_dispatch_tokens_per_rank * num_bytes_per_combine_msg`.
- `main:csrc/legacy/buffer.hpp:1515-1521`
  - still allocates `packed_recv_x` as `[num_local_experts, num_ranks * M, hidden]`.
- `main:deep_ep/buffers/legacy.py:588-600`
  - still documents the same public result shape and says not all of the worst-case token slots are valid.
- `main:csrc/kernels/legacy/internode_ll.cu:253-278`
  - still writes into a fixed per-source-rank slice of the destination expert receive buffer.
- `main:csrc/kernels/legacy/internode_ll.cu:323-348`
  - still sends completion/count as a per-source rank count.
- `main:csrc/kernels/legacy/internode_ll.cu:379-411`
  - still receives by waiting on that per-source count and packing with a local `packed_recv_count` atomic.

Diffing `legacy:csrc/kernels/internode_ll.cu` against `main:csrc/kernels/legacy/internode_ll.cu` shows namespace/macro/style changes, not the #241 bounded-capacity algorithm. Diffing `legacy:csrc/config.hpp` against `main:csrc/legacy/config.hpp` likewise preserves the LL receive-buffer formulas.

### EPv2 `ElasticBuffer` partially reflects the broader idea, but not LL #241

EPv2 is a separate path:

- `main:deep_ep/buffers/elastic.py:95-98` describes `ElasticBuffer` as high-throughput EP all-to-all plus Engram/PP/AGRS, not low-latency dispatch/combine.
- `main:deep_ep/buffers/elastic.py:171-177` computes a single elastic buffer size with `_C.calculate_elastic_buffer_size(...)`.
- `main:csrc/elastic/buffer.hpp:595-628` computes the size as the max of dispatch and combine layouts.

EPv2 does not use the legacy LL formula directly. For direct dispatch, `main:csrc/elastic/buffer.hpp:537-543` builds:

```text
send_buffer_layout = BufferLayout(token_layout, 0-or-1, M)
recv_buffer_layout = BufferLayout(token_layout, num_ranks, M)
```

For direct combine, `main:csrc/elastic/buffer.hpp:566-576` uses `min(num_ranks, num_topk)` or `num_topk` layout multiplicity, not `num_experts`.

The rank/top-k constraint is real. `main:deep_ep/include/deep_ep/impls/dispatch_deterministic_prologue.cuh:80-86` deduplicates rank choices per token before counting; `main:deep_ep/include/deep_ep/impls/dispatch.cuh:91-105` separately accumulates expert counts and deduplicated rank counts. The dispatch data path then uses a destination rank slot, not a destination expert slot, in `main:deep_ep/include/deep_ep/impls/dispatch.cuh:330-343`.

EPv2 also allocates output tensors according to actual counts when CPU sync is enabled:

- `main:csrc/elastic/buffer.hpp:954-979` reads received token counts and per-local-expert counts from host-visible workspace.
- `main:csrc/elastic/buffer.hpp:1002-1008` falls back to worst-case output allocation only when non-cached dispatch runs without CPU sync.
- `main:csrc/elastic/buffer.hpp:1010-1019` allocates `recv_x` and metadata from those derived counts.

For expanded/GEMM-facing output, `main:deep_ep/include/deep_ep/impls/dispatch_copy_epilogue.cuh:111-117` uses an atomic into per-expert prefix-sum counters, but that is an epilogue materialization step after communication. It is not a bounded RDMA receive-buffer reservation with overflow semantics.

Therefore EPv2 reflects the maintainer's broader "estimated/counted layout" theme for the refactor, especially for normal dispatch/combine, but not the concrete #241 low-latency memory-reduction protocol.

## Side-by-side decision table

| Design element from #241 | `legacy` | `main` legacy `Buffer` | `main` EPv2 `ElasticBuffer` |
| --- | --- | --- | --- |
| LL dispatch recv buffer reduced to `redund_ratio * topk * local_experts * M` | No | No | Not applicable; EPv2 path is not LL |
| `redund_ratio` exposed or hard-coded | No | No | No |
| Remote atomic add into target expert `recv_token_num` for bounded slot reservation | No | No | No |
| Overflow detection and failed-send marking | No | No | No |
| Receiver waits on `finish_rank_num == num_ranks` | No | No | No |
| Inference/microbatch retry contract for discarded tokens | No | No | No |
| Avoids global `num_experts * M` LL receive storage | No | No | EPv2 dispatch does avoid that style, but outside LL |
| Count-driven allocation/layout | Only local packed output counter after full receive | Same | Yes, for EPv2 dispatch/combine counts and output allocation |

## Interpretation

The maintainer comment should not be read as a promise that the exact low-latency discard-and-retry protocol would land in the low-latency code. The comment explicitly says low-latency buffer size is not a practical problem for real online services, then pivots to normal kernels where estimated buffer sizing is attractive.

That matches the code shape:

- The old low-latency implementation remains intact in both requested branches.
- The new EPv2 refactor invests in a different communication substrate and layout model for normal EP dispatch/combine.
- EPv2 uses rank-deduplicated token movement, counted layouts, cached handles, and actual-count output allocation, which are aligned with the broad "do not blindly allocate by all expert worst cases" idea.
- EPv2 does not accept occasional token loss or deferred tokens, which would require a higher-level serving contract outside DeepEP's current API.

## Validation limits

This is source-level research. I did not run GPU tests or build the CUDA extension in this environment. The conclusion is based on branch-local code inspection, branch diffs, and the GitHub issue/comment text.
