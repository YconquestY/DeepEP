# IBGDA, DOCA GPUNetIO, and UCX usage across DeepEP branches

This report covers the local DeepEP branches requested:

- `main`
- `hybrid-ep`
- `antgroup-opt`
- `eager-rdma`
- `trmt-zero-copy`

`epv2-release` is intentionally excluded. I switched through the branches above and checked the local DeepEP source, branch README/docs, the sibling repos at `../nccl`, `../nvshmem`, `../nixl`, `../ucx`, and `../gpunetio`, plus the public PR pages where GitHub exposed useful descriptions.

## Executive summary

### Technology-to-branch map

| Bottom technology | Relevant DeepEP branch/path | How the branch reaches it |
| --- | --- | --- |
| DOCA GPUNetIO / GDAKI | `main` EPv2 path | `ElasticBuffer` calls NCCL device API/Gin. NCCL's `GIN_IB_GDAKI` path maps the device `ncclGin` put/get/signal/wait operations to DOCA GPUNetIO device verbs. DeepEP does not call DOCA directly in this path. |
| DOCA GPUNetIO direct verbs | `hybrid-ep` HybridEP default multinode path, `USE_NIXL=0` | `HybridEPBuffer` builds its own RDMA coordinator and directly creates DOCA GPU verbs QPs/MRs, then kernels write DOCA WQEs and ring doorbells from the GPU. |
| NIXL GPU API, UCX backend | `hybrid-ep` HybridEP experimental path, `USE_NIXL=1` | `HybridEP_NIXLConnector` creates NIXL agents with `createBackend("UCX")`; GPU kernels call `nixlPut` and `nixlAtomicAdd`, which map to UCX GPU device API calls. In this checkout, this is not the NIXL GPUNETIO plugin. UCX's selected inter-node device lane can itself be the RC MLX5 GDA transport. |
| NIXL GPU API, UCX backend | sibling `../nixl/examples/device/ep` | NIXL EP is NIXL's own MoE EP implementation. It creates the NIXL UCX backend, registers RDMA/sync buffers, rebuilds memory views as ranks connect or disconnect, and its CUDA kernels call `nixlPut`, `nixlAtomicAdd`, and `nixlGetPtr`. It sits above NIXL/UCX, not beside GPUNetIO or IBGDA as a bottom transport. |
| Custom mlx5 GDA / IBGDA-like path | sibling `../mooncake/mooncake-ep` | Mooncake EP exposes a PyTorch `Buffer`, creates its own mlx5 DevX RC QPs/CQs/UARs over GPU memory, and its CUDA kernels write MLX5 RDMA-write and masked-fetch-add WQEs directly before ringing the GPU-mapped BF doorbell. |
| NVSHMEM IBGDA | `main` legacy path | `Buffer` initializes NVSHMEM with IBGDA enabled, allocates symmetric RDMA buffers, then legacy kernels call copied NVSHMEM internal IBGDA helpers directly. |
| NVSHMEM IBGDA | `hybrid-ep` legacy `Buffer` path | Same basic legacy DeepEP/NVSHMEM/IBGDA path as older DeepEP, alongside the new `HybridEPBuffer` implementation. |
| NVSHMEM IBGDA | `antgroup-opt` | Optimizes the legacy IBGDA low-latency/normal paths with SM-free normal mode, LL-SBO, and LL-layered scheduling, while keeping the same IBGDA write/atomic/quiet bottom primitives. |
| NVSHMEM IBGDA | `eager-rdma` | Changes the low-latency IBGDA protocol from "write payload, then atomic ACK" toward tagged eager RDMA writes, using IBGDA RDMA writes for both data and completion tags. |
| NVSHMEM IBGDA | `trmt-zero-copy` | Adds zero-copy normal internode paths and extends the copied IBGDA helper with a multi-SGE RDMA-write WQE builder. |

### Important correction for the NIXL path

The requested big picture places NIXL EP under DOCA GPUNetIO. The local `hybrid-ep` branch does not select NIXL's GPUNETIO plugin. It calls `agent->getPluginParams("UCX", ...)` and `agent->createBackend("UCX", ...)` in `csrc/hybrid_ep/buffer/nixl_connector.cu`. The public PR text for Hybrid-EP NIXL also says the path uses UCX and does not require the NCCL submodule or DOCA SDK.

The local `../nixl` tree does contain a `src/plugins/gpunetio` plugin that uses DOCA GPUNetIO, but I did not find it invoked by DeepEP `hybrid-ep`. Instead, the invoked path is:

```text
hybrid-ep -> NIXL UCX backend -> UCX UCP device API -> UCX UCT device lane
```

For inter-node GPU-initiated RDMA on mlx5, the local `../ucx` implementation provides a `rc_gda` UCT transport. That transport is GDA-capable and uses GPUNetIO/MLX5 WQE machinery under UCX. So there is still a possible GDAKI-style bottom under the NIXL/UCX path, but the API boundary seen by Hybrid-EP is NIXL/UCX, not direct DOCA and not NIXL's GPUNETIO plugin.

The sibling NIXL EP implementation at `../nixl/examples/device/ep` uses the same broad NIXL/UCX device-API stack, but it is an EP implementation itself rather than a DeepEP branch. In the grand view it belongs at the same height as Hybrid-EP's NIXL path: above NIXL agent/backend setup and above NIXL GPU device primitives.

## Branch and PR notes

| Branch | PR/doc evidence checked | Local conclusion |
| --- | --- | --- |
| `main` | `README.md`, `docs/legacy.md`, `docs/nvshmem.md` | EPv2 uses NCCL Gin. Legacy docs and code still support NVSHMEM/IBGDA. |
| `hybrid-ep` | Local branch history references [#420](https://github.com/deepseek-ai/DeepEP/pull/420); public pages/docs checked for [#428](https://github.com/deepseek-ai/DeepEP/pull/428), [#494](https://github.com/deepseek-ai/DeepEP/pull/494), [#591](https://github.com/deepseek-ai/DeepEP/pull/591), `docs/README_Hybrid-EP.md`, and `docs/Hybrid-EP_Implementation.md` | HybridEP has a default DOCA/RDMA path and an experimental NIXL/UCX path. The older `Buffer` path still carries NVSHMEM/IBGDA. |
| `antgroup-opt` | PRs [#347](https://github.com/deepseek-ai/DeepEP/pull/347), [#483](https://github.com/deepseek-ai/DeepEP/pull/483), [#500](https://github.com/deepseek-ai/DeepEP/pull/500); branch README | AntGroup changes scheduling/overlap on top of IBGDA, not the bottom IBGDA mechanism. |
| `eager-rdma` | PR [#437](https://github.com/deepseek-ai/DeepEP/pull/437); branch README | Eager RDMA avoids the write-then-atomic critical path by embedding per-token completion tags in RDMA writes. |
| `trmt-zero-copy` | PR [#453](https://github.com/deepseek-ai/DeepEP/pull/453); branch source | Zero-copy normal internode dispatch removes packing copies by issuing multi-SGE IBGDA RDMA write WQEs. |

## DOCA GPUNetIO / GDAKI

### `main`: EPv2 through NCCL Gin and NCCL GDAKI

The `main` branch README says V2 switches from the older NVSHMEM backend to an NCCL Gin backend, and `docs/legacy.md` archives the NVSHMEM V1 path. The main EPv2 code path is:

1. Python constructs `deep_ep.buffers.elastic.ElasticBuffer`.
2. `csrc/kernels/backend/nccl.cu` creates NCCL host/device state:
   - `ncclGetUniqueId`
   - `ncclCommInitRank`
   - `ncclCommQueryProperties`
   - `ncclDevCommCreate`
   - `ncclMemAlloc`
   - `ncclCommWindowRegister`
   - `ncclGetLsaDevicePointer`
3. `deep_ep/include/deep_ep/common/handle.cuh` wraps the NCCL device API in `NCCLGin`.
4. Dispatch/combine/fetch kernels call the wrapper:
   - `NCCLGin::put`
   - `NCCLGin::put_value`
   - `NCCLGin::signal`
   - `NCCLGin::get`
   - `NCCLGin::flush_async`
   - `NCCLGin::wait`
   - `NCCLGin::get_sym_ptr`
5. In the sibling `../nccl` repo, `src/transport/net_ib/gin.cc` maps the Gin IB transport to GDAKI when the GDAKI path is selected. The NCCL GDAKI device implementation in `src/include/nccl_device/gin/gdaki/gin_gdaki.h` lowers the `ncclGin` operations to DOCA GPUNetIO device verbs.

DeepEP EPv2 uses two address domains:

- LSA/NVLink/symmetric memory path: `NCCLGin::get_sym_ptr` resolves local or LSA peer pointers with `ncclGetLsaPointer`, then kernels can use direct stores or TMA.
- RDMA/GDAKI path: `NCCLGin::put`, `put_value`, `signal`, `get`, `flush_async`, and `wait` go through NCCL Gin. For GDAKI, NCCL maps these to DOCA GPUNetIO device operations.

Relevant `main` files:

- `README.md`
- `docs/legacy.md`
- `docs/nvshmem.md`
- `deep_ep/buffers/elastic.py`
- `csrc/kernels/backend/nccl.cu`
- `deep_ep/include/deep_ep/common/handle.cuh`
- `deep_ep/include/deep_ep/impls/dispatch.cuh`
- `deep_ep/include/deep_ep/impls/combine.cuh`
- `deep_ep/include/deep_ep/impls/engram_fetch.cuh`

Relevant sibling NCCL files:

- `../nccl/src/transport/net_ib/gin.cc`
- `../nccl/src/include/nccl_device/gin/gdaki/gin_gdaki.h`

The bottom NCCL GDAKI operations I found under `gin_gdaki.h` are:

- RDMA writes/signals/counters:
  - `doca_gpu_dev_verbs_put`
  - `doca_gpu_dev_verbs_put_signal`
  - `doca_gpu_dev_verbs_put_counter`
  - `doca_gpu_dev_verbs_put_signal_counter`
- small value writes:
  - `doca_gpu_dev_verbs_p`
  - `doca_gpu_dev_verbs_p_signal`
- RDMA reads:
  - `doca_gpu_dev_verbs_get`
- completion/progress:
  - `doca_gpu_dev_verbs_mcst`
  - `doca_gpu_dev_verbs_poll_one_cq_at`
  - `doca_gpu_dev_verbs_wait`
- ordering:
  - `doca_gpu_dev_verbs_fence_release`

In this stack, DeepEP's minimal functional contract is not "call DOCA"; it is:

- build a valid NCCL device communicator with Gin enabled,
- register the symmetric window,
- pass `ncclDevComm`, `ncclDevWindow`, and LSA device pointers into kernels,
- issue NCCL Gin device operations for remote writes/reads/signals and waits.

NCCL owns the actual GDAKI/DOCA GPUNetIO details.

### `hybrid-ep`: direct DOCA GPUNetIO path

Hybrid-EP's default multinode path uses direct DOCA GPUNetIO device verbs when `HYBRID_EP_MULTINODE=1` and `USE_NIXL` is not set. This path is separate from EPv2's NCCL Gin wrapper.

The relevant host setup is in:

- `csrc/hybrid_ep/buffer/internode_doca.cuh`
- `csrc/hybrid_ep/buffer/internode_doca.cu`

The relevant GPU kernel call sites are in:

- `csrc/hybrid_ep/backend/hybrid_ep_backend.cuh`

Host-side setup does the following:

1. Discover/open the IB device and allocate an IB protection domain.
2. Create or initialize the DOCA GPU handler.
3. Allocate/register doorbell/UAR related memory for GPU access.
4. Register CUDA buffers with `ibv_reg_mr`.
5. Create DOCA GPU verbs QPs using `doca_gpu_verbs_create_qp_hl`.
6. Fill QP attributes with `doca_verbs_*` setters.
7. Transition QPs through INIT/RTR/RTS with `doca_verbs_qp_modify`.
8. Exchange peer QPN/LID/GID/rkey/address metadata through the process group.
9. Export device QP pointers with `doca_gpu_verbs_get_qp_dev`.
10. Copy device QP arrays and MR metadata to GPU memory.

Device-side Hybrid-EP kernels then build WQEs directly:

- reserve work queue slots:
  - `doca_gpu_dev_verbs_reserve_wq_slots`
- get WQE locations:
  - `doca_gpu_dev_verbs_get_wqe_ptr`
- prepare data RDMA writes:
  - `doca_gpu_dev_verbs_wqe_prepare_write`
- prepare completion atomics/signals:
  - `doca_gpu_dev_verbs_wqe_prepare_atomic`
- publish and ring the NIC doorbell:
  - `doca_gpu_dev_verbs_mark_wqes_ready`
  - `doca_gpu_dev_verbs_submit_db`
- poll send completion:
  - `doca_gpu_dev_verbs_poll_cq`
  - `doca_gpu_dev_verbs_qp_get_cq_sq`

The hybrid kernel uses the DOCA path for inter-node transfer and combines it with its own NVLink/TMA staging for intra-node work. The data payload is sent by RDMA write WQEs; completion is delivered by a final atomic/signal WQE.

### `hybrid-ep`: NIXL path is UCX in this checkout

When `USE_NIXL=1`, Hybrid-EP uses:

- `csrc/hybrid_ep/buffer/internode_nixl.cuh`
- `csrc/hybrid_ep/buffer/internode_nixl.cu`
- `csrc/hybrid_ep/buffer/nixl_connector.h`
- `csrc/hybrid_ep/buffer/nixl_connector.cu`
- `csrc/hybrid_ep/backend/hybrid_ep_backend.cuh`

`HybridEP_NIXLConnector` performs:

1. create NIXL agent config,
2. create a `nixlAgent`,
3. call `agent->getPluginParams("UCX", ...)`,
4. set UCX/NIXL params such as `ucx_error_handling_mode`, `num_workers`, and `ucx_num_device_channels`,
5. call `agent->createBackend("UCX", ...)`,
6. register GPU buffers with `agent->registerMem`,
7. publish local metadata with `agent->sendLocalMD`,
8. fetch/check remote metadata with `fetchRemoteMD` and `checkRemoteMD`,
9. exchange peer info through NIXL notifications,
10. wire up UCX with `makeConnection`,
11. create local and remote memory views with `prepMemView`,
12. build GPU contexts consumed by the Hybrid-EP kernels.

The Hybrid-EP GPU kernels call:

- `nixlPut<nixl_gpu_level_t::THREAD>`
- `nixlAtomicAdd<nixl_gpu_level_t::THREAD>`

In `../nixl/src/api/gpu/ucx/nixl_device.cuh`, these become UCX GPU device API calls:

- `ucp_device_put`
- `ucp_device_counter_inc`
- `ucp_device_progress_req`
- `ucp_device_get_ptr`

The NIXL UCX backend in `../nixl/src/plugins/ucx` registers memory, packs rkeys, creates memory views, and configures UCX features including RMA, AMO, and device support when built with UCX GPU device API support.

The NIXL GPUNETIO plugin exists in:

- `../nixl/src/plugins/gpunetio/README.md`
- `../nixl/src/plugins/gpunetio/gpunetio_backend.cpp`
- `../nixl/src/plugins/gpunetio/gpunetio_kernels.cu`

That plugin uses DOCA GPUNetIO and its own CUDA-stream kernel to issue RDMA read/write work, but DeepEP `hybrid-ep` does not choose it. Therefore it is an adjacent available NIXL backend, not the invoked DeepEP path I found.

### `../nixl/examples/device/ep`: NIXL EP reference implementation

NIXL EP is not another bottom technology. It is a complete EP dispatch/combine implementation built above the NIXL device API. The local README describes the exposed shape:

- `Buffer(rank_id, ...)`
- `update_memory_buffers(num_ranks, num_experts_per_rank, num_rdma_bytes, num_nvl_bytes=0)`
- `connect_ranks(remote_ranks, activate=True)`
- `disconnect_ranks(remote_ranks)`
- `dispatch(...)`
- `combine(...)`

The Python facade in `../nixl/examples/device/ep/nixl_ep/buffer.py` chooses low-latency mode by default, supports metadata exchange through torch distributed, MPI, or TCPStore, and exposes mask operations for elastic low-latency membership. If `disable_ll_nvlink` is requested, it sets `UCX_TLS=^cuda_ipc`, which forces the low-latency path away from CUDA IPC/NVLink shortcuts.

The C++/CUDA implementation is concentrated in:

- `../nixl/examples/device/ep/csrc/nixl_ep.hpp`
- `../nixl/examples/device/ep/csrc/nixl_ep.cpp`
- `../nixl/examples/device/ep/csrc/kernels/api.cuh`
- `../nixl/examples/device/ep/csrc/kernels/nixl_ep_ll.cu`
- `../nixl/examples/device/ep/csrc/kernels/nixl_ep_ht.cu`

Host setup in `Buffer::_nixl_agent_init` mirrors the Hybrid-EP NIXL path:

1. create a `nixlAgent`,
2. call `agent->getPluginParams("UCX", ...)`,
3. set `ucx_num_device_channels`, `ucx_error_handling_mode`, and `num_workers`,
4. call `agent->createBackend("UCX", ...)`,
5. add the UCX backend handle to `extra_params.backends`,
6. register RDMA, sync, sync-count, and optional HT-barrier buffers with `agent->registerMem`,
7. publish local metadata with `sendLocalMD` when `NIXL_ETCD_ENDPOINTS` is configured.

Rank connection is where NIXL EP adds behavior beyond a simple transport wrapper:

- `connect_ranks` filters already-connected ranks, updates `num_ranks`, optionally keeps new low-latency ranks masked with `activate=false`, loads or fetches remote metadata, exchanges `NixlPeerInfo` notifications, destroys old memory views, and recreates local/remote/barrier memory views.
- In high-throughput mode with NVLink buffers, `connect_ranks` asserts if called more than once, so this path is not dynamically elastic today.
- `disconnect_ranks` first masks the departing ranks, then destroys memory views, cleans peer info, invalidates remote metadata, removes ranks from `remote_ranks`, and recreates memory views for the remaining peers.

`_nixl_ep_memory_views_create` prepares the GPU handles consumed by kernels:

- local RDMA/sync descriptors -> `agent->prepMemView(local_descs, gpu_ctx.local_mvh, ...)`,
- remote RDMA descriptors -> `agent->prepMemView(remote_descs, gpu_ctx.remote_mvh, ...)`,
- remote sync descriptors -> `agent->prepMemView(barrier_descs, gpu_ctx.barrier_mvh, ...)`,
- high-throughput barrier descriptors -> `agent->prepMemView(ht_barrier_descs, gpu_ctx.ht_barrier_mvh, ...)`.

The GPU-side low-latency kernels use two paths per target rank:

- call `nixlGetPtr(gpu_ctx.remote_mvh, dst_rank)` and directly store when the peer is locally mapped, such as a CUDA IPC/NVLink case,
- otherwise build `nixlMemViewElem` objects from `gpu_ctx.local_mvh` and `gpu_ctx.remote_mvh`, then issue `nixlPut<nixl_gpu_level_t::WARP>` for payloads and `nixlAtomicAdd` for expert counts/completion.

The high-throughput kernels use a more structured RDMA/NVLink channel layout. They still use the same NIXL GPU primitives: `nixlPut` for RDMA channel payload and metadata movement, and `nixlAtomicAdd` for channel tails, heads, and HT barriers.

So NIXL EP fits the grand view as:

```text
NIXL EP Buffer
  -> NIXL UCX backend and memory views
  -> NIXL GPU API: nixlPut / nixlAtomicAdd / nixlGetPtr
  -> UCX UCP device API
  -> UCX UCT device lane
  -> RC_MLX5_GDA and GPUNETIO helpers if UCX selects the mlx5 GDA lane
  -> opaque CUDA / mlx5 DevX / verbs / kernel / NIC execution
```

It is therefore an upper-layer peer of Hybrid-EP's NIXL path, not a lower layer underneath Hybrid-EP. Hybrid-EP NIXL is a DeepEP consumer of NIXL; `../nixl/examples/device/ep` is NIXL's own EP implementation using the same class of NIXL/UCX GPU one-sided primitives.

### `../ucx`: UCX device API under the NIXL path

The invoked NIXL stacks, namely Hybrid-EP's NIXL path and `../nixl/examples/device/ep`, reach UCX through NIXL's UCX plugin. This is the path I traced:

```text
HybridEP NIXL connector or NIXL EP Buffer
  -> NIXL UCX backend
  -> NIXL GPU API
  -> UCX UCP device API
  -> UCX UCT device dispatcher
  -> UCX RC_GDA transport
  -> GPUNETIO device helpers for MLX5 WQE stores and doorbells
  -> opaque CUDA driver / mlx5 DevX / verbs / kernel / NIC execution
```

NIXL invokes UCX through these interfaces:

- `../nixl/src/plugins/ucx/ucx_utils.cpp`
  - requests `UCP_FEATURE_RMA | UCP_FEATURE_AMO32 | UCP_FEATURE_AMO64 | UCP_FEATURE_AM`,
  - adds `UCP_FEATURE_DEVICE` when built with `HAVE_UCX_GPU_DEVICE_API`,
  - sets `RNDV_THRESH=inf`, `MAX_RMA_RAILS=2`, `IB_PCI_RELAXED_ORDERING=try`, `RCACHE_MAX_UNRELEASED=1024`,
  - sets `RC_GDA_NUM_CHANNELS` for UCX 1.21+.
- `../nixl/src/plugins/ucx/ucx_backend.cpp`
  - `registerMem` -> `nixlUcxContext::memReg` -> UCX memory registration,
  - `registerMem` -> `nixlUcxContext::packRkey`,
  - `deregisterMem` -> `nixlUcxContext::memDereg`,
  - `prepMemView(remote)` -> `nixl::ucx::createMemList(remote, worker_id, worker)`,
  - `prepMemView(local)` -> `nixl::ucx::createMemList(local, worker)`,
  - `releaseMemView` -> `nixl::ucx::releaseMemList`.
- `../nixl/src/plugins/ucx/mem_list.cpp`
  - remote memory view -> `ucp_device_remote_mem_list_create`,
  - local memory view -> `ucp_device_local_mem_list_create`,
  - release -> `ucp_device_mem_list_release`.
- `../nixl/src/api/gpu/ucx/nixl_device.cuh`
  - `nixlPut` -> `ucp_device_put`,
  - `nixlAtomicAdd` -> `ucp_device_counter_inc`,
  - `nixlGpuGetXferStatus` -> `ucp_device_progress_req`,
  - `nixlGetPtr` -> `ucp_device_get_ptr`.

NIXL defaults to `UCP_DEVICE_FLAG_NODELAY` and clears it only when the NIXL GPU `defer` flag is set.

The UCX files that implement the invoked path are:

- `../ucx/src/ucp/api/ucp.h`
- `../ucx/src/ucp/api/device/ucp_host.h`
- `../ucx/src/ucp/api/device/ucp_device_impl.h`
- `../ucx/src/ucp/core/ucp_device.c`
- `../ucx/src/ucp/wireup/select.c`
- `../ucx/src/uct/api/device/uct_device_types.h`
- `../ucx/src/uct/api/device/uct_device_impl.h`
- `../ucx/src/uct/ib/base/ib_md.c`
- `../ucx/src/uct/ib/mlx5/gdaki/gdaki.c`
- `../ucx/src/uct/ib/mlx5/gdaki/gdaki.cuh`

At the UCX UCP host/device layer:

- `ucp_device_local_mem_list_create` checks CUDA-local memory-list parameters, selects a worker interface for the local CUDA device, packs each local element with `uct_md_mem_elem_pack`, and exports the descriptor-list handle into CUDA memory with `ucp_mem_do_alloc` plus `ucp_mem_type_unpack`.
- `ucp_device_remote_mem_list_create` checks that each remote element has a `ucp_ep_h` and `ucp_rkey_h`, waits for the endpoint to be connected when CUDA IPC cannot satisfy the access, looks up a device lane with `ucp_device_mem_list_lane_lookup`, obtains the underlying device endpoint through `uct_ep_get_device_ep`, packs the remote address and rkey with `uct_md_mem_elem_pack`, and exports that handle into CUDA memory.
- `ucp_device_put` unpacks the local and remote memory-list entries, then calls `uct_device_ep_put`.
- `ucp_device_counter_inc` unpacks the remote memory-list entry, then calls `uct_device_ep_atomic_add`.
- `ucp_device_progress_req` calls `uct_device_ep_progress` and `uct_device_ep_check_completion`.
- `ucp_device_get_ptr` calls `uct_device_ep_get_ptr`, which is useful for CUDA IPC local mappings but is not the inter-node RC_GDA RDMA data path.

UCX wireup makes this path available only when `UCP_FEATURE_DEVICE` is requested. `../ucx/src/ucp/wireup/select.c` adds "device remote memory access" lanes with `UCT_IFACE_FLAG_DEVICE_EP`.

The GPU-facing UCP calls used by NIXL map as follows:

| NIXL GPU call | UCX UCP device call | UCX UCT device call |
| --- | --- | --- |
| `nixlPut` | `ucp_device_put` | `uct_device_ep_put` |
| `nixlAtomicAdd` | `ucp_device_counter_inc` | `uct_device_ep_atomic_add` |
| request polling | `ucp_device_progress_req` | `uct_device_ep_progress` + `uct_device_ep_check_completion` |
| remote pointer query | `ucp_device_get_ptr` | `uct_device_ep_get_ptr` |

At the UCT device layer, the dispatch is explicit:

- `../ucx/src/uct/api/device/uct_device_types.h` defines the device transport ids:
  - `UCT_DEVICE_TL_RC_MLX5_GDA` for inter-node mlx5 GDA RDMA,
  - `UCT_DEVICE_TL_CUDA_IPC` for local CUDA IPC.
- `../ucx/src/uct/api/device/uct_device_impl.h`
  - `uct_device_ep_put` dispatches `UCT_DEVICE_TL_RC_MLX5_GDA` to `uct_rc_mlx5_gda_ep_put`,
  - `uct_device_ep_atomic_add` dispatches `UCT_DEVICE_TL_RC_MLX5_GDA` to `uct_rc_mlx5_gda_ep_atomic_add`,
  - `uct_device_ep_progress` dispatches to `uct_rc_mlx5_gda_ep_progress`,
  - `uct_device_ep_check_completion` dispatches to `uct_rc_mlx5_gda_ep_check_completion`,
  - `uct_device_ep_get_ptr` has CUDA IPC support but no RC_GDA pointer path.

At the UCX RC_GDA layer:

- `../ucx/src/uct/ib/base/ib_md.c` exposes the GDA capability knobs used by this transport, including `GPU_DIRECT_RDMA`, `GDA_MAX_HCA_PER_GPU`, `GDA_DMABUF_ENABLE`, and `GDA_RETAIN_INACTIVE_CTX`.
- `../ucx/src/uct/ib/mlx5/gdaki/Makefile.am` builds `libuct_ib_mlx5_gda.la` from `gdaki.c` when CUDA is available and packages the GPUNETIO device headers used by `gdaki.cuh`.
- `../ucx/src/uct/ib/mlx5/gdaki/gdaki.c` performs the host setup:
  - checks DMA-BUF or `nvidia_peermem` GPU memory registration support,
  - checks UAR support for GPU doorbell mapping,
  - allocates CUDA memory with `cuMemAlloc`,
  - registers GPU memory as mlx5 DevX UMEM with `mlx5dv_devx_umem_reg_ex` or `mlx5dv_devx_umem_reg`,
  - creates CQs and QPs through UCX mlx5 DevX helpers,
  - connects RC QPs with `uct_rc_mlx5_iface_common_devx_connect_qp`,
  - maps the QP blueflame/UAR doorbell page to the GPU with `cuMemHostRegister` and `cuMemHostGetDevicePointer`,
  - fills the GPU-side `uct_rc_gdaki_dev_ep_t` endpoint, including atomic buffer address/lkey, WQE base, WQE count, channel mask, QP numbers, SQ doorbell pointer, DB records, CQ buffer, and `qpn_ds`.
- `../ucx/src/uct/ib/mlx5/gdaki/gdaki_dev.h` defines the CUDA-resident endpoint and QP structures consumed by the GPU fast path.
- `../ucx/src/uct/ib/mlx5/gdaki/gdaki.cuh` performs the GPU fast path:
  - includes `gpunetio/device/doca_gpunetio_dev_verbs_qp.cuh` and MLX5 WQE definitions,
  - `uct_rc_mlx5_gda_ep_put` posts `MLX5_OPCODE_RDMA_WRITE`,
  - `uct_rc_mlx5_gda_ep_atomic_add` posts `MLX5_OPCODE_ATOMIC_FA`,
  - both enter `uct_rc_mlx5_gda_ep_single`,
  - `uct_rc_mlx5_gda_ep_single` reserves one SQ WQE, prepares either an RDMA-write or atomic-fetch-add WQE, and submits it,
  - `uct_rc_mlx5_gda_wqe_prepare_put_or_atomic` writes the MLX5 control, remote-address, data, and atomic segments into GPU-visible WQE memory,
  - `uct_rc_mlx5_gda_db` marks WQEs ready, updates the doorbell record, and rings the GPU-mapped SQ doorbell,
  - `uct_rc_mlx5_gda_parse_cqe` and `uct_rc_mlx5_gda_ep_check_completion` read CQE memory and interpret completion or error state.

The GPUNETIO device helper calls that UCX uses at this lower layer are visible under `../ucx/src/uct/ib/mlx5/gdaki/gpunetio/device/`:

- `doca_gpu_dev_verbs_store_wqe_seg` stores WQE segments from GPU code,
- `doca_gpu_dev_verbs_bswap16/32/64` prepares MLX5 big-endian fields,
- `doca_gpu_dev_common_mark_wqes_ready` coordinates ready WQE indices,
- `doca_gpu_dev_common_update_dbr` updates the doorbell record,
- `doca_gpu_dev_common_prepare_db`, `doca_gpu_dev_common_write_db`, and `doca_gpu_dev_common_ring_db` prepare and write the GPU doorbell.

The bottom visible in source is therefore not just `uct_rc_mlx5_gda_*`. The visible bottom consists of:

- host-side CUDA plus mlx5 DevX setup for GPU-visible UMEM, CQ, QP, WQE memory, DB records, and UAR doorbell pages,
- device-side MLX5 WQE construction in GPU memory,
- device-side DB record update and GPU MMIO doorbell write,
- device-side CQE polling and completion interpretation.

Below that point, the behavior is opaque to this source tree:

- CUDA driver handling of GPU memory allocation, host registration, and GPU-visible mappings,
- mlx5 DevX and verbs implementation of UMEM/QP/CQ/UAR objects,
- DMA-BUF or peer-memory kernel support for GPU memory registration,
- mlx5 kernel driver and NIC firmware execution of WQEs and doorbells,
- the actual PCIe/NVLink/NIC transaction and remote memory update.

The minimal required interfaces for the NIXL/UCX/RC_GDA path are:

- NIXL-visible setup and device API:
  - backend creation for `"UCX"`,
  - `registerMem`, `deregisterMem`, rkey metadata exchange, and endpoint connection,
  - `prepMemView(local)`, `prepMemView(remote)`, `releaseMemView`,
  - `nixlPut` and `nixlAtomicAdd`; `nixlGpuGetXferStatus` only when callers pass explicit transfer-status handles,
  - `nixlGetPtr` only for mapped-pointer paths such as CUDA IPC.
- UCX UCP host/device API:
  - `UCP_FEATURE_DEVICE` plus RMA/AMO features,
  - UCX memory registration and rkey packing/unpacking behind NIXL's `memReg` and `packRkey`,
  - `ucp_device_local_mem_list_create`,
  - `ucp_device_remote_mem_list_create`,
  - `ucp_device_mem_list_release`,
  - `ucp_device_put`,
  - `ucp_device_counter_inc`,
  - `ucp_device_progress_req` when explicit transfer-status handles are used,
  - `ucp_device_get_ptr` only when local pointer mapping is used.
- UCX UCT and RC_GDA API:
  - `uct_ep_get_device_ep`,
  - `uct_device_ep_put`,
  - `uct_device_ep_atomic_add`,
  - `uct_device_ep_progress` and `uct_device_ep_check_completion` when explicit transfer-status handles are used,
  - `uct_rc_mlx5_gda_ep_put`,
  - `uct_rc_mlx5_gda_ep_atomic_add`,
  - `uct_rc_mlx5_gda_reserv_wqe`,
  - `uct_rc_mlx5_gda_wqe_prepare_put_or_atomic`,
  - `uct_rc_mlx5_gda_db`,
  - `uct_rc_mlx5_gda_ep_check_completion`.
- Bottom setup and GPUNETIO helper requirements:
  - DMA-BUF or `nvidia_peermem` GPU memory registration support,
  - mlx5 DevX UMEM/QP/CQ/UAR creation and RC QP connection,
  - CUDA mapping of the doorbell page into the GPU address space,
  - GPUNETIO device helper calls for WQE segment stores, byte swapping, DB record update, doorbell write, and CQE interpretation.

In one line, the path is:

```text
HybridEP_NIXLConnector or NIXL EP Buffer
  -> NIXL UCX backend
  -> ucp_device_{local,remote}_mem_list_create + nixlPut/nixlAtomicAdd
  -> ucp_device_put/ucp_device_counter_inc
  -> uct_device_ep_put/uct_device_ep_atomic_add
  -> uct_rc_mlx5_gda_ep_put/uct_rc_mlx5_gda_ep_atomic_add
  -> GPUNETIO helper based MLX5 WQE construction, GPU doorbell, and CQ polling
  -> opaque mlx5/verbs/DevX/kernel/NIC execution
```

This is a different integration point than `hybrid-ep`'s default DOCA path: the default path has DeepEP directly building DOCA WQEs, while the NIXL path lets UCX own lane selection, endpoint materialization, memory-list packing, and the RC GDA WQE implementation.

### Local DOCA GPUNetIO implementation

The local `../gpunetio` repo confirms the bottom API shape:

- Host-side setup:
  - create a DOCA GPU handler,
  - register memory with verbs,
  - create/export QPs and CQs,
  - transition QPs,
  - make QP/CQ state available to GPU code.
- Device-side operations:
  - high-level put/read/atomic/counter helpers,
  - low-level WQE preparation helpers,
  - doorbell submission,
  - CQ polling.

Relevant local files:

- `../gpunetio/README.md`
- `../gpunetio/include/doca_gpunetio_device.h`
- `../gpunetio/include/device/doca_gpunetio_dev_verbs_qp.cuh`
- `../gpunetio/src/doca_gpunetio_high_level.cpp`
- `../gpunetio/src/doca_verbs_*`

Below the open-source wrapper layer, the remaining bottom is opaque DOCA/verbs/DevX/driver behavior. For the purpose of DeepEP source analysis, `doca_gpu_dev_verbs_*`, `doca_verbs_*`, `doca_gpu_*`, `ibv_reg_mr`, and MLX5 DevX calls are the bottom layer that the open code exposes.

### Minimal bottom-layer interface set for DOCA GPUNetIO/GDAKI

For DeepEP EPv2 through NCCL Gin:

- Host layer:
  - `ncclDevCommCreate`
  - `ncclCommWindowRegister`
  - `ncclGetLsaDevicePointer`
  - NCCL Gin/GDAKI context and MR registration inside NCCL
- Device layer:
  - `ncclGin::put`
  - `ncclGin::putValue`
  - `ncclGin::signal`
  - `ncclGin::get`
  - `ncclGin::flushAsync`
  - `ncclGin::wait`
- Actual GDAKI/DOCA bottom inside NCCL:
  - `doca_gpu_dev_verbs_put*`
  - `doca_gpu_dev_verbs_p*`
  - `doca_gpu_dev_verbs_get`
  - `doca_gpu_dev_verbs_mcst`
  - `doca_gpu_dev_verbs_poll_one_cq_at`
  - `doca_gpu_dev_verbs_wait`

For Hybrid-EP's direct DOCA path:

- Host layer:
  - `doca_gpu_create` or equivalent DOCA GPU handler setup
  - `ibv_reg_mr`
  - `doca_gpu_verbs_create_qp_hl`
  - `doca_verbs_qp_modify`
  - `doca_gpu_verbs_get_qp_dev`
  - peer QP/MR metadata exchange
- Device layer:
  - `doca_gpu_dev_verbs_reserve_wq_slots`
  - `doca_gpu_dev_verbs_get_wqe_ptr`
  - `doca_gpu_dev_verbs_wqe_prepare_write`
  - `doca_gpu_dev_verbs_wqe_prepare_atomic`
  - `doca_gpu_dev_verbs_mark_wqes_ready`
  - `doca_gpu_dev_verbs_submit_db`
  - `doca_gpu_dev_verbs_poll_cq`

These are the minimum pieces needed for upper layers to perform GPU-initiated one-sided RDMA writes plus completion signaling.

For Hybrid-EP's NIXL/UCX path and `../nixl/examples/device/ep`:

- NIXL EP upper layer:
  - Python-facing `Buffer`, `update_memory_buffers`, `connect_ranks`, `disconnect_ranks`, `dispatch`, and `combine`,
  - C++ `_nixl_agent_init`, `_nixl_agents_connect`, `_nixl_agents_disconnect`, `_nixl_agents_peer_info_gather`, and `_nixl_ep_memory_views_create`,
  - low-latency `mask_buffer` and `update_mask_buffer`/`query_mask_buffer`/`clean_mask_buffer` for elastic rank activation and removal,
  - CUDA IPC handle exchange for the local/NVLink mapped-pointer shortcut when enabled.
- NIXL common setup/device layer:
  - `agent->getPluginParams("UCX", ...)`
  - `agent->createBackend("UCX", ...)`
  - `registerMem`, `deregisterMem`, remote metadata/rkey exchange, and endpoint connection
  - `prepMemView(local)`, `prepMemView(remote)`, `releaseMemView`
  - `nixlPut` and `nixlAtomicAdd`; `nixlGpuGetXferStatus` only when callers pass explicit transfer-status handles
  - `nixlGetPtr` only for mapped-pointer paths such as CUDA IPC
- UCX feature and device-lane selection:
  - `UCP_FEATURE_RMA`, `UCP_FEATURE_AMO32`, `UCP_FEATURE_AMO64`, `UCP_FEATURE_AM`
  - `UCP_FEATURE_DEVICE`
  - `RC_GDA_NUM_CHANNELS`
  - `UCT_IFACE_FLAG_DEVICE_EP`
  - `UCT_DEVICE_TL_RC_MLX5_GDA` when UCX selects the inter-node mlx5 GDA lane
- UCP host/device memory-list and GPU API:
  - `ucp_device_local_mem_list_create`
  - `ucp_device_remote_mem_list_create`
  - `ucp_device_mem_list_release`
  - `ucp_device_put`
  - `ucp_device_counter_inc`
  - `ucp_device_progress_req` when explicit transfer-status handles are used
  - `ucp_device_get_ptr` only when local pointer mapping is used
- UCT dispatch and RC_GDA operations when that lane is selected:
  - `uct_ep_get_device_ep`
  - `uct_device_ep_put`
  - `uct_device_ep_atomic_add`
  - `uct_device_ep_progress` and `uct_device_ep_check_completion` when explicit transfer-status handles are used
  - `uct_rc_mlx5_gda_ep_put`
  - `uct_rc_mlx5_gda_ep_atomic_add`
  - `uct_rc_mlx5_gda_reserv_wqe`
  - `uct_rc_mlx5_gda_wqe_prepare_put_or_atomic`
  - `uct_rc_mlx5_gda_db`
  - `uct_rc_mlx5_gda_ep_check_completion`
- Host setup and GPUNETIO helper bottom visible in source:
  - CUDA memory allocation and mapping through `cuMemAlloc`, `cuMemHostRegister`, and `cuMemHostGetDevicePointer`
  - mlx5 DevX UMEM/QP/CQ/UAR setup through `mlx5dv_devx_umem_reg_ex` or `mlx5dv_devx_umem_reg` plus UCX mlx5 DevX helpers
  - RC QP connection through `uct_rc_mlx5_iface_common_devx_connect_qp`
  - GPUNETIO helper calls such as `doca_gpu_dev_verbs_store_wqe_seg`, `doca_gpu_dev_verbs_bswap16/32/64`, `doca_gpu_dev_common_mark_wqes_ready`, `doca_gpu_dev_common_update_dbr`, and `doca_gpu_dev_common_ring_db`

This set is the minimum needed for either Hybrid-EP's NIXL connector or NIXL EP's own `Buffer` implementation to perform GPU-issued RDMA writes and remote counter increments when UCX selects RC_GDA. The opaque boundary is below the CUDA driver mappings, mlx5 DevX/verbs objects, peer-memory or DMA-BUF registration, mlx5 kernel driver, and NIC firmware.

### DOCA/GDAKI flow

```mermaid
flowchart TD
    main["main EPv2 ElasticBuffer"] --> ncclHost["NCCL host setup: comm, devComm, window"]
    ncclHost --> ginWrap["DeepEP NCCLGin wrapper"]
    ginWrap --> ncclGdaki["NCCL GIN_IB_GDAKI"]
    ncclGdaki --> docaHL["DOCA GPUNetIO high-level device verbs"]

    hybridDoca["hybrid-ep HybridEPBuffer, USE_NIXL=0"] --> rdmaCoord["RDMACoordinator"]
    rdmaCoord --> docaHost["DOCA QP/MR/device-QP setup"]
    docaHost --> docaLL["DOCA low-level WQE API in GPU kernels"]

    hybridNixl["hybrid-ep HybridEPBuffer, USE_NIXL=1"] --> nixlAgent["NIXL agent and memory views"]
    nixlEp["../nixl/examples/device/ep Buffer"] --> nixlAgent
    nixlAgent --> nixlGpu["NIXL GPU API: nixlPut / nixlAtomicAdd / nixlGetPtr"]
    nixlAgent --> ucxMemList["UCX UCP host: memory registration, rkeys, device memory lists"]
    ucxMemList --> ucxUcp["UCX UCP device: ucp_device_put / counter_inc / progress"]
    nixlGpu --> ucxUcp
    ucxUcp --> ucxUct["UCX UCT dispatch: uct_device_ep_put / atomic_add"]
    ucxUct --> ucxGdaHost["UCT RC_MLX5_GDA host: GPU UMEM, QP/CQ/UAR, doorbell mapping"]
    ucxGdaHost --> ucxGdaDev["UCT RC_MLX5_GDA device: WQE reserve, RDMA write/atomic WQE, CQ poll"]
    ucxGdaDev --> ucxGpunetio["GPUNETIO helpers: WQE segment stores, DBR update, GPU doorbell"]

    docaHL --> docaDriver["Opaque DOCA/CUDA/verbs/DevX/mlx5 driver and NIC layer"]
    docaLL --> docaDriver
    ucxGpunetio --> docaDriver
```

## NVSHMEM IBGDA

### Shared NVSHMEM/IBGDA substrate

This section is not meant to be another branch-specific path. It describes the common NVSHMEM/IBGDA substrate shared by `main` legacy, `hybrid-ep` legacy, `antgroup-opt`, `eager-rdma`, and `trmt-zero-copy`. The branch subsections below start from this common base and then call out each branch's baseline wiring or protocol differences.

The shared legacy DeepEP path initializes NVSHMEM and then calls copied NVSHMEM internal IBGDA device helpers directly from DeepEP kernels. The important point is that DeepEP is not only using public `nvshmem_put` style APIs. Its kernels include a copied `ibgda_device.cuh` and call internal helpers such as `nvshmemi_ibgda_put_nbi_warp` and `nvshmemi_ibgda_amo_nonfetch_add`.

Common setup in legacy branches:

- Python sets environment variables:
  - `NVSHMEM_DISABLE_P2P`
  - `NVSHMEM_IB_ENABLE_IBGDA=1`
  - `NVSHMEM_IBGDA_NUM_RC_PER_PE`
  - `NVSHMEM_QP_DEPTH`
  - `NVSHMEM_MAX_TEAMS`
  - `NVSHMEM_DISABLE_NVLS`
  - `NVSHMEM_CUMEM_GRANULARITY`
  - sometimes `NVSHMEM_DISABLE_MNNVL`
  - in eager mode, `NVSHMEM_IB_ENABLE_RELAXED_ORDERING=0`
- C++ calls NVSHMEM host APIs:
  - `nvshmemx_get_uniqueid`
  - `nvshmemx_set_attr_uniqueid_args`
  - `nvshmemx_init_attr`
  - `nvshmem_team_split_strided`
  - `nvshmem_align`
  - `nvshmem_free`
  - `nvshmemx_barrier_all_on_stream`
  - `nvshmem_barrier_all`
  - `nvshmem_sync`
  - `nvshmem_sync_all`
  - `nvshmem_finalize`

DeepEP then allocates symmetric RDMA buffers and passes the RDMA buffer pointer, per-rank pointers, and buffer layouts into CUDA kernels.

The copied IBGDA helper exposes:

- device state:
  - `ibgda_get_state`
  - `ibgda_get_rc`
  - QP state and QP mapping
- key/address lookup:
  - lkey/rkey lookup,
  - remote heap address calculation,
  - local P2P pointer lookup through `nvshmemi_get_p2p_ptr`
- work queue management:
  - `ibgda_reserve_wqe_slots`
  - `ibgda_get_wqe_ptr`
  - `ibgda_submit_requests`
  - `ibgda_post_send`
  - `ibgda_quiet`
- one-sided operations:
  - `nvshmemi_ibgda_rma_p`
  - `nvshmemi_ibgda_put_nbi_warp`
  - `nvshmemi_ibgda_amo_nonfetch_add`
  - `nvshmemi_ibgda_quiet`

The local `../nvshmem` implementation confirms that these helpers ultimately operate on NVSHMEM IBGDA device state, QPs, CQs, lkeys/rkeys, WQE slots, doorbell records, and CQ polling.

Relevant local NVSHMEM files:

- `../nvshmem/src/include/non_abi/device/pt-to-pt/ibgda_device.cuh`
- `../nvshmem/src/include/device_host_transport/nvshmem_common_ibgda.h`
- `../nvshmem/src/modules/transport/ibgda`

### `main`: baseline legacy NVSHMEM/IBGDA path

On `main`, this is the baseline branch-specific consumer of the shared substrate above. EPv2 is the default modern path, but the legacy NVSHMEM/IBGDA path remains in:

- `docs/legacy.md`
- `docs/nvshmem.md`
- `deep_ep/buffers/legacy.py`
- `csrc/kernels/backend/nvshmem.cu`
- `csrc/legacy/buffer.hpp`
- `csrc/kernels/legacy/ibgda_device.cuh`
- `csrc/kernels/legacy/internode.cu`
- `csrc/kernels/legacy/internode_ll.cu`

Normal internode dispatch/combine:

- uses NVSHMEM symmetric RDMA buffers for inter-node staging,
- sends token metadata and payloads with `nvshmemi_ibgda_put_nbi_warp`,
- updates remote tail/count flags with `nvshmemi_ibgda_amo_nonfetch_add`,
- calls `nvshmemi_ibgda_quiet`/QP quieting when completion is required,
- uses `nvshmemi_get_p2p_ptr` for local/intra-node pointer shortcuts when possible.

Low-latency dispatch/combine:

- uses pure RDMA/IBGDA between all ranks,
- requires all low-latency ranks to be visible through NVSHMEM/IBGDA,
- sends counts/flags through `nvshmemi_ibgda_rma_p` or atomics,
- sends token payloads through `nvshmemi_ibgda_put_nbi_warp`,
- relies on per-peer/per-expert QP mapping and QP-depth assertions.

### `hybrid-ep`: legacy Buffer path

The `hybrid-ep` branch has both:

- the newer `HybridEPBuffer` implementation, and
- the older `Buffer`/legacy DeepEP path.

The legacy `Buffer` path retains the same NVSHMEM/IBGDA pattern as main V1:

- NVSHMEM unique ID exchange,
- IBGDA enablement through env vars,
- symmetric RDMA buffer allocation,
- direct calls into copied IBGDA helpers from `csrc/kernels/internode*.cu`.

This is separate from Hybrid-EP's direct DOCA and NIXL code under `csrc/hybrid_ep`.

### `antgroup-opt`: IBGDA with optimized scheduling

AntGroup-Opt is still an IBGDA branch. It changes how DeepEP schedules normal and low-latency traffic, not which bottom RDMA technology is used.

Evidence:

- Branch README lists:
  - `Normal-SMFree`: decouple communication kernel execution from NIC token transfer,
  - `LL-SBO`: overlap Down GEMM with Combine Send through signaling,
  - `LL-Layered`: rail-optimized forwarding and data merging.
- PR [#347](https://github.com/deepseek-ai/DeepEP/pull/347) describes the SM-free normal path as using a larger RDMA buffer so the NIC can transmit asynchronously while SMs resume compute.
- PR [#483](https://github.com/deepseek-ai/DeepEP/pull/483) is the SBO branch merged into `antgroup-opt`.
- PR [#500](https://github.com/deepseek-ai/DeepEP/pull/500) is the layered low-latency dispatch optimization.

Important local files:

- `README.md`
- `deep_ep/buffer.py`
- `csrc/kernels/internode.cu`
- `csrc/kernels/internode_ll.cu`
- `csrc/kernels/ibgda_device.cuh`

LL-layered dispatch changes the target of the actual RDMA write:

- it forwards data to the same local GPU index on the remote node first,
- then uses NVLink/P2P forwarding inside the destination node,
- it still sends metadata/payload/flags with IBGDA helpers.

LL-SBO combine adds dependency on GEMM completion signals:

- combine send waits on `comp_signal`/threshold per local expert block,
- once the block is ready, the IBGDA payload send proceeds,
- finish flags still use IBGDA atomic/add style signaling.

So the bottom set remains:

- `nvshmemi_ibgda_put_nbi_warp`
- `nvshmemi_ibgda_amo_nonfetch_add`
- `nvshmemi_ibgda_rma_p`
- `nvshmemi_ibgda_quiet`
- `nvshmemi_get_p2p_ptr`

### `eager-rdma`: IBGDA tagged RDMA writes

The `eager-rdma` branch is explicitly about reducing latency in the IBGDA low-latency path. Its README and PR [#437](https://github.com/deepseek-ai/DeepEP/pull/437) describe replacing the standard write-then-atomic ACK path with an eager layout that bundles data and per-token signals into a single RDMA write.

Important local files:

- `README.md`
- `deep_ep/buffer.py`
- `csrc/kernels/eager.h`
- `csrc/kernels/eager.cuh`
- `csrc/kernels/internode_ll.cu`
- `csrc/kernels/ibgda_device.cuh`

Standard low-latency IBGDA pattern:

1. send token payload with RDMA write,
2. send count/completion with RDMA atomic add,
3. receiver polls count/completion.

Eager pattern:

1. pack data into MTU-sized tiles,
2. attach a 16-byte signal/tag tail to each tile,
3. issue an IBGDA RDMA write for the data plus tag,
4. receiver polls the embedded tag directly,
5. avoid the separate atomic ACK on the critical path.

The local eager helper wraps send and receive buffers:

- `EagerRDMASendBuffer`
- `EagerRDMARecvBuffer`
- `EagerAutoAMO`

`EagerAutoAMO` is the key branch point:

- non-eager mode calls `nvshmemi_ibgda_amo_nonfetch_add`,
- eager mode calls `nvshmemi_ibgda_rma_p` to write the completion value/tag.

Payload transfer still uses IBGDA WQE posting through `nvshmemi_ibgda_put_nbi_warp`.

### `trmt-zero-copy`: IBGDA multi-SGE RDMA writes

The `trmt-zero-copy` branch targets normal internode dispatch/combine. PR [#453](https://github.com/deepseek-ai/DeepEP/pull/453) describes reducing SM occupancy through zero-copy and TMA offloading.

Important local files:

- `deep_ep/buffer.py`
- `csrc/deep_ep.cpp`
- `csrc/kernels/api.cuh`
- `csrc/kernels/internode_zcopy.cu`
- `csrc/kernels/ibgda_device.cuh`

The branch adds preallocated zero-copy buffers exposed to Python:

- `get_internode_dispatch_buffer`
- `get_internode_combine_buffer`
- `dispatch(..., zero_copy=True, zcopy_buffer_id=...)`
- `combine(..., zero_copy=True, zcopy_buffer_id=...)`

The important bottom-layer change is in the copied IBGDA helper:

- `ibgda_sge_t`
- `ibgda_write_rdma_write_wqe_warp_multi_sge`
- `nvshmemi_ibgda_put_nbi_warp_multi_sge_parallel`

For dispatch, `internode_zcopy.cu` builds a scatter-gather list pointing directly at the source tensors and metadata, then emits a single multi-SGE RDMA write WQE instead of first packing into a contiguous communication buffer. Completion still uses an IBGDA atomic/add flag.

For combine, the branch uses fused/preallocated buffers and TMA paths, then sends the combined payload with the usual contiguous IBGDA write helpers.

### Minimal bottom-layer interface set for IBGDA

The minimum required IBGDA/NVSHMEM set for all legacy branches is:

- Host/lifecycle:
  - `nvshmemx_get_uniqueid`
  - `nvshmemx_set_attr_uniqueid_args`
  - `nvshmemx_init_attr`
  - `nvshmem_team_split_strided`
  - `nvshmem_align`
  - `nvshmem_free`
  - `nvshmem_barrier_all` or `nvshmemx_barrier_all_on_stream`
  - `nvshmem_sync` or `nvshmem_sync_all`
  - `nvshmem_finalize`
- Required enablement/configuration:
  - `NVSHMEM_IB_ENABLE_IBGDA=1`
  - enough RC QPs via `NVSHMEM_IBGDA_NUM_RC_PER_PE`
  - adequate `NVSHMEM_QP_DEPTH`
  - correct relaxed-ordering setting for eager mode
- Device data movement:
  - `nvshmemi_ibgda_put_nbi_warp`
  - `nvshmemi_ibgda_rma_p`
- Device completion/signaling:
  - `nvshmemi_ibgda_amo_nonfetch_add`
  - `nvshmemi_ibgda_quiet` or QP quieting
- Device topology/local shortcuts:
  - `ibgda_get_state`
  - `ibgda_get_rc`
  - `nvshmemi_get_p2p_ptr`
- `trmt-zero-copy` extension:
  - `nvshmemi_ibgda_put_nbi_warp_multi_sge_parallel`

Below those helpers, the actual IBGDA bottom is:

1. select a QP from NVSHMEM IBGDA device state,
2. compute remote address and rkey,
3. reserve WQE slots,
4. write MLX5 RDMA write or atomic WQE segments,
5. mark WQEs ready,
6. update the doorbell record and ring the NIC doorbell from GPU,
7. poll CQ for quiet/completion.

That is the bottom visible in open source. The actual NIC/driver implementation below the WQE/doorbell/CQ interface remains opaque.

### IBGDA flow

```mermaid
flowchart TD
    mainLegacy["main legacy Buffer"] --> nvshmemInit["NVSHMEM unique ID, init, teams, symmetric heap"]
    hybridLegacy["hybrid-ep legacy Buffer"] --> nvshmemInit
    ant["antgroup-opt"] --> ibgdaHelpers["Copied NVSHMEM IBGDA helpers"]
    eager["eager-rdma"] --> ibgdaHelpers
    zcopy["trmt-zero-copy"] --> ibgdaHelpers

    nvshmemInit --> ibgdaHelpers
    ibgdaHelpers --> qps["IBGDA QP/CQ/lkey/rkey state"]
    qps --> wqe["MLX5 WQE construction"]
    wqe --> db["GPU doorbell submission"]
    db --> cq["CQ polling or quiet"]
    cq --> nic["Opaque NIC/driver execution"]
```

## Mooncake EP

### `../mooncake/mooncake-ep`: custom mlx5 GDA path

Mooncake EP is not a DeepEP branch, but it is a useful adjacent EP implementation. The extension is built from:

- `../mooncake/mooncake-ep/src/ep_py.cpp`
- `../mooncake/mooncake-ep/src/mooncake_ep_buffer.cpp`
- `../mooncake/mooncake-ep/src/mooncake_ep_kernel.cu`
- `../mooncake/mooncake-ep/src/mooncake_ibgda/mlx5gda.cpp`

`src/CMakeLists.txt` links `transfer_engine`, `ibverbs`, and `mlx5`, but I did not find any Mooncake Transfer Engine API calls in `mooncake-ep` itself. The active EP fast path is the local `mooncake_ibgda` code plus CUDA kernels.

The adjacent Python wrapper in `../mooncake/mooncake-wheel/mooncake/mooncake_ep_buffer.py` supplies the distributed control plane: it gathers MR addresses/rkeys, all-to-alls QPNs, gathers LIDs or GIDs, calls `sync_ib` or `sync_roce`, exchanges CUDA IPC handles, and uses `get_next_combine_buffer` as the producer-facing buffer for zero-copy combine.

The exposed Python/Torch API is `mooncake_ep.Buffer`. `ep_py.cpp` binds:

- setup and exchange helpers:
  - `get_mr_info`
  - `get_gid`
  - `get_local_qpns`
  - `get_local_lids`
  - `get_ipc_handle`
  - `sync_ib`
  - `sync_roce`
  - `sync_nvlink_ipc_handles`
  - `update_local_qpns`
- data path:
  - `dispatch`
  - `combine`
  - `get_next_combine_buffer`

The host buffer layer does four jobs.

First, it allocates the EP payload arena. `MooncakeEpBuffer` allocates `gdr_buffer` with CUDA VMM fabric memory when `supportFabricMem()` succeeds, using:

- `cuMemCreate` with `CU_MEM_HANDLE_TYPE_FABRIC`,
- `CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED`,
- `cuMemAddressReserve`,
- `cuMemMap`,
- `cuMemSetAccess`.

Otherwise it falls back to `cudaMalloc`. It also allocates GPU arrays for `raddrs`, `rkeys`, `qp_devctxs`, `nvlink_available`, `ipc_peer_ptrs`, and a workspace.

Second, it initializes the custom IBGDA/GDA state in `MooncakeEpBuffer::init_ibgda`:

- choose the requested NIC by `ibv_get_device_list` / `ibv_get_device_name`,
- open it with `ibv_open_device`,
- query port and GID information with `ibv_query_port`, `ibv_query_gid_ex`, and `ibv_query_gid`,
- allocate a protection domain with `ibv_alloc_pd`,
- derive the mlx5 direct-verbs PD with `mlx5dv_init_obj`,
- register `gdr_buffer` with `ibv_reg_mr` for local write, remote read, remote write, and remote atomic,
- allocate a 1 GiB CUDA `ctrl_buf`,
- register `ctrl_buf` as mlx5 DevX UMEM with `mlx5dv_devx_umem_reg`,
- create `USE_QP_COUNT` RC QPs with `mlx5gda_create_rc_qp`,
- move each QP through reset-to-init with `mlx5gda_modify_rc_qp_rst2init`,
- copy a compact `mlx5gda_qp_devctx` into GPU memory for kernels.

Third, `sync_ib` and `sync_roce` connect QPs after the external control plane exchanges MR addresses, rkeys, QPNs, LIDs, or GIDs. They call:

- `mlx5gda_modify_rc_qp_init2rtr`,
- `mlx5gda_modify_rc_qp_rtr2rts`,
- `cudaMemcpy` to publish per-rank `raddrs` and `rkeys` to GPU memory.

For RoCE, the code constructs a global `ibv_ah_attr`, creates an AH with `ibv_create_ah`, derives mlx5 AH fields with `mlx5dv_init_obj`, and writes the remote MAC/GID fields into the QP context.

Fourth, `sync_nvlink_ipc_handles` enables a local/NVLink fast path. With fabric memory it marks all active ranks as directly visible. Without fabric memory it uses:

- `cudaDeviceCanAccessPeer`,
- `cudaDeviceEnablePeerAccess`,
- `cudaIpcGetMemHandle`,
- `cudaIpcOpenMemHandle`.

If this fast path is available, the CUDA EP kernels copy directly to peer GPU memory and do not take the RDMA branch for that rank.

### Mooncake mlx5gda host layer

`../mooncake/mooncake-ep/src/mooncake_ibgda/mlx5gda.cpp` is the bottom host-visible RDMA setup layer.

`create_uar` allocates a BlueFlame UAR with `mlx5dv_devx_alloc_uar(..., MLX5DV_UAR_ALLOC_TYPE_BF)` and maps the MMIO page into CUDA with:

- `cudaHostRegister(..., cudaHostRegisterIoMemory | cudaHostRegisterMapped)`.

`mlx5gda_create_cq` creates a send CQ on GPU memory:

- allocates CQE and DBR offsets from `memheap`,
- initializes CQEs to `0xff`,
- queries an EQN with `mlx5dv_devx_query_eqn`,
- allocates a CQ UAR,
- issues `MLX5_CMD_OP_CREATE_CQ` through `mlx5dv_devx_obj_create`,
- points the CQ context at `ctrl_buf_umem` offsets for CQEs and DBR.

`mlx5gda_create_rc_qp` creates an RC send QP:

- queries HCA capability with `mlx5dv_devx_general_cmd` and requires `cqe_version == 1`,
- creates the send CQ above,
- allocates a BF UAR,
- allocates WQ and DBR offsets in the GPU UMEM-backed `ctrl_buf`,
- initializes DBR memory to zero,
- issues `MLX5_CMD_OP_CREATE_QP` through `mlx5dv_devx_obj_create`,
- configures an RC QP with no receive queue, a send CQ, BF UAR page, WQ UMEM, and DBR UMEM.

The QP transition helpers are also open source:

- `mlx5gda_modify_rc_qp_rst2init` enables remote write, remote read, and remote atomic (`rwe`, `rre`, `rae`) and sets `atomic_mode`.
- `mlx5gda_modify_rc_qp_init2rtr` writes MTU, remote QPN, RNR settings, and IB or RoCE address path.
- `mlx5gda_modify_rc_qp_rtr2rts` writes retry/ack parameters and moves the QP to RTS.

### Mooncake CUDA EP kernels

`../mooncake/mooncake-ep/src/mooncake_ep_kernel.cu` contains the GPU-issued data path.

For dispatch:

- each token/top-k destination is packed into `rdma_send_data_buffer`,
- local destinations use direct stores,
- NVLink/fabric destinations use `ipc_peer_ptrs[dst_rank]` plus the same arena offset,
- remote RDMA destinations select a per-rank QP device context from `qp_devctxs`,
- lane 0 locks `ctx->mutex`, writes an RDMA-write WQE, rings the doorbell, and unlocks,
- after payload writes, it sends the expert count by writing an atomic masked-fetch-add WQE to the remote signal slot,
- receivers poll `rdma_recv_signal_buffer` with acquire loads, then pack received tokens into the returned tensor layout.

For combine:

- each local expert sends reduced expert outputs back to the original rank,
- if `zero_copy` is false, the kernel copies into `rdma_send_data_buffer` before RDMA,
- if `zero_copy` is true, the RDMA source address is the caller-facing combine buffer returned by `get_next_combine_buffer`,
- the payload primitive is still an RDMA-write WQE,
- the completion primitive is still a remote atomic masked-fetch-add to the signal buffer,
- receivers wait for all signal slots, then reduce by `topk_weights` into `combined_x`.

The device-level mlx5 helpers are:

- `__mlx5gda_device_write_rdma_write_wqe`
  - writes MLX5 control, remote-address, and data segments,
  - uses `MLX5_OPCODE_RDMA_WRITE`,
  - supplies local `lkey`, remote `rkey`, local address, remote address, and byte count.
- `__mlx5gda_device_write_rdma_atomic_add_wqe`
  - writes control, remote-address, masked atomic, and data segments,
  - uses `MLX5_OPCODE_ATOMIC_MASKED_FA`,
  - adds a 32-bit value into the remote signal slot.
- `__mlx5gda_device_post_send_db`
  - updates the send DBR with a system-scope release store,
  - writes the first qword of the last WQE to the GPU-mapped BF doorbell page,
  - toggles the BF offset.
- `__mlx5gda_device_poll_cq`
  - reads CQE `wqe_counter` and requester error opcode from GPU-visible CQ memory.
  - I found it defined, but the inspected dispatch/combine paths use remote signal-buffer polling for protocol completion rather than calling this CQ poll helper on each send.

### Mooncake EP opaque boundary

The bottom visible in Mooncake EP source is:

1. host-side CUDA allocation and mapping of payload/control/doorbell memory,
2. host-side verbs and mlx5 DevX creation of MR, PD, UMEM, CQ, QP, UAR, and QP state transitions,
3. device-side construction of MLX5 RDMA-write and masked-fetch-add WQEs,
4. device-side DBR update and BF doorbell MMIO write,
5. device-side polling of remote signal buffers for EP protocol completion.

The opaque layer begins below:

- CUDA driver behavior for fabric memory, CUDA IPC, peer access, and mapped MMIO,
- `ibv_reg_mr` and mlx5 DevX object implementation,
- GPU Direct RDMA kernel support for GPU memory MRs and UMEM,
- mlx5 kernel driver and NIC firmware execution of WQEs and atomics,
- the network/NIC path that applies remote writes and remote atomics.

### Minimal functionality required by Mooncake EP

Mooncake EP needs these minimal pieces to function:

- Control-plane exchange:
  - local MR base address and rkey from `get_mr_info`,
  - local QPNs from `get_local_qpns`,
  - LIDs for IB or GIDs for RoCE,
  - optional CUDA IPC handles for intra-node peers,
  - active-rank masks.
- Payload and control memory:
  - a CUDA `gdr_buffer` large enough for double-buffered send/recv data and signal regions,
  - an RDMA MR for `gdr_buffer`,
  - a CUDA `ctrl_buf` registered as mlx5 DevX UMEM for WQ, CQ, and DBR memory,
  - GPU arrays for remote base addresses, rkeys, and QP device contexts.
- Host RDMA setup:
  - `ibv_open_device`, `ibv_query_port`, `ibv_query_gid`, `ibv_alloc_pd`, `mlx5dv_init_obj`,
  - `ibv_reg_mr` with remote write/read/atomic permissions,
  - `mlx5dv_devx_umem_reg` for GPU control memory,
  - `mlx5dv_devx_alloc_uar` plus CUDA mapping of BF UAR memory,
  - `mlx5dv_devx_obj_create` for CQs and RC QPs,
  - `mlx5dv_devx_obj_modify` for RST->INIT->RTR->RTS transitions.
- Device RDMA bottom:
  - byte swapping for MLX5 big-endian fields,
  - system-scope lock and release stores around shared QP state,
  - RDMA-write WQE construction,
  - masked-fetch-add atomic WQE construction for remote signals,
  - DBR update and BF doorbell write,
  - signal-buffer acquire polling on the receiver.
- Local/NVLink bypass:
  - CUDA peer access or CUDA IPC/fabric memory mapping,
  - `nvlink_available` and `ipc_peer_ptrs` device arrays,
  - direct copy path that bypasses RDMA for same-rank or peer-visible destinations.

The minimal data/completion model is therefore:

```text
payload:    MLX5 RDMA_WRITE WQE from GPU
completion: MLX5 masked fetch-add atomic WQE to remote signal slot
submit:     GPU release-store DBR update + BF doorbell MMIO write
receive:    GPU acquire-load polling of signal buffers
fallback:   CUDA direct copy for local/NVLink/fabric-visible peers
```

### Mooncake EP flow

```mermaid
flowchart TD
    py["mooncake_ep.Buffer Python API"] --> buffer["MooncakeEpBuffer"]
    buffer --> arena["gdr_buffer: cudaMalloc or CUDA fabric memory"]
    buffer --> ibsetup["init_ibgda: ibv device, PD, MR, ctrl_buf UMEM"]
    ibsetup --> mlx5host["mlx5gda host: DevX CQ/QP/UAR and QP transitions"]
    mlx5host --> devctx["GPU qp_devctxs: qpn, WQ, CQ, DBR, BF doorbell"]
    buffer --> sync["sync_ib/sync_roce: remote addr, rkey, qpn, LID/GID"]
    sync --> devarrays["GPU raddrs/rkeys"]
    buffer --> ipc["sync_nvlink_ipc_handles"]
    ipc --> direct["local/NVLink/fabric direct copy path"]
    devctx --> kernels["dispatch/combine CUDA kernels"]
    devarrays --> kernels
    kernels --> direct
    kernels --> wqe["GPU builds RDMA_WRITE or ATOMIC_MASKED_FA WQE"]
    wqe --> db["GPU updates DBR and rings BF doorbell"]
    db --> opaque["Opaque CUDA/verbs/DevX/mlx5 driver/NIC execution"]
    opaque --> remote["remote payload buffer or signal slot"]
    remote --> recv["receiver polls signal buffer and packs/reduces"]
```

## Cross-branch bottom interface comparison

| Branch/path | Payload primitive | Completion primitive | Branch-specific addition |
| --- | --- | --- | --- |
| `main` EPv2 | `ncclGin::put` or LSA pointer store/TMA | `ncclGin::signal`, `putValue`, `wait`, `flushAsync` | NCCL owns GDAKI/DOCA. DeepEP sees NCCL Gin. |
| `hybrid-ep` DOCA | `doca_gpu_dev_verbs_wqe_prepare_write` | `doca_gpu_dev_verbs_wqe_prepare_atomic`, CQ poll | DeepEP writes DOCA WQEs directly. |
| `hybrid-ep` NIXL | `nixlPut` -> `ucp_device_put` -> `uct_rc_mlx5_gda_ep_put` if UCX selects RC GDA | `nixlAtomicAdd` -> `ucp_device_counter_inc` -> `uct_rc_mlx5_gda_ep_atomic_add` if UCX selects RC GDA | Uses UCX backend. This is not NIXL's GPUNETIO plugin; UCX's RC GDA transport owns the GDA/GPUNETIO/MLX5 bottom when selected. |
| `../nixl/examples/device/ep` | `nixlPut` -> `ucp_device_put` -> `uct_rc_mlx5_gda_ep_put` if UCX selects RC GDA; `nixlGetPtr` for mapped CUDA IPC/NVLink shortcuts | `nixlAtomicAdd` -> `ucp_device_counter_inc` -> `uct_rc_mlx5_gda_ep_atomic_add` if UCX selects RC GDA | NIXL's own EP implementation. Low-latency mode supports dynamic connect/disconnect through masks and memory-view rebuilds; HT mode is more static. |
| `main` legacy | `nvshmemi_ibgda_put_nbi_warp`, `nvshmemi_ibgda_rma_p` | `nvshmemi_ibgda_amo_nonfetch_add`, quiet | Baseline NVSHMEM/IBGDA V1 path. |
| `hybrid-ep` legacy | same as main legacy | same as main legacy | Coexists with HybridEPBuffer. |
| `antgroup-opt` | same IBGDA writes | same IBGDA atomics/signals | SM-free normal, LL-SBO, LL-layered scheduling. |
| `eager-rdma` | IBGDA writes with eager tagged layout | tag polling; eager count via `nvshmemi_ibgda_rma_p` | Reduces separate atomic ACK on critical path. |
| `trmt-zero-copy` | `nvshmemi_ibgda_put_nbi_warp_multi_sge_parallel` for dispatch | IBGDA atomic/add flags | Multi-SGE RDMA write points directly at source tensors. |
| Mooncake EP | `__mlx5gda_device_write_rdma_write_wqe` -> BF doorbell | `__mlx5gda_device_write_rdma_atomic_add_wqe` to remote signal slots; receiver polls signal buffers | Custom mlx5 DevX/GDA path. It does not use NVSHMEM, NIXL, UCX, or DOCA GPUNetIO in the inspected EP fast path. |

## Source map

### DeepEP `main`

- `README.md`
- `docs/legacy.md`
- `docs/nvshmem.md`
- `deep_ep/buffers/elastic.py`
- `deep_ep/buffers/legacy.py`
- `csrc/kernels/backend/nccl.cu`
- `csrc/kernels/backend/nvshmem.cu`
- `csrc/legacy/buffer.hpp`
- `deep_ep/include/deep_ep/common/handle.cuh`
- `deep_ep/include/deep_ep/impls/dispatch.cuh`
- `deep_ep/include/deep_ep/impls/combine.cuh`
- `deep_ep/include/deep_ep/impls/engram_fetch.cuh`
- `csrc/kernels/legacy/ibgda_device.cuh`
- `csrc/kernels/legacy/internode.cu`
- `csrc/kernels/legacy/internode_ll.cu`

### DeepEP `hybrid-ep`

- `README.md`
- `docs/README_Hybrid-EP.md`
- `docs/Hybrid-EP_Implementation.md`
- `deep_ep/hybrid_ep_buffer.py`
- `deep_ep/buffer.py`
- `csrc/hybrid_ep/buffer/internode_doca.cuh`
- `csrc/hybrid_ep/buffer/internode_doca.cu`
- `csrc/hybrid_ep/buffer/internode_nixl.cuh`
- `csrc/hybrid_ep/buffer/internode_nixl.cu`
- `csrc/hybrid_ep/buffer/nixl_connector.h`
- `csrc/hybrid_ep/buffer/nixl_connector.cu`
- `csrc/hybrid_ep/backend/hybrid_ep_backend.cuh`
- `csrc/kernels/ibgda_device.cuh`
- `csrc/kernels/internode.cu`
- `csrc/kernels/internode_ll.cu`

### DeepEP `antgroup-opt`

- `README.md`
- `deep_ep/buffer.py`
- `csrc/kernels/internode.cu`
- `csrc/kernels/internode_ll.cu`
- `csrc/kernels/ibgda_device.cuh`

### DeepEP `eager-rdma`

- `README.md`
- `deep_ep/buffer.py`
- `csrc/kernels/eager.h`
- `csrc/kernels/eager.cuh`
- `csrc/kernels/internode_ll.cu`
- `csrc/kernels/ibgda_device.cuh`

### DeepEP `trmt-zero-copy`

- `deep_ep/buffer.py`
- `csrc/deep_ep.cpp`
- `csrc/kernels/api.cuh`
- `csrc/kernels/internode_zcopy.cu`
- `csrc/kernels/ibgda_device.cuh`

### Sibling repos

- `../nccl/src/transport/net_ib/gin.cc`
- `../nccl/src/include/nccl_device/gin/gdaki/gin_gdaki.h`
- `../nvshmem/src/include/non_abi/device/pt-to-pt/ibgda_device.cuh`
- `../nvshmem/src/include/device_host_transport/nvshmem_common_ibgda.h`
- `../nixl/src/api/gpu/ucx/nixl_device.cuh`
- `../nixl/src/plugins/ucx/ucx_utils.cpp`
- `../nixl/src/plugins/ucx/ucx_backend.cpp`
- `../nixl/examples/device/ep/README.md`
- `../nixl/examples/device/ep/nixl_ep/buffer.py`
- `../nixl/examples/device/ep/csrc/nixl_ep.hpp`
- `../nixl/examples/device/ep/csrc/nixl_ep.cpp`
- `../nixl/examples/device/ep/csrc/kernels/api.cuh`
- `../nixl/examples/device/ep/csrc/kernels/nixl_ep_ll.cu`
- `../nixl/examples/device/ep/csrc/kernels/nixl_ep_ht.cu`
- `../nixl/src/plugins/gpunetio/README.md`
- `../nixl/src/plugins/gpunetio/gpunetio_backend.cpp`
- `../nixl/src/plugins/gpunetio/gpunetio_kernels.cu`
- `../ucx/src/ucp/api/ucp.h`
- `../ucx/src/ucp/api/device/ucp_host.h`
- `../ucx/src/ucp/api/device/ucp_device_impl.h`
- `../ucx/src/ucp/core/ucp_device.c`
- `../ucx/src/ucp/wireup/select.c`
- `../ucx/src/uct/api/device/uct_device_types.h`
- `../ucx/src/uct/api/device/uct_device_impl.h`
- `../ucx/src/uct/ib/base/ib_md.c`
- `../ucx/src/uct/ib/mlx5/gdaki/gdaki.c`
- `../ucx/src/uct/ib/mlx5/gdaki/gdaki.cuh`
- `../gpunetio/README.md`
- `../gpunetio/include/doca_gpunetio_device.h`
- `../gpunetio/include/device/doca_gpunetio_dev_verbs_qp.cuh`

### Mooncake EP

- `../mooncake/mooncake-ep/CMakeLists.txt`
- `../mooncake/mooncake-ep/src/CMakeLists.txt`
- `../mooncake/mooncake-ep/src/ep_py.cpp`
- `../mooncake/mooncake-ep/include/mooncake_ep_buffer.h`
- `../mooncake/mooncake-ep/src/mooncake_ep_buffer.cpp`
- `../mooncake/mooncake-ep/include/mooncake_ep_api.cuh`
- `../mooncake/mooncake-ep/src/mooncake_ep_kernel.cu`
- `../mooncake/mooncake-ep/include/mooncake_ep_utils.cuh`
- `../mooncake/mooncake-ep/include/mooncake_ibgda/mlx5gda.h`
- `../mooncake/mooncake-ep/src/mooncake_ibgda/mlx5gda.cpp`
- `../mooncake/mooncake-ep/include/mooncake_ibgda/memheap.h`
- `../mooncake/mooncake-wheel/mooncake/mooncake_ep_buffer.py`

## Verification limits

This is a source-level and documentation/PR-level report. I did not run a build or a multinode runtime test. The report therefore treats the source call graph and branch documentation as evidence for intended behavior, and it calls out the NIXL/UCX-vs-GPUNETIO distinction where the checked-out code differs from the initial high-level assumption. The NIXL EP section is based on local source inspection of `../nixl/examples/device/ep`; I did not validate it with its elastic test suite. The Mooncake EP section is based on local source inspection of `../mooncake/mooncake-ep`; I did not validate it on an RDMA/NVLink cluster.
