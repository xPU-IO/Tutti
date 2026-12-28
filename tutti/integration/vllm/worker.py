"""worker 侧逐层编排：把 vLLM 的层回调翻译为引擎执行态调用。

读取按层流水（等待第 L 层时预取第 L+1 层）；写入逐层发起并以在途
句柄上限背压；staging 环窗显存在此分配并注入引擎。
"""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import timedelta

import torch
from tutti_kv_transfer import (
    batched_layer_transfer,
    EngineKVFormat,
    discover_engine_format,
    single_layer_transfer,
)

from tutti.engine.staging import RingWindow
from tutti.engine.core import LoadGateError
from tutti.common.nvtx import range as nvtx_range
from tutti.integration.vllm.worker_meta import TuttiWorkerMetadata

#: 单步内块表缓存上限（超出即整体重建，防无界增长）。
_SLOT_CACHE_LIMIT = 1024

#: 层名序号提取（vLLM 层名约定 model.layers.{i}....）。
_LAYER_NAME_RE = re.compile(r"layers\.(\d+)")

#: worker 侧在途写入预留的步龄上限。写入在同一请求步内受理、并由该步的
#: wait_for_save 结算，2 步已足够宽裕（1 步留给"结算回调缺失"的检测）。
_WORKER_PENDING_MAX_AGE_STEPS = 2


def _interleaved_kv_channels(reference: torch.Tensor) -> int | None:
    """逐层切片若为 K/V 交织布局，返回单份（K 或 V）的通道数，否则 None。

    存在两种都合法的交织形态，必须都支持：

    1. ``[nb, bs, 2, C]`` —— K/V 作为独立的维 2，每份 C 通道。
    2. ``[nb, bs, H, 2*D]`` —— vLLM 的 NHD 跨层池形态：维 2 是该 rank 的 KV
       head 数，K 与 V **打包在最后一维**（``2*head_size``）。权威定义见
       ``vllm/v1/attention/backends/flash_attn.py::get_kv_cache_shape``
       （"K and V are packed into the content dim"）与
       ``get_kv_cache_stride_order(include_num_layers_dimension=True)``，后者
       给出 ``(num_blocks, num_layers, block_size, num_kv_heads, 2*head_size)``。

    历史缺陷：原判据 ``dim() == 4 and shape[2] == 2`` 只认形态 1，且把形态 2 的
    ``shape[2]``（KV head 数）误当作"K/V 两份"。TP4 下
    ``num_key_value_heads/TP = 8/4 = 2`` 恰好等于 2 而侥幸通过；TP8 下变为 1，
    同一张量遂被判为非交织，落入 ``discover_engine_format`` 并触发
    "unsupported paged KV tensor rank 4 (shape=(19925, 64, 1, 256))"。

    该缺陷此前不可见：vLLM 早期把原始 5-D 池交给连接器，直到它实现
    ``prefer_cross_layer_blocks`` 的跨层单池分配（逐层切片因此降为 4-D）才暴露。
    """
    if reference.dim() != 4:
        return None
    if int(reference.shape[2]) == 2:
        # 形态 1：K/V 独立成维。
        return int(reference.shape[3])
    packed = int(reference.shape[3])
    if packed % 2 == 0:
        # 形态 2：K/V 打包在最后一维。
        return packed // 2
    return None


def _is_interleaved_kv(reference: torch.Tensor) -> bool:
    """逐层切片是否为 K/V 交织布局（两种形态之一）。"""
    return _interleaved_kv_channels(reference) is not None


@dataclass(frozen=True)
class _LogicalFailure:
    request_ordinal: int
    first_chunk_ordinal: int
    affected_chunk_count: int


@dataclass(frozen=True)
class _LoadRequestSpan:
    request_ordinal: int
    req_id: str
    first_chunk_ordinal: int
    flat_chunk_start: int
    chunk_count: int


@dataclass(frozen=True)
class _AsyncLoad:
    """一个请求的异步加载：已 pin 的 chunk key 与目标块表。"""
    req_id: str
    keys: tuple[bytes, ...]
    block_tables: tuple[tuple[int, ...], ...]
    enqueued_ns: int = 0


@dataclass
class _AsyncBatch:
    """在途的异步读计划（每 rank 同时至多一个，见 _kick_async_loads）。"""
    loads: list[_AsyncLoad]
    plan: object
    chunks: int
    queued_ns: int


#: 等待取样的步计时上限（只保留最近的，GPU 落后时旧的直接丢弃）。
_STEP_TIMING_PENDING_LIMIT = 16
#: 单步交给调度侧的样本上限（防止长时间无汇报时样本无界堆积）。
_SAMPLE_LIMIT = 64


@dataclass(frozen=True)
class _FailureConsensus:
    failed: bool
    generation: int
    generation_consistent: bool
    logical_failures: tuple[_LogicalFailure, ...]
    latency_ms: float


class _TpLoadFailureCoordinator:
    """Fixed-size numeric collectives on vLLM's existing TP process group."""

    def __init__(self, timeout_s: float = 30.0):
        if not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise ValueError("failure collective timeout must be positive")
        self._timeout_s = float(timeout_s)

    def coordinate(self, generation: int, request_count: int,
                   local_failures) -> _FailureConsensus:
        from vllm.distributed.parallel_state import get_tp_group

        group = get_tp_group()
        failures = {
            int(item.request_ordinal): item for item in local_failures
        }
        if group.world_size <= 1:
            return _FailureConsensus(
                bool(failures), generation, True,
                tuple(failures[key] for key in sorted(failures)), 0.0
            )
        values = [generation]
        for ordinal in range(request_count):
            failure = failures.get(ordinal)
            values.extend((
                ordinal if failure is not None else -1,
                failure.first_chunk_ordinal if failure is not None else -1,
                failure.affected_chunk_count if failure is not None else 0,
            ))
        local = torch.tensor(values, dtype=torch.int64)
        gathered = torch.empty(
            group.world_size * local.numel(), dtype=torch.int64
        )
        started = time.monotonic_ns()
        import torch.distributed as dist

        work = dist.all_gather_into_tensor(
            gathered, local, group=group.cpu_group, async_op=True
        )
        completed = work.wait(timeout=timedelta(seconds=self._timeout_s))
        if completed is False:
            raise TimeoutError(
                f"TP load failure collective timed out after {self._timeout_s}s"
            )
        latency_ms = (time.monotonic_ns() - started) / 1_000_000
        rows = gathered.reshape(group.world_size, local.numel()).tolist()
        return self.merge_rows(
            generation, request_count, rows, latency_ms
        )

    @staticmethod
    def merge_rows(generation: int, request_count: int, rows,
                   latency_ms: float = 0.0):
        """Merge fixed tensor rows; separate for deterministic contracts."""
        generations = {int(row[0]) for row in rows}
        generation_consistent = generations == {generation}
        merged = {}
        for row in rows:
            for slot in range(request_count):
                base = 1 + slot * 3
                ordinal = int(row[base])
                first = int(row[base + 1])
                count = int(row[base + 2])
                if ordinal < 0 or count <= 0:
                    continue
                if ordinal >= request_count or ordinal != slot:
                    generation_consistent = False
                    continue
                end = first + count
                previous = merged.get(ordinal)
                merged[ordinal] = (
                    (first, end) if previous is None
                    else (min(previous[0], first), max(previous[1], end))
                )
        logical = tuple(
            _LogicalFailure(ordinal, first, end - first)
            for ordinal, (first, end) in sorted(merged.items())
        )
        failed = bool(logical) or not generation_consistent
        return _FailureConsensus(
            failed, generation, generation_consistent, logical, latency_ms
        )

    def drain_barrier(self, generation: int, local_ok: bool) -> bool:
        """A second fixed collective is entered only after global failure."""
        from vllm.distributed.parallel_state import get_tp_group

        group = get_tp_group()
        if group.world_size <= 1:
            return bool(local_ok)
        local = torch.tensor([generation, int(bool(local_ok))], dtype=torch.int64)
        gathered = torch.empty(
            group.world_size * local.numel(), dtype=torch.int64
        )
        import torch.distributed as dist

        work = dist.all_gather_into_tensor(
            gathered, local, group=group.cpu_group, async_op=True
        )
        completed = work.wait(timeout=timedelta(seconds=self._timeout_s))
        if completed is False:
            raise TimeoutError(
                f"TP post-drain barrier timed out after {self._timeout_s}s"
            )
        rows = gathered.reshape(group.world_size, local.numel()).tolist()
        return all(
            int(row[0]) == generation and int(row[1]) == 1 for row in rows
        )

#: 运行日志（准入失败等容量配置问题的非静默说明）。
_LOG = logging.getLogger(__name__)


def _load_chunk_span(start_token: int, token_count: int,
                     chunk_tokens: int) -> tuple[int, int]:
    """加载区间 [start, start+count) 覆盖的完整 chunk 区间。

    返回 (首个 chunk 序号, chunk 数)：起点向上取整到 chunk 边界
    （首个不完整 chunk 让渡给重算），终点向下取整。区间非法或
    无完整 chunk → (0, 0)。
    """
    if start_token < 0 or token_count <= 0:
        return 0, 0
    first = (start_token + chunk_tokens - 1) // chunk_tokens
    last = (start_token + token_count) // chunk_tokens
    return first, max(0, last - first)


class PagedTransferHooks:
    """staged 路径的两端搬运：paged 池 ↔ staging 槽。

    支持两类池布局：
    - 逐层 5-D/3-D 池（[2, nb, bs, nh, hs] 等常见形态）：经布局发现
      例程定格式，走搬运函数（single_layer_transfer）。
    - 跨层交织池 [nb, nl, bs, 2, kv]（CROSS_LAYER 模式，K/V 在 token
      行内交织）：逐层切片 [nb, bs, 2, kv] 与槽段 [tokens, 2, kv]
      字节同构，按块表索引直接拷贝（搬运函数的格式分支尚未覆盖
      该布局，见 results/ 的 cpp-gap 记录）。

    契约：
    - 构造注入：layer_view 为层序号 → 该层 paged 张量的访问器；staging
      为一维 uint8 字节张量（槽数 × 段长，加速侧或页锁定主存均可）；
      segment_bytes / chunk_tokens / block_size 为几何；fmt 为池布局
      格式整数（交织布局下忽略，可传 None）。chunk_tokens 须为
      block_size 的正整数倍，否则 ValueError。
    - 钩子签名对齐引擎侧调用约定 (keys, layer_idx, block_tables, slots)：
      block_tables 为逐 chunk 的块号列表（每 chunk 恰 chunk_tokens //
      block_size 个，块号可任意分布）；slots 为 staging 槽号列表。
      gather 在写入批发起前执行（源侧 → 槽）；scatter 在完成句柄
      wait 后执行（槽 → 目的侧）。
    - 层段按 token 主序打包（[tokens, 2, H]；单张量几何为 [tokens, H]）。
    - gather 返回前同步全部设备（staging 落 0 号加速器，池可能异卡，
      提交批次读槽前须确保跨卡拷贝全部落地）。
    """

    _INTERLEAVED = "interleaved"
    _KERNEL = "kernel"

    def __init__(self, layer_view, staging, segment_bytes: int,
                 chunk_tokens: int, block_size: int, fmt):
        self._layer_view = layer_view
        self._staging = staging
        self._segment_bytes = segment_bytes
        self._chunk_tokens = chunk_tokens
        self._block_size = block_size
        self._fmt = fmt
        if chunk_tokens % block_size != 0:
            raise ValueError(
                f"chunk_tokens({chunk_tokens}) 须为 block_size({block_size}) "
                "的正整数倍"
            )
        reference = layer_view(0)
        self._dtype = reference.dtype
        self._device = reference.device
        kv_channels = _interleaved_kv_channels(reference)
        if kv_channels is not None:
            # 跨层交织池的逐层切片：[nb, bs, 2, C] 或 [nb, bs, H, 2*D]
            self._mode = self._INTERLEAVED
            self._kv_channels = kv_channels
            # staging 必须与 ``paged[block_ids, offsets]`` 的结果同形：该索引产出
            # [tokens, *reference.shape[2:]]，而 _transfer_interleaved 走的是直接
            # copy_/index_put_，不做 reshape。照搬尾部维度即可同时适配两种交织
            # 形态，无需知道 K/V 是独立成维还是打包在末维。
            self._staging_shape = (chunk_tokens, *tuple(
                int(dim) for dim in reference.shape[2:]
            ))
            if reference.shape[1] != block_size:
                raise ValueError(
                    f"交织池块维 {reference.shape[1]} 与 block_size"
                    f"({block_size}) 不符"
                )
        else:
            self._mode = self._KERNEL
            if (
                reference.device.type == "cuda"
                and staging.device.type == "cuda"
                and reference.device != staging.device
            ):
                raise ValueError(
                    "搬运函数路径要求 staging 与池同卡（跨卡池当前仅"
                    "支持交织布局的索引拷贝路径；主存 staging 不受限）"
                )
            row_bytes = segment_bytes // chunk_tokens
            element = reference.element_size()
            if segment_bytes % chunk_tokens or row_bytes % element:
                raise ValueError("层段字节数不能按 token 行整分")
            if fmt == EngineKVFormat.MLA:
                self._staging_shape = (chunk_tokens, row_bytes // element)
            else:
                if row_bytes % (2 * element):
                    raise ValueError("token 行字节不能按 K/V 两份整分")
                self._staging_shape = (chunk_tokens, 2, row_bytes // (2 * element))
        self._slot_cache: dict[tuple[int, ...], torch.Tensor] = {}
        # 可复用的 pinned 暂存（槽号索引向量的 H2D 源）。每次
        # torch.tensor(..., pin_memory=True) 都会走一次 cudaHostAlloc
        # （pin/unpin 页表），实测每 chunk 约 0.5ms——39 chunk 的首个
        # 写入波次因此有约 20ms 的 pthread_create/join 抖动，正好压在
        # 层 0→1 的计算下发路径上。H2D 是异步的，复用前必须确认上一次
        # 拷贝已读完 host 缓冲，因此每个缓冲配一个完成事件，未完成时
        # 另分配一个，避免覆盖仍在 DMA 中的数据。
        self._slot_hosts: list[torch.Tensor] = []
        self._slot_host_events: list[torch.cuda.Event | None] = []

    def gather(self, keys, layer_idx: int, block_tables, slots):
        """源侧搬运：paged 池一层段 → staging 槽（写入批发起前调用）。"""
        self._transfer(block_tables, slots, layer_idx, "to_staging")
        if self._device.type != "cuda":
            return None
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(device=self._device))
        return event

    def scatter(self, keys, layer_idx: int, block_tables, slots):
        """目的侧搬运并返回消费完成事件（无需事件时返回 None）。"""
        self._transfer(block_tables, slots, layer_idx, "to_paged")
        if self._device.type != "cuda":
            return None
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(device=self._device))
        return event

    # ---- 内部 ----

    def _transfer(self, block_tables, slots, layer_idx: int,
                  direction: str) -> None:
        """搬运一层；连续槽位的多个 chunk 合并为一次 kernel。"""
        paged = self._layer_view(layer_idx)
        if (len(block_tables) == len(slots)
                and self._can_batch_slots(slots)):
            mappings = [self._slot_mapping(blocks) for blocks in block_tables]
            if mappings:
                slot_mapping = torch.cat(mappings, dim=0)
                first = slots[0]
                staging_view = (
                    self._staging.narrow(
                        0, first * self._segment_bytes,
                        len(slots) * self._segment_bytes,
                    )
                    .view(self._dtype)
                    .view(len(slots) * self._chunk_tokens, *self._staging_shape[1:])
                )
                if self._mode == self._INTERLEAVED:
                    self._transfer_interleaved(
                        staging_view, paged, slot_mapping, direction
                    )
                else:
                    batched_layer_transfer(
                        staging_view, paged, slot_mapping, self._fmt, direction
                    )
                return
        for blocks, slot in zip(block_tables, slots):
            staging_view = (
                self._staging
                .narrow(0, slot * self._segment_bytes, self._segment_bytes)
                .view(self._dtype)
                .view(*self._staging_shape)
            )
            slot_mapping = self._slot_mapping(blocks)
            if self._mode == self._INTERLEAVED:
                self._transfer_interleaved(staging_view, paged, slot_mapping,
                                           direction)
            else:
                single_layer_transfer(staging_view, paged, slot_mapping,
                                      self._fmt, direction)

    def _can_batch_slots(self, slots) -> bool:
        """Return true when slot segments form one contiguous staging view."""
        if not slots:
            return False
        return all(next_slot == slot + 1
                   for slot, next_slot in zip(slots, slots[1:]))
    def _transfer_interleaved(self, staging_view, paged, slot_mapping,
                              direction: str) -> None:
        """交织池搬运：块表索引直达（池段与槽段字节同构）。"""
        block_ids = torch.div(slot_mapping, self._block_size, rounding_mode="floor")
        offsets = slot_mapping % self._block_size
        if direction == "to_staging":
            staging_view.copy_(paged[block_ids, offsets])
        else:
            paged.index_put_(
                (block_ids, offsets), staging_view.to(paged.device)
            )

    def _acquire_slot_host(self, length: int) -> int:
        """取一个可安全覆写的 pinned 暂存下标（其 H2D 拷贝已完成）。"""
        for idx, host in enumerate(self._slot_hosts):
            event = self._slot_host_events[idx]
            if host.numel() >= length and (event is None or event.query()):
                return idx
        self._slot_hosts.append(
            torch.empty(max(length, 1), dtype=torch.int64, pin_memory=True)
        )
        self._slot_host_events.append(None)
        return len(self._slot_hosts) - 1

    def _slot_mapping(self, blocks) -> torch.Tensor:
        """块表 → 逐 token 平铺槽号（块号 × 块大小 + 块内偏移）。"""
        key = tuple(blocks)
        cached = self._slot_cache.get(key)
        if cached is None:
            # Direct CPU-list -> CUDA tensor construction performs a blocking
            # upload and appears as cudaStreamSynchronize in the layer-0
            # scatter path. Stage the tiny index vector in pinned host memory
            # and enqueue its copy on the active read-copy stream instead.
            host_idx = self._acquire_slot_host(len(key))
            host_ids = self._slot_hosts[host_idx][:len(key)]
            host_ids.copy_(torch.tensor(key, dtype=torch.int64))
            ids = torch.empty_like(host_ids, device=self._device)
            ids.copy_(host_ids, non_blocking=True)
            if self._device.type == "cuda":
                event = self._slot_host_events[host_idx]
                if event is None:
                    event = torch.cuda.Event()
                    self._slot_host_events[host_idx] = event
                event.record(torch.cuda.current_stream(device=self._device))
            offsets = torch.arange(
                self._block_size, dtype=torch.int64, device=self._device
            )
            cached = (ids[:, None] * self._block_size
                      + offsets[None, :]).reshape(-1)
            if len(self._slot_cache) >= _SLOT_CACHE_LIMIT:
                self._slot_cache.clear()
            self._slot_cache[key] = cached
        return cached


class WorkerImpl:
    """worker 角色的执行编排器。

    契约：
    - 构造注入引擎；在途上限由引擎（store 的 max_in_flight_operations）决定。
    - 显存对象经两个登记回调进入（单块跨层池或逐层映射，二选一）；
      首个执行回调触发惰性绑定（分配 staging 环窗显存并接入引擎）。
    - 读取流程：start_load_kv 构建并提交完整层计划；
      wait_for_layer_load 只在 compute stream 排入对应 scatter fence。
      旧的 lookahead helper 仅供兼容测试显式调用。
    - 写入流程：save_kv_layer 逐层发起一批；wait_for_save 等待全部
      完成并结算写入（在途句柄超限时先行等待最旧一批）。
    - 近似视图未遂（读取保护失败）的块经 get_block_ids_with_load_errors
      上报，由上层重算兜底。
    """

    def __init__(self, engine,
                 lookahead_k: int | None = None,
                 failure_coordinator=None,
                 failure_collective_timeout_s: float = 30.0):
        """构造 worker；lookahead_k 仅保留为兼容配置别名。"""
        self._engine = engine
        if lookahead_k is None:
            engine_config = getattr(engine, "_config", {})
            lookahead_k = engine_config.get("lookahead_k", 2)
        if not isinstance(lookahead_k, int) or isinstance(lookahead_k, bool) \
                or lookahead_k <= 0:
            raise ValueError(
                f"lookahead_k 须为正整数，got {lookahead_k!r}"
            )
        self._lookahead_k = lookahead_k
        self._failure_coordinator = (
            failure_coordinator
            if failure_coordinator is not None
            else _TpLoadFailureCoordinator(failure_collective_timeout_s)
        )
        self._failure_collective_timeout_s = float(
            failure_collective_timeout_s
        )
        # configure 注入
        self._chunk_tokens = 0
        self._physical_chunk_tokens = 0
        self._blocks_per_chunk = 0
        self._chunk_kv_bytes = 0
        self._max_chunks_per_wave = 0
        self._block_size = 16
        # 显存对象登记
        self._kv_caches: dict | None = None
        self._cross_pool = None
        self._cross_attn_backend = None
        self._layer_names: list[str] = []
        # 绑定态
        self._num_layers = 0
        self._bound = False
        self._window: RingWindow | None = None  # read-window compatibility alias
        self._read_window: RingWindow | None = None
        self._write_window: RingWindow | None = None
        # 本步计划与编排状态
        self._metadata = None
        self._load_keys: list[bytes] = []
        self._load_block_tables: list[list[int]] = []
        self._load_handles: dict[int, object] = {}
        self._read_plan = None
        self._load_fences: dict[int, object] = {}
        self._load_waited_callbacks: set[int] = set()
        self._compat_prefetch_active = False
        self._legacy_eager_active = False
        self._direct_start_load_started_ns = None
        self._direct_first_callback_logged = False
        self._pinned = False
        self._load_failed = False
        self._load_error_blocks: set[int] = set()
        self._load_logical_failures: dict[int, _LogicalFailure] = {}
        self._load_request_spans: list[_LoadRequestSpan] = []
        self._load_error_request_ids: set[str] = set()
        # 无序号层名的学习映射（层名 → 层号，首次出现序；同一步内
        # wait/save 两次调用凭此解析一致）
        self._name_to_idx: dict[str, int] = {}
        self._save_keys: list[bytes] | None = None
        self._save_generations: list[str] = []
        self._save_block_tables: list[list[int]] = []
        # 内存权威索引的增量发布缓冲（build_connector_worker_meta 取走）
        self._store_committed: dict[bytes, int] = {}
        self._store_failed: set[bytes] = set()
        self._committed_this_step: set[bytes] = set()
        # 本进程索引判定"不驻留"的 key（pin 未遂）：回传调度侧对齐视图，
        # 自愈两套独立 LRU 驱逐集合不同造成的幽灵命中。
        self._index_forgotten: set[bytes] = set()
        # 本进程为腾容量驱逐的 key（漂移观测，仅上报比对，不改变决策）
        self._index_evicted: set[bytes] = set()
        # 本步写入批是否已准备（每步在 start_load_kv 复位）
        self._write_batch_prepared = False
        self._save_inflight: list = []
        # 已用于排序写流的读层 fence 事件（TUTTI_DEFER_WRITES_AFTER_READS）。
        self._defer_write_event = None
        self._save_seen_callbacks: set[int] = set()
        self._save_error = None
        self._kv_group_layer_names: tuple[str, ...] = ()
        self._callback_to_physical: tuple[int, ...] = ()
        self._callback_by_name: dict[str, int] = {}
        self._physical_by_name: dict[str, int] = {}
        self._diag_enabled = os.environ.get("TUTTI_FEEDER_DIAGNOSTICS") == "1"
        self._profile_enabled = os.environ.get("TUTTI_PROFILE", "0").lower() in {
            "1", "true", "yes", "on"
        }
        self._diag_wait_sequence: list[str] = []
        self._diag_save_sequence: list[str] = []
        self._external_load_step = False
        self._load_generation = 0
        self._failure_collective_done = False
        self._failure_consensus = None
        self._failure_collective_poisoned = False
        # 异步加载（scheduler 判定 load_async 的请求）：
        #   _async_queue    已 pin、尚未准备目标计划的等待请求
        #   _async_active   FIFO 队首；常驻服务只允许该请求推进后台 IO
        #   _async_pending  已准备、等待后台推进权的计划
        #   _async_finished 已结束、待 get_finished 回报的请求
        #   _async_error_blocks 失败请求的块，与同步读的错误块分开存放——
        #                   同步路径会整体重建 _load_error_blocks
        self._async_queue: list[_AsyncLoad] = []
        self._async_active: _AsyncBatch | None = None
        self._async_pending: list[_AsyncBatch] = []
        self._async_finished: set[str] = set()
        self._async_error_blocks: set[int] = set()
        # 调度侧代价模型的样本（load_policy），随 worker meta 回传。
        self._read_samples: list[tuple[int, float]] = []
        # 已结算、等末层 fence 完成后再取读耗时的同步读计划 (chunks, plan)
        self._read_timing: list[tuple[int, object]] = []
        self._open_io_reported = 0
        self._step_samples: list[tuple[int, float]] = []
        self._step_timing: list | None = None
        self._step_timing_pending: list[list] = []
        self._profile_samples: list[tuple] = []
        self._prefetch_stats = [0, 0, 0, 0]
        self._prefetch_wait_ms: list[float] = []

    def _meta_keys(self, meta) -> list[bytes]:
        keys = list(getattr(meta, "chunk_keys", ()) or ())
        if getattr(meta, "canonical_keys", False):
            if not keys:
                raise RuntimeError("scheduler omitted canonical Tutti chunk keys")
            return keys
        # Compatibility with metadata produced by older scheduler workers and
        # focused unit tests. Production metadata carries vLLM block hashes.
        return self._engine.hash_keys(meta.token_ids)[0]

    # ---- 配置与登记 ----

    def configure(
        self,
        chunk_tokens: int,
        chunk_kv_bytes: int,
        max_chunks_per_wave: int,
        block_size: int,
        physical_chunk_tokens: int | None = None,
        blocks_per_chunk: int | None = None,
        lookahead_k: int | None = None,
        kv_group_layer_names=None,
    ) -> None:
        """注入编排所需的几何参数（由挂载点从配置读出）。

        ``lookahead_k`` 可在配置阶段覆盖构造默认值，便于 connector
        统一透传策略参数；缺省保持构造时的值。
        """
        self._chunk_tokens = chunk_tokens
        self._physical_chunk_tokens = physical_chunk_tokens or chunk_tokens
        self._chunk_kv_bytes = chunk_kv_bytes
        self._max_chunks_per_wave = max_chunks_per_wave
        if lookahead_k is not None:
            if (not isinstance(lookahead_k, int)
                    or isinstance(lookahead_k, bool) or lookahead_k <= 0):
                raise ValueError(
                    f"lookahead_k 须为正整数，got {lookahead_k!r}"
                )
            self._lookahead_k = lookahead_k
        self._block_size = block_size
        self._blocks_per_chunk = blocks_per_chunk or (
            -(-self._physical_chunk_tokens // self._block_size)
        )
        if kv_group_layer_names is not None:
            self._kv_group_layer_names = tuple(kv_group_layer_names)
        if self._diag_enabled:
            _LOG.warning(
                "FEEDER_DIAG config t_ns=%d kv_group_layer_names=%r",
                time.monotonic_ns(), self._kv_group_layer_names,
            )
        # 已有登记且尚未绑定 → 立即补绑（见 register_kv_caches 的时序说明）
        if (self._kv_caches or self._cross_pool is not None) and not self._bound:
            self._ensure_bound()

    def register_kv_caches(self, kv_caches: dict) -> None:
        """登记逐层显存对象映射（层名顺序即层序）。

        登记即绑定（幂等）：冷启动恢复（scan → restore）须在首个
        请求调度查询之前完成——惰性绑定会把恢复推迟到首请求执行期，
        调度器的命中查询先于执行，重启后的首请求会错过恢复窗口。
        """
        if self._kv_group_layer_names:
            if set(kv_caches) != set(self._kv_group_layer_names):
                raise ValueError("registered caches differ from the authoritative KV group")
            kv_caches = {name: kv_caches[name] for name in self._kv_group_layer_names}
        self._kv_caches = dict(kv_caches)
        self._layer_names = list(kv_caches.keys())
        self._reserve_io_sms(next(iter(kv_caches.values()), None))
        if self._config_ready():
            self._ensure_bound()

    @staticmethod
    def _reserve_io_sms(tensor) -> None:
        """Opt-in green-context SM split (TUTTI_GREEN_CTX_IO_SMS); see
        green_context.py. Runs on the forward thread before the first model
        kernel so vLLM's current stream becomes the confined one."""
        from tutti.integration.vllm.green_context import enabled, reserve_io_sms

        if not enabled() or tensor is None or not getattr(tensor, "is_cuda", False):
            return
        reserve_io_sms(tensor.device.index)

    def register_cross_layers_kv_cache(self, kv_cache, attn_backend) -> None:
        """登记 uniform cross-layer KV pool 及其 attention backend。"""
        self._cross_pool = kv_cache
        self._cross_attn_backend = attn_backend
        self._reserve_io_sms(kv_cache)
        if self._config_ready():
            self._ensure_bound()

    def _config_ready(self) -> bool:
        """编排几何是否已注入（未注入时保持惰性，configure 后补绑）。"""
        return (
            self._chunk_tokens is not None
            and self._chunk_kv_bytes is not None
            and self._max_chunks_per_wave is not None
            and self._block_size is not None
        )

    def set_metadata(self, metadata) -> None:
        """接收本步传输计划。"""
        self._metadata = metadata

    # ---- 读取编排 ----

    def _async_prefetch_inflight(self) -> bool:
        """Whether a detached request still owns the private feeder epoch."""
        return bool(
            self._async_queue
            or self._async_active is not None
            or self._async_pending
        )

    def start_load_kv(self, forward_context=None, **kwargs) -> None:
        """组读取批并在 direct 模式连续预提交全部物理层。

        加载区间 = [load_start_token, load_start_token + load_tokens)：
        vLLM 本地前缀命中的 token 已计入请求 computed，connector 只
        补其后区间——起点非 chunk 边界时首个不完整 chunk 让渡
        （重算兜底），key 与块表按同一 chunk 区间切片。
        """
        end_feeder = getattr(self._engine, "end_prefill_feeder", None)
        # Detached request prefetch crosses scheduler steps.  Closing the
        # shared feeder here would stop its read-service job before the next
        # step can observe completion.
        if callable(end_feeder) and not self._async_prefetch_inflight():
            end_feeder()
        started_ns = time.perf_counter_ns()
        self._direct_start_load_started_ns = started_ns
        self._direct_first_callback_logged = False
        self._ensure_bound()
        self._finalize_load_state()
        self._load_failed = False
        self._load_keys = []
        self._load_block_tables = []
        self._load_logical_failures = {}
        self._load_request_spans = []
        self._load_error_request_ids = set()
        self._load_handles = {}
        self._save_seen_callbacks = set()
        # 写入批的"本步已准备"标记必须每步复位：无写入工作的步（decode）
        # 会把 _save_keys 留成空列表，而 vLLM 不会为这些步调用
        # wait_for_save，一旦用它当守卫，后续步的写入批就再也准备不出来。
        self._write_batch_prepared = False
        self._save_error = None
        self._load_fences = {}
        self._load_waited_callbacks = set()
        self._compat_prefetch_active = False
        self._legacy_eager_active = False
        self._read_plan = None
        self._load_generation += 1
        self._harvest_step_timing()
        self._poll_async_loads()
        # 只有同步加载参与本步的 TP 失败共识：异步加载的请求本步不计算，
        # 失败经 invalid block 在它被回报完成的那一步交给 vLLM 处理。
        self._external_load_step = any(
            getattr(meta, "load_tokens", 0) > 0
            and not getattr(meta, "load_async", False)
            for meta in getattr(self._metadata, "requests", []) or []
        )
        self._failure_collective_done = False
        self._failure_consensus = None
        self._failure_collective_poisoned = False
        self._diag_wait_sequence = []
        self._diag_save_sequence = []
        self._pinned = False
        # 步进边界：回收"上一步计划、却始终没等到 wait_for_save 结算"的
        # 在途写入预留（save 抛错后上层跳过结算、请求被抢占等）。
        begin_step = getattr(self._engine, "begin_step", None)
        if callable(begin_step):
            begin_step(_WORKER_PENDING_MAX_AGE_STEPS)
        keys: list[bytes] = []
        block_tables: list[list[int]] = []
        for request_ordinal, meta in enumerate(
                getattr(self._metadata, "requests", []) or []):
            if meta.load_tokens <= 0:
                continue
            if getattr(meta, "load_async", False):
                self._enqueue_async_load(meta)
                continue
            first_chunk, n_chunks = _load_chunk_span(
                meta.load_start_token, meta.load_tokens, self._chunk_tokens
            )
            if n_chunks <= 0:
                continue
            req_keys = self._meta_keys(meta)
            req_keys = req_keys[first_chunk : first_chunk + n_chunks]
            flat_chunk_start = len(keys)
            try:
                self._engine.pin(req_keys)
            except KeyError as exc:
                # 近似视图未遂：该区间块上报重算
                self._report_load_errors(
                    request_ordinal, meta, first_chunk, n_chunks
                )
                # 本进程索引判定缺失的 key 回传调度侧：两侧是独立 LRU，
                # 驱逐集合可能不同（worker 已删数据、调度侧仍报驻留），
                # 不报告就会永久重复"假命中→重算"。
                missing = exc.args[0] if exc.args else ()
                if isinstance(missing, (list, tuple, set, frozenset)):
                    self._index_forgotten.update(
                        bytes(key) for key in missing
                    )
                continue
            keys.extend(req_keys)
            block_tables.extend(
                self._chunk_block_tables(meta, first_chunk + n_chunks)[first_chunk:]
            )
            self._load_request_spans.append(_LoadRequestSpan(
                request_ordinal=request_ordinal,
                req_id=str(getattr(meta, "req_id", request_ordinal)),
                first_chunk_ordinal=first_chunk,
                flat_chunk_start=flat_chunk_start,
                chunk_count=n_chunks,
            ))
        if keys:
            self._validate_direct_or_fail(block_tables)
            self._load_keys = keys
            self._load_block_tables = block_tables
            self._pinned = True
            with nvtx_range(
                f"tutti.request.load|requests="
                f"{len(getattr(self._metadata, 'requests', []) or [])}"
                f"|chunks={len(keys)}|layers={len(self._callback_to_physical)}"
            ):
                try:
                    if (getattr(self._engine, "read_plan_supported", False)
                            and callable(getattr(
                                self._engine, "start_read_plan", None))):
                        direct = bool(getattr(self._engine, "direct", False))
                        depth = 1 if direct else max(
                            1,
                            self._read_window.num_slots
                            // max(1, self._max_chunks_per_wave),
                        )
                        self._read_plan = self._engine.start_read_plan(
                            self._load_keys, self._load_block_tables,
                            self._callback_to_physical, depth,
                            on_failure=self._on_async_read_failure,
                        )
                    else:
                        # Compatibility engines without the event-plan API
                        # still receive the complete layer plan in this host
                        # enqueue stage.  They must expose a recorded fence on
                        # each returned handle; no callback submission exists.
                        for callback, physical in enumerate(
                                self._callback_to_physical):
                            try:
                                handle = self._engine.load_layer(
                                    self._load_keys, physical,
                                    self._load_block_tables,
                                    async_reuse=False,
                                    bridge_compute=False,
                                )
                            except TypeError:
                                handle = self._engine.load_layer(
                                    self._load_keys, physical,
                                    self._load_block_tables,
                                )
                            self._load_handles[callback] = handle
                            fence = getattr(handle, "fence_event", None)
                            if fence is not None:
                                self._load_fences[callback] = fence
                        self._legacy_eager_active = True
                except Exception:
                    self._mark_load_failure()
                    self._abort_step()
                    raise
        begin_feeder = getattr(self._engine, "begin_prefill_feeder", None)
        if callable(begin_feeder):
            begin_feeder(bool(getattr(self._metadata, "prefill_work", False)))
            self._kick_async_loads()
        self._start_step_timing(had_sync_read=bool(self._load_keys))
        # 写批准备（哈希/准入/对象池分配）在读计划预提交之后立即完成：
        # 此时读已在飞、计算未开始，这些 host 开销不与层 0→1 的计算
        # 下发争用前向线程。save_kv_layer 的首层路径保留幂等兜底。
        if not self._load_failed:
            self._prepare_write_batch()
        if bool(getattr(self._engine, "direct", False)):
            # 正常路径的耗时诊断：debug（原先 warning，每步都刷）。
            _LOG.debug(
                "DIRECT_START_LOAD_RETURN total_ms=%.3f",
                (time.perf_counter_ns() - started_ns) / 1_000_000,
            )

    def wait_for_layer_load(self, layer_name: str) -> None:
        """在 compute stream 等待本层 direct-read 或 staged-scatter fence。"""
        callback, idx = self._resolve_callback(layer_name)
        advance = getattr(self._engine, "advance_prefill_feeder", None)
        if callable(advance):
            advance(callback)
            self._kick_async_loads()
        self._diag_callback("wait", layer_name, callback, idx)
        direct = bool(getattr(self._engine, "direct", False))
        if direct and callback == 0 and not self._direct_first_callback_logged:
            self._direct_first_callback_logged = True
            started_ns = self._direct_start_load_started_ns
            callback_ns = time.perf_counter_ns()
            elapsed_ms = (
                (callback_ns - started_ns) / 1_000_000
                if started_ns is not None else None
            )
            # 正常路径的时间线诊断：debug（每请求一条，原先 warning）。
            _LOG.debug(
                "DIRECT_FIRST_COMPUTE_CALLBACK callback=0 physical=%d "
                "t_ns=%d since_start_ms=%s",
                idx, callback_ns,
                f"{elapsed_ms:.3f}" if elapsed_ms is not None else "unknown",
            )
        if callback in self._load_waited_callbacks:
            return
        if self._load_failed and not direct:
            return
        if not self._load_keys:
            return
        if not direct:
            self._load_waited_callbacks.add(callback)
        if self._compat_prefetch_active:
            self._load_waited_callbacks.add(callback)
            handle = self._load_handles.pop(idx, None)
            if handle is not None:
                try:
                    handle.wait()
                except LoadGateError as exc:
                    self._mark_load_failure(exc)
                    return
                except Exception:
                    self._abort_step()
                    raise
            if self._load_failed:
                return
            nxt = idx + self._lookahead_k
            if (nxt < self._num_layers and self._load_keys
                    and nxt not in self._load_handles):
                self._start_load_layer(nxt)
            return
        if self._read_plan is not None:
            try:
                if self._read_plan.failed is not None and not direct:
                    raise self._read_plan.failed
                pending_before_wait = False
                if direct:
                    ready_before_wait = getattr(
                        self._read_plan, "fence_event", lambda _cb: None
                    )(callback)
                    pending_before_wait = ready_before_wait is None
                    if ready_before_wait is not None:
                        try:
                            pending_before_wait = not bool(ready_before_wait.query())
                        except Exception:
                            pending_before_wait = True
                fence_event = (
                    self._read_plan.wait_layer(callback, idx)
                    if direct else self._read_plan.wait_layer(callback)
                )
                if fence_event is None:
                    raise RuntimeError(
                        "read plan did not provide a CUDA fence event"
                    )
                if direct:
                    observe = getattr(self._read_plan, "observe_compute_callback", None)
                    if callable(observe):
                        observe(callback, pending_before_wait)
                wait_start = wait_end = None
                if direct and self._profile_enabled:
                    try:
                        wait_start = torch.cuda.Event(enable_timing=True)
                        wait_end = torch.cuda.Event(enable_timing=True)
                        wait_start.record()
                    except Exception:
                        wait_start = wait_end = None
                store = getattr(self._engine, "_store", None)
                wait_compute = getattr(store, "wait_compute_event", None)
                if not callable(wait_compute):
                    raise RuntimeError(
                        "read plan compute event bridge is unavailable"
                    )
                # 异步完成模式：fence 只表示"已发出"，计算流改等本层 IO 完成。
                enqueue_wait = getattr(store, "enqueue_compute_wait", None)
                layer_completion = (
                    getattr(self._read_plan, "handles", {}).get(callback)
                    if direct else None
                )
                if not (callable(enqueue_wait) and layer_completion is not None
                        and enqueue_wait([layer_completion])):
                    wait_compute(fence_event)
                if wait_start is not None:
                    try:
                        wait_end.record()
                        record_wait = getattr(self._read_plan, "record_compute_wait", None)
                        if callable(record_wait):
                            record_wait(callback, wait_start, wait_end)
                    except Exception:
                        pass
                self._load_waited_callbacks.add(callback)
            except LoadGateError as exc:
                self._mark_load_failure(exc)
                return
            except Exception as exc:
                self._mark_load_failure(exc)
                _LOG.error(
                    "read plan failed closed generation=%d callback=%d: %s",
                    self._load_generation, callback, exc,
                )
                return
            return

        fence_event = self._load_fences.get(callback)
        if fence_event is None:
            if self._legacy_eager_active:
                handle = self._load_handles.get(callback)
                if handle is not None:
                    try:
                        handle.wait()
                    except Exception as exc:
                        self._mark_load_failure(exc)
                return
            self._mark_load_failure(
                RuntimeError("layer load did not provide a recorded fence event")
            )
            return
        wait_compute = getattr(self._engine._store, "wait_compute_event", None)
        if not callable(wait_compute):
            self._mark_load_failure(
                RuntimeError("compute event bridge is unavailable")
            )
            return
        wait_compute(fence_event)
        self._load_waited_callbacks.add(callback)

    # ---- 写入编排 ----

    def _prepare_write_batch(self) -> None:
        """组写入批并完成准入与目标预置（每步一次，幂等）。

        由 start_load_kv 在读计划预提交后立即调用；save_kv_layer 的
        首层路径兜底调用（未走 start_load_kv 的引擎实现）。

        提前的理由：本方法内的哈希、容量准入（plan_store 可能触发驱逐
        与对象池回收）与对象池分配（prepare_write_targets 含 manifest
        落盘）都是 host 侧同步工作。留在首个写入层执行时，它们与层
        0→1 的计算下发同拍争用前向线程，实测形成约 19ms 的 GPU 空转。

        准入未被受理（容量不足且无可驱逐）时记录运行日志并留空批——
        该路径正常部署不可达，出现即容量配置问题。
        """
        if self._write_batch_prepared:
            return
        self._write_batch_prepared = True
        self._apply_scheduler_evictions()
        keys: list[bytes] = []
        generations: list[str] = []
        block_tables: list[list[int]] = []
        for meta in getattr(self._metadata, "requests", []) or []:
            if meta.save_chunk_count <= 0:
                continue
            req_keys = self._meta_keys(meta)
            start = meta.save_chunk_start
            end = start + meta.save_chunk_count
            keys.extend(req_keys[start:end])
            meta_generations = list(
                getattr(meta, "save_generations", None) or []
            )
            if meta_generations and len(meta_generations) != end - start:
                raise RuntimeError(
                    "scheduler save generation count does not match chunks"
                )
            generations.extend(meta_generations or [""] * (end - start))
            block_tables.extend(self._chunk_block_tables(meta, end)[start:end])
        if keys:
            self._validate_direct_or_fail(block_tables)
            plan = self._engine.plan_store(keys)
            if plan is not None and plan.evicted_keys:
                # 漂移观测：本进程为腾容量驱逐的 chunk 上报调度侧比对。
                # 两侧是独立 LRU（各自按自身迭代序选牺牲者），序不同则
                # 驱逐集合不同——"worker 已删、调度侧仍报驻留"会让调度
                # 侧永久重复假命中。这里只观测，不改变任何决策。
                self._index_evicted.update(plan.evicted_keys)
                # 驱逐此前完全静默（评审 L4）：记一行便于对齐容量行为。
                _LOG.info(
                    "EVICTION_WORKER count=%d capacity=%d source=plan_store",
                    len(plan.evicted_keys), self._engine.capacity_chunks,
                )
            if plan is None:
                pending = getattr(self._engine, "store_plan_pending", None)
                if not callable(pending) or not pending(keys):
                    _LOG.warning(
                        "写入计划未被受理（容量 %d 不足以容纳本批 %d "
                        "chunk 且无可驱逐驻留）——容量配置问题，跳过"
                        "本批数据面写入",
                        self._engine.capacity_chunks, len(keys),
                    )
                    keys = []
                    generations = []
                    block_tables = []
            else:
                # 只写本次真正受理的 chunk：跳过已驻留（外部命中的 chunk
                # 仍在 save span 内）与批内重复，消除冗余写。
                keys, generations, block_tables = self._select_new_chunks(
                    keys, generations, block_tables, plan.new_keys
                )
        if keys:
            # 对象池分配 + 目标票据就绪；与 store_layer 内的首层惰性
            # 调用等价（幂等），提前到这里以避开计算下发关键路径。
            admitted = self._engine.prepare_write_targets(keys)
            if admitted is not None:
                # 池容量受理可能少于本批：驱逐压力下"调度侧索引容量"与
                # "对象池槽位"两层受理状态会短暂不一致。未受理的 chunk
                # 不进写计划、本步不写（对象层契约），必须在此裁剪——
                # 否则后续 _submit 以 "plan lacks chunk" fail-closed，
                # 打死 worker 连带整个 server（2026-09-20 在线驱逐压测）。
                before = len(keys)
                planned_keys = list(keys)
                keys, generations, block_tables = self._select_new_chunks(
                    keys, generations, block_tables, admitted
                )
                if len(keys) != before:
                    # ``plan_store`` reserved every key before the physical
                    # object pool applied its own capacity gate.  Dropped
                    # keys must be settled immediately; otherwise they stay
                    # pending until the age based reclaim path, steadily
                    # leaking capacity and turning normal pressure into a
                    # permanent DIRECT_WRITE_CAPACITY_TRIM loop.
                    kept = set(keys)
                    dropped = [key for key in planned_keys if key not in kept]
                    if dropped:
                        self._engine.confirm_store(dropped, ok=False)
                        self._record_store_outcome(dropped, ok=False)
                    _LOG.warning(
                        "DIRECT_WRITE_CAPACITY_TRIM 池容量受理 %d/%d chunk"
                        "（未受理的本步不写；容量耗尽在驱逐压力下是稳态）",
                        len(keys), before,
                    )
        self._save_keys = keys
        self._save_generations = generations
        self._save_block_tables = block_tables

    def _apply_scheduler_evictions(self) -> int:
        """执行调度侧本步下发的驱逐决策（数据面删除 + 本 rank 索引对齐）。

        调度侧是唯一知道全局访问序的一方（命中刷新只发生在它那边），
        由它选定牺牲者、worker 执行，两侧索引便按构造收敛，不必等到
        "假命中→pin 失败"才靠 forgotten 通道自愈。

        worker 自身的 plan_store 驱逐仍保留为兜底：若本 rank 索引里
        并没有调度侧选中的 key（已漂移），这里是空操作，随后 worker
        仍会自行腾容量——不会因"容量不足"让写入被拒。
        """
        keys = list(getattr(self._metadata, "evicted_keys", None) or ())
        if not keys:
            return 0
        apply_evictions = getattr(self._engine, "apply_evictions", None)
        if not callable(apply_evictions):
            return 0
        try:
            applied = int(apply_evictions(keys))
            if applied:
                _LOG.info(
                    "EVICTION_WORKER count=%d requested=%d "
                    "source=scheduler_decision",
                    applied, len(keys),
                )
            return applied
        except Exception as exc:
            # 驱逐是优化而非正确性前提：失败降级为 worker 自行驱逐。
            _LOG.warning("EVICTION_APPLY_FAILED err=%r", exc)
            return 0

    @staticmethod
    def _select_new_chunks(keys, generations, block_tables, new_keys):
        """把写入批裁剪为本次真正受理的 chunk（去重 + 排除已驻留）。

        两条冗余来源：
        1. **已驻留**——外部命中的 chunk 仍在本次 save span 内（调度侧的
           span 是按"未保存 token 边界"切的，不含逐 chunk 驻留判断）。
           实测 B 请求（80% 复用）save span 39 个 chunk，其中 30 个已在
           盘上，写它们等于 77% 的写入量纯属重复。
        2. **批内重复**——多个请求共享前缀时同一 chunk key 出现多次。

        裁剪安全性：chunk key 由 token 前缀派生，key 相同 ⟹ 前缀相同
        ⟹ 因果注意力下的 KV 内容与绝对位置都相同，写一份即可。三个
        并行数组按同一索引集切片，保持 store_layer/confirm_store 的
        对齐契约。
        """
        if len(new_keys) == len(keys):
            return keys, generations, block_tables   # 无冗余，原样返回
        first_seen: dict[bytes, int] = {}
        for position, key in enumerate(keys):
            first_seen.setdefault(key, position)
        keep = [first_seen[key] for key in new_keys if key in first_seen]
        return (
            [keys[i] for i in keep],
            [generations[i] for i in keep],
            [block_tables[i] for i in keep],
        )

    def save_kv_layer(self, layer_name: str, kv_layer=None, attn_metadata=None, **kwargs) -> None:
        """发起指定层的写入批（组批由 _prepare_write_batch 完成）。

        组批时执行写入准入（plan_store）：为腾容量驱逐的 chunk 由
        engine 展开全层 io_key 实际删除（盘与权威索引）。数据面只写
        **本次受理的子集**（已驻留/批内重复已裁剪，见
        _select_new_chunks）；resident 只在所有层 save completion
        成功后发布，失败则回收 pending 预留。
        """
        direct = bool(getattr(self._engine, "direct", False))
        if self._load_failed and not direct:
            return
        self._ensure_bound()
        callback, idx = self._resolve_callback(layer_name)
        self._diag_callback("save", layer_name, callback, idx)
        if self._load_failed:
            return
        if callback in self._save_seen_callbacks:
            return
        self._save_seen_callbacks.add(callback)
        if self._save_keys is None:
            self._prepare_write_batch()
            if not self._save_keys:
                return
        if not self._save_keys:
            return
        self._defer_write_stream_behind_reads()
        try:
            with nvtx_range(
                f"tutti.request.save|layer={idx}|chunks={len(self._save_keys)}"
            ):
                handle = self._engine.store_layer(
                    self._save_keys, idx, self._save_block_tables
                )
        except Exception as exc:
            # Admission/CQ failures are finalized by wait_for_save; never
            # block this vLLM callback on an abort drain.
            self._save_error = exc
            self._load_failed = True
            raise
        self._save_inflight.append(handle)

    def _defer_write_stream_behind_reads(self) -> None:
        """同步兼容后端等待已知读fence；队列写由完整前台读gate放行。"""
        backend = getattr(getattr(self._engine, "_transfer", None), "_backend", None)
        if callable(getattr(backend, "try_put_paged_batch", None)):
            return
        store = getattr(self._engine, "_store", None)
        if store is None or not getattr(
                store, "defer_writes_after_reads", False):
            return
        getter = getattr(self._read_plan, "latest_read_event", None)
        if not callable(getter):
            return
        event = getter()
        if event is None or event is self._defer_write_event:
            return
        hook = getattr(store, "wait_write_stream_event", None)
        if not callable(hook):
            return
        hook(event)
        self._defer_write_event = event

    def wait_for_save(self) -> None:
        """等待全部写入完成并结算。"""
        finish_feeder = getattr(self._engine, "finish_prefill_feeder", None)
        if callable(finish_feeder) and not self._async_prefetch_inflight():
            finish_feeder()
        self._end_step_timing()
        first_error = self._save_error
        if self._save_keys and getattr(self._engine, "_config", {}).get("kv_layer_page_bytes"):
            expected = set(range(len(self._callback_to_physical)))
            missing = expected.difference(self._save_seen_callbacks)
            if missing and first_error is None:
                first_error = RuntimeError(f"layerwise KV save omitted callbacks {sorted(missing)}")
        drained = False
        # Settle foreground reads before TP failure consensus, but leave queued
        # writes for the success drain or the failure abort that follows it.
        if self._load_keys:
            require_complete = getattr(
                self._read_plan, "require_complete", None
            )
            direct = bool(getattr(self._engine, "direct", False))
            if direct and callable(
                    require_complete):
                try:
                    require_complete()
                except Exception as exc:
                    self._mark_load_failure(exc)
                # 主机侧此刻 GPU 往往还在读，末层 fence 未完成、_read_tail_ms
                # 还是 None（完成回调稍后才填）；留住计划，到 fence 完成时再取。
                if not self._load_failed:
                    self._read_timing.append((len(self._load_keys), self._read_plan))
                    del self._read_timing[:-_SAMPLE_LIMIT]
            try:
                wait_reads_idle = getattr(self._engine, "wait_reads_idle", None)
                if direct and callable(wait_reads_idle):
                    wait_reads_idle()
                else:
                    self._engine.wait_idle()
                    drained = True
            except Exception as exc:
                first_error = exc
                self._mark_load_failure(exc)
            if direct and self._read_plan is not None:
                started_ns = self._direct_start_load_started_ns
                if started_ns is not None:
                    self._read_plan._profile_wall_ms = max(
                        0.0, (time.perf_counter_ns() - started_ns) / 1e6
                    )
                capture = getattr(self._read_plan, "_capture_read_tail", None)
                if callable(capture):
                    capture()
                tail_ms = getattr(self._read_plan, "_read_tail_ms", None)
                profile = getattr(self._read_plan, "compute_wait_profile", lambda: None)()
                if (tail_ms and profile is not None and
                        not getattr(self._read_plan, "_profile_recorded", False)):
                    layers = int(getattr(self._read_plan, "layer_count", self._num_layers))
                    overlap_ratio, exposed_wait_ms = profile
                    self._record_profile(
                        mode=0, chunks=len(self._load_keys), layers=layers,
                        io_ms=float(tail_ms),
                        wall_ms=float(getattr(self._read_plan, "_profile_wall_ms", tail_ms)),
                        queue_ms=0.0, overlap_ratio=float(overlap_ratio),
                        exposed_wait_ms=float(exposed_wait_ms),
                    )
                    self._read_plan._profile_recorded = True
        consensus = self._synchronize_load_failure()
        if consensus.failed:
            self._load_failed = True
            logical = consensus.logical_failures
            if not consensus.generation_consistent or not logical:
                logical = self._all_loaded_request_failures()
            self._install_logical_failures(logical)
            _LOG.error(
                "TP_LOAD_FAILURE_BARRIER generation=%d failed=true "
                "generation_consistent=%s logical_failures=%s "
                "local_blocks=%s collective_ms=%.3f",
                consensus.generation, consensus.generation_consistent,
                logical, sorted(self._load_error_blocks), consensus.latency_ms,
            )
            if self._failure_collective_poisoned:
                self._abort_step(timeout=self._failure_collective_timeout_s)
                raise RuntimeError(
                    "TP load failure collective poisoned the process group; "
                    "worker/process-group restart is required"
                )
            drain_error = self._abort_step(
                timeout=self._failure_collective_timeout_s
            )
            try:
                all_drained = self._failure_coordinator.drain_barrier(
                    self._load_generation, drain_error is None
                )
            except Exception as exc:
                raise RuntimeError(
                    "TP load failure post-drain barrier failed closed"
                ) from exc
            if not all_drained:
                raise RuntimeError(
                    "TP load failure drain failed on at least one rank"
                ) from drain_error
            _LOG.error(
                "TP_LOAD_FAILURE_DRAINED generation=%d all_ranks=true",
                self._load_generation,
            )
            return
        if not drained:
            try:
                self._engine.wait_idle()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        for handle in self._save_inflight:
            try:
                handle.wait()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        try:
            self._finalize_load_state()
        except Exception as exc:
            if first_error is None:
                first_error = exc
        if self._save_keys:
            self._engine.confirm_store(self._save_keys, ok=first_error is None)
            # 内存权威索引：本 rank 的持久化结局在此发布给调度侧
            # （build_connector_worker_meta 取走）。盘上标记只留作
            # 冷启动恢复，查询热路径不再扫盘。
            self._record_store_outcome(
                self._save_keys, ok=first_error is None
            )
            # 周期落盘提交索引（节流在 store 侧，默认 60s）：崩溃/强杀时最坏
            # 只丢一个间隔的复用收益，而不是整份索引（见 store.checkpoint_if_due）。
            checkpoint = getattr(self._engine, "checkpoint_if_due", None)
            if callable(checkpoint):
                checkpoint()
        self._check_open_ios()
        self._save_inflight = []
        self._defer_write_event = None
        self._save_seen_callbacks = set()
        self._save_error = None
        self._save_keys = None
        self._save_generations = []
        self._save_block_tables = []
        if first_error is not None:
            raise first_error

    def _synchronize_load_failure(self) -> _FailureConsensus:
        if not self._external_load_step:
            return _FailureConsensus(
                bool(self._load_failed and self._load_keys),
                self._load_generation, True,
                self._all_loaded_request_failures()
                if self._load_failed and self._load_keys else (),
                0.0,
            )
        if self._failure_collective_done:
            assert self._failure_consensus is not None
            return self._failure_consensus
        self._failure_collective_done = True
        try:
            consensus = self._failure_coordinator.coordinate(
                self._load_generation,
                len(getattr(self._metadata, "requests", ()) or ()),
                self._load_logical_failures.values(),
            )
        except Exception as exc:
            # Preserve a deterministic invalid range even if the process-group
            # operation itself times out or errors.
            self._install_logical_failures(self._all_loaded_request_failures())
            self._failure_collective_poisoned = True
            consensus = _FailureConsensus(
                True, self._load_generation, False,
                self._all_loaded_request_failures(),
                self._failure_collective_timeout_s * 1000,
            )
            _LOG.exception(
                "TP_LOAD_FAILURE_COLLECTIVE generation=%d failed closed: %s",
                self._load_generation, exc,
            )
        self._failure_consensus = consensus
        if consensus.failed:
            self._install_logical_failures(consensus.logical_failures)
        log = _LOG.warning if consensus.failed else _LOG.debug
        log(
            "TP_LOAD_FAILURE_COLLECTIVE generation=%d local_failed=%s "
            "global_failed=%s generation_consistent=%s logical_failures=%s "
            "local_blocks=%s latency_ms=%.3f",
            self._load_generation, self._load_failed, consensus.failed,
            consensus.generation_consistent,
            consensus.logical_failures, sorted(self._load_error_blocks),
            consensus.latency_ms,
        )
        return consensus

    # ---- 状态与收尾 ----

    @property
    def window(self) -> RingWindow | None:
        """兼容属性：返回 read bank（其 buffer 仍是完整共享 staging）。"""
        return self._window

    @property
    def read_window(self) -> RingWindow | None:
        return self._read_window

    @property
    def write_window(self) -> RingWindow | None:
        return self._write_window

    def get_finished(self, finished_req_ids) -> tuple[set[str], set[str]]:
        """回报读完的异步加载（finished_recving）；写入在步内结算，无 sending。

        vLLM 要求失败的块不晚于请求被回报完成的那一步出现在
        get_block_ids_with_load_errors 里——它紧随本调用，两者同步交出。
        已终止的请求若还在排队，直接不读了：vLLM 只等它的完成回报来释放块。
        """
        finish_feeder = getattr(self._engine, "finish_prefill_feeder", None)
        if callable(finish_feeder) and not self._async_prefetch_inflight():
            finish_feeder()
        finished = set(finished_req_ids or ())
        for batch in ([self._async_active] if self._async_active is not None else []) + self._async_pending:
            if batch.loads and all(load.req_id in finished for load in batch.loads):
                cancel = getattr(batch.plan, "cancel", None)
                if callable(cancel):
                    cancel()
        if finished and self._async_queue:
            keep = []
            for load in self._async_queue:
                if load.req_id in finished:
                    self._release_async_load(load)
                    self._async_finished.add(load.req_id)
                    self._prefetch_stats[3] += 1
                else:
                    keep.append(load)
            self._async_queue = keep
        self._poll_async_loads()
        done = self._async_finished
        self._async_finished = set()
        return set(), done

    def get_block_ids_with_load_errors(self) -> set[int]:
        """上报读取未遂的块集合（读取后清空）。"""
        errors = self._load_error_blocks | self._async_error_blocks
        self._load_error_blocks = set()
        self._async_error_blocks = set()
        if errors:
            _LOG.error(
                "REAL_LOAD_INVALID_BLOCKS count=%d block_ids=%s "
                "cleared_after_report=true",
                len(errors), sorted(errors),
            )
        return errors

    def get_request_ids_with_load_errors(self) -> set[str]:
        """Return failed request identities for worker-side sample rollback."""
        errors = self._load_error_request_ids
        self._load_error_request_ids = set()
        return errors

    def shutdown(self) -> None:
        """等待在途并关闭引擎（幂等由引擎保证）。"""
        try:
            self._abort_step()
        finally:
            self._engine.close()
            for batch in ([self._async_active] if self._async_active is not None else []) + self._async_pending:
                for load in batch.loads:
                    self._release_async_load(load)
            for load in self._async_queue:
                self._release_async_load(load)
            self._async_queue = []
            self._async_active = None
            self._async_pending = []

    def abort(self) -> None:
        """请求失败收尾：drain 双 bank、回滚写计划并释放读 pin。"""
        self._abort_step()

    # ---- 内存权威索引：worker → scheduler 增量发布 ----

    def _record_store_outcome(self, keys, ok: bool) -> None:
        """记录本步本 rank 的持久化结局，待 worker meta 取走。

        同一 key 在一步内至多计一次（rank 内去重），聚合后的计数即
        "报告成功的 rank 数"；失败集合优先——任一 rank 失败即整批
        在调度侧 fail-closed 回收预留。
        """
        for key in keys:
            key = bytes(key)
            if ok:
                if key in self._committed_this_step:
                    continue
                self._committed_this_step.add(key)
                self._store_committed[key] = 1
            else:
                self._store_failed.add(key)
                self._store_committed.pop(key, None)

    def _settle_unreported_plans(self) -> None:
        """把本步"调度侧已预留但本 rank 未结算"的 key 报为失败。

        调度侧的容量预留（plan_store）此前靠扫盘对账释放；内存权威
        索引下必须由 worker 显式回报，否则 load 失败 / 计划被拒 /
        提前返回等路径会让预留永久泄漏。只覆盖 scheduler 确实做过
        预留的批（save_generations 非空），幂等。
        """
        for meta in getattr(self._metadata, "requests", []) or []:
            if meta.save_chunk_count <= 0:
                continue
            if not getattr(meta, "save_generations", None):
                # scheduler 判定全部已驻留或未受理，没有预留可释放
                continue
            try:
                req_keys = self._meta_keys(meta)
            except Exception:
                continue
            start = meta.save_chunk_start
            for key in req_keys[start:start + meta.save_chunk_count]:
                key = bytes(key)
                if key in self._committed_this_step:
                    continue
                self._store_failed.add(key)

    def build_connector_worker_meta(self):
        """交出本步索引增量（vLLM 每步调用一次，调用即清空）。"""
        # vLLM can keep a request parked without invoking start_load_kv or
        # get_finished again.  Poll detached plans from the per-step metadata
        # heartbeat so a resident feeder can publish completion across those
        # scheduler steps.
        self._poll_async_loads()
        self._settle_unreported_plans()
        self._harvest_read_timing()
        if (not self._store_committed and not self._store_failed
                and not self._index_forgotten and not self._index_evicted
                and not self._read_samples and not self._step_samples
                and not self._profile_samples and not any(self._prefetch_stats)
                and not self._prefetch_wait_ms):
            self._committed_this_step.clear()
            return None
        meta = TuttiWorkerMetadata(
            committed=dict(self._store_committed),
            failed=set(self._store_failed),
            forgotten=set(self._index_forgotten),
            evicted=set(self._index_evicted),
            read_samples=list(self._read_samples),
            step_samples=list(self._step_samples),
            profile_samples=list(self._profile_samples),
            prefetch_stats=tuple(self._prefetch_stats),
            prefetch_wait_ms=list(self._prefetch_wait_ms),
        )
        self._store_committed = {}
        self._store_failed = set()
        self._committed_this_step = set()
        self._index_forgotten = set()
        self._index_evicted = set()
        self._read_samples = []
        self._step_samples = []
        self._profile_samples = []
        self._prefetch_stats = [0, 0, 0, 0]
        self._prefetch_wait_ms = []
        return meta

    def _record_profile(self, *, mode: int, chunks: int, layers: int,
                        io_ms: float, wall_ms: float, queue_ms: float,
                        overlap_ratio: float, exposed_wait_ms: float = -1.0) -> None:
        """Store a bounded rank-local transfer sample for health aggregation."""
        if chunks <= 0 or layers <= 0 or io_ms <= 0 or wall_ms <= 0:
            return
        segment = getattr(self._engine, "_segment_bytes", None)
        if not isinstance(segment, int) or segment <= 0:
            return
        self._profile_samples.append((
            int(mode), int(chunks), int(layers), int(chunks) * int(layers),
            float(io_ms), float(wall_ms), max(0.0, float(queue_ms)),
            int(chunks) * int(layers) * segment, float(overlap_ratio),
            float(exposed_wait_ms),
        ))
        if len(self._profile_samples) > _SAMPLE_LIMIT:
            del self._profile_samples[:-_SAMPLE_LIMIT]

    # ---- 异步加载 ----

    def _enqueue_async_load(self, meta) -> None:
        """pin 一个异步加载的 chunk 区间并排队；不可读时直接报完成 + 失败块。"""
        req_id = str(getattr(meta, "req_id", ""))
        queued = list(self._async_queue)
        if self._async_active is not None:
            queued.extend(self._async_active.loads)
        for batch in self._async_pending:
            queued.extend(batch.loads)
        if req_id in self._async_finished or any(load.req_id == req_id for load in queued):
            return
        first_chunk, n_chunks = _load_chunk_span(
            meta.load_start_token, meta.load_tokens, self._chunk_tokens
        )
        if n_chunks <= 0:
            self._async_finished.add(req_id)
            return
        req_keys = self._meta_keys(meta)
        req_keys = req_keys[first_chunk:first_chunk + n_chunks]
        tables = self._chunk_block_tables(meta, first_chunk + n_chunks)[first_chunk:]
        blocks = {int(block) for table in tables for block in table}
        # 与同步路径同一契约：块表不完整说明上层契约被破坏，直接失败。
        self._validate_direct_or_fail(tables)
        try:
            self._engine.pin(req_keys)
        except KeyError as exc:
            missing = exc.args[0] if exc.args else ()
            if isinstance(missing, (list, tuple, set, frozenset)):
                self._index_forgotten.update(bytes(key) for key in missing)
            self._async_error_blocks.update(blocks)
            self._async_finished.add(req_id)
            return
        self._async_queue.append(_AsyncLoad(
            req_id=req_id,
            keys=tuple(req_keys),
            block_tables=tuple(tuple(table) for table in tables),
            enqueued_ns=time.perf_counter_ns(),
        ))
        self._prefetch_stats[0] += 1
        _LOG.debug("ASYNC_LOAD_QUEUED req=%s chunks=%d", req_id, n_chunks)

    def _kick_async_loads(self) -> None:
        """预先把等待请求入队；常驻服务控制实际后台提交。"""
        # Async loads may be the only work in a scheduler step: the request is
        # parked in WAITING_FOR_REMOTE_KVS, so vLLM does not open the ordinary
        # prefill feeder for this step.  Open a private feeder window for the
        # detached read; otherwise the read service correctly (but forever)
        # waits for a foreground compute callback that cannot arrive.
        if self._async_queue:
            begin_feeder = getattr(self._engine, "begin_prefill_feeder", None)
            feeder_open = bool(getattr(self._engine, "_prefill_feeder_open", False))
            # A previous foreground step may leave the feeder open with a
            # completed compute fence. Reusing that epoch would make a parked
            # detached plan wait forever, because the old fence forbids
            # submissions after compute completion. Start a fresh detached
            # epoch once that fence has settled; keep the current epoch while
            # foreground compute is still in flight.
            compute_done = getattr(self._engine, "_prefill_compute_done", None)
            old_compute_done = False
            if feeder_open and compute_done is not None:
                query = getattr(compute_done, "query", None)
                try:
                    old_compute_done = callable(query) and bool(query())
                except Exception:
                    old_compute_done = False
            if callable(begin_feeder) and (not feeder_open or old_compute_done):
                begin_feeder(True)
                advance_feeder = getattr(self._engine, "advance_prefill_feeder", None)
                if callable(advance_feeder):
                    advance_feeder(0)
        persistent = bool(getattr(self._engine, "direct", False))
        if not persistent and (
                self._async_active is not None
                or not getattr(self._engine, "_prefill_feeder_open", False)):
            return
        chunk_limit = max(1, int(self._max_chunks_per_wave or 1))
        while self._async_queue:
            # Merge FIFO requests while keeping each detached plan within the
            # configured direct-read wave budget. A single oversized request
            # remains intact and gets its own plan.
            loads = []
            chunks = 0
            for candidate in self._async_queue:
                candidate_chunks = len(candidate.keys)
                if loads and chunks + candidate_chunks > chunk_limit:
                    break
                loads.append(candidate)
                chunks += candidate_chunks
                if chunks >= chunk_limit:
                    break
            del self._async_queue[:len(loads)]
            keys = [key for load in loads for key in load.keys]
            tables = [list(table) for load in loads for table in load.block_tables]
            layers = self._callback_to_physical or tuple(range(self._num_layers))
            queued_ns = time.perf_counter_ns()
            try:
                with nvtx_range(
                    f"tutti.request.load_async|requests={len(loads)}|chunks={len(keys)}"
                ):
                    plan = self._engine.start_async_read_plan(keys, tables, layers)
            except Exception as exc:
                _LOG.error("ASYNC_LOAD_START_FAILED requests=%d chunks=%d: %s",
                           len(loads), len(keys), exc)
                self._finish_async_loads(loads, ok=False)
                continue
            batch = _AsyncBatch(
                loads=loads, plan=plan, chunks=len(keys), queued_ns=queued_ns
            )
            self._prefetch_stats[1] += len(loads)
            if self._async_active is None:
                self._async_active = batch
            else:
                self._async_pending.append(batch)
            if not persistent:
                break

    def _poll_async_loads(self) -> None:
        """只交出已安全结算的计划，不在调度轮询中提交 IO。"""
        batches = ([self._async_active] if self._async_active is not None else [])
        batches.extend(self._async_pending)
        remaining = []
        for batch in batches:
            state = batch.plan.poll()
            if state is None:
                remaining.append(batch)
                continue
            ok = bool(state)
            read_ms = batch.plan.read_ms()
            wall_ms = (time.perf_counter_ns() - batch.queued_ns) / 1e6
            if ok and read_ms:
                self._add_sample(self._read_samples, batch.chunks, read_ms)
            layers = len(getattr(batch.plan, "physical_layers", ())) or self._num_layers
            first_queued_ns = min(
                (load.enqueued_ns for load in batch.loads if load.enqueued_ns),
                default=batch.queued_ns,
            )
            queue_ms = max(0.0, (batch.queued_ns - first_queued_ns) / 1e6)
            self._record_profile(
                mode=1, chunks=batch.chunks, layers=layers,
                io_ms=float(read_ms or 0.0), wall_ms=wall_ms,
                queue_ms=queue_ms, overlap_ratio=-1.0,
                exposed_wait_ms=-1.0,
            )
            log = _LOG.info if ok else _LOG.error
            log(
                "DIRECT_ASYNC_READ_DONE ok=%s requests=%d chunks=%d read_ms=%s "
                "wall_ms=%.1f io_gbps=%s error=%s",
                ok, len(batch.loads), batch.chunks,
                f"{read_ms:.1f}" if read_ms else "n/a", wall_ms,
                self._format_io_gbps(
                    batch.chunks,
                    len(getattr(batch.plan, "physical_layers", ())) or self._num_layers,
                    read_ms,
                ),
                getattr(batch.plan, "failure", None),
            )
            self._finish_async_loads(batch.loads, ok=ok)
            self._prefetch_stats[2 if ok else 3] += len(batch.loads)
            completed_ns = time.perf_counter_ns()
            for load in batch.loads:
                if load.enqueued_ns:
                    self._prefetch_wait_ms.append(
                        max(0.0, (completed_ns - load.enqueued_ns) / 1e6)
                    )
            if len(self._prefetch_wait_ms) > _SAMPLE_LIMIT:
                del self._prefetch_wait_ms[:-_SAMPLE_LIMIT]
        self._async_active = remaining[0] if remaining else None
        self._async_pending = remaining[1:]

    def _finish_async_loads(self, loads, ok: bool) -> None:
        for load in loads:
            self._release_async_load(load)
            if not ok:
                self._async_error_blocks.update(
                    int(block) for table in load.block_tables for block in table
                )
            self._async_finished.add(load.req_id)

    def _release_async_load(self, load: _AsyncLoad) -> None:
        try:
            self._engine.unpin(list(load.keys))
        except Exception as exc:
            _LOG.warning("ASYNC_LOAD_UNPIN_FAILED req=%s: %s", load.req_id, exc)

    # ---- 代价模型样本 ----

    def _check_open_ios(self) -> None:
        """不变式：步末 drain 完，除异步读计划外不应再有未释放的 IO 句柄。

        runtime 对“已完成未释放”的句柄有硬上限（max_terminal_results），
        泄漏累积到上限后所有提交被拒；这里在泄漏刚出现时就报出来。
        """
        if self._async_active is not None:
            return
        store = getattr(self._engine, "_store", None)
        count = getattr(getattr(store, "_runtime", None), "open_io_count", None)
        if not callable(count):
            return
        try:
            n = int(count())
        except Exception:
            return
        if n > self._open_io_reported:
            _LOG.warning("TUTTI_IO_HANDLES_LEAKED open=%d after step drain", n)
        self._open_io_reported = n

    def _harvest_read_timing(self) -> None:
        """把末层 fence 已完成的同步读计划转成 (chunks, ms) 样本。"""
        pending = []
        for chunks, plan in self._read_timing:
            capture = getattr(plan, "_capture_read_tail", None)
            if callable(capture):
                capture()
            tail_ms = getattr(plan, "_read_tail_ms", None)
            if tail_ms:
                if getattr(plan, "_profile_recorded", False):
                    continue
                profile = getattr(plan, "compute_wait_profile", lambda: (0.0, 0.0))()
                if profile is None:
                    pending.append((chunks, plan))
                    continue
                overlap_ratio, exposed_wait_ms = profile
                self._add_sample(self._read_samples, chunks, tail_ms)
                layers = int(getattr(plan, "layer_count", self._num_layers))
                self._record_profile(
                    mode=0, chunks=chunks, layers=layers,
                    io_ms=float(tail_ms),
                    wall_ms=float(getattr(plan, "_profile_wall_ms", tail_ms)),
                    queue_ms=0.0,
                    overlap_ratio=overlap_ratio,
                    exposed_wait_ms=(
                        float(exposed_wait_ms)
                        if exposed_wait_ms is not None else -1.0
                    ),
                )
                plan._profile_recorded = True
            elif callable(capture):
                pending.append((chunks, plan))
        self._read_timing = pending

    @staticmethod
    def _add_sample(samples: list, x: int, ms: float) -> None:
        if x > 0 and ms > 0:
            samples.append((int(x), float(ms)))
            if len(samples) > _SAMPLE_LIMIT:
                del samples[:-_SAMPLE_LIMIT]

    def _format_io_gbps(self, chunks: int, layers: int, ms: float | None) -> str:
        """Format direct-read throughput without affecting the read path."""
        segment = getattr(self._engine, "_segment_bytes", None)
        if not isinstance(segment, int) or segment <= 0 or not ms or ms <= 0:
            return "n/a"
        return f"{chunks * layers * segment / (float(ms) * 1_000_000.0):.3f}"

    def _start_step_timing(self, had_sync_read: bool) -> None:
        """在计算流上记本步起点（GPU 时间），供 compute_ms(tokens) 拟合。

        只有不含同步读的步才是"纯计算"样本：同步读会让计算流等读 fence。
        """
        self._step_timing = None
        tokens = int(getattr(self._metadata, "step_tokens", 0) or 0)
        if tokens <= 0 or not torch.cuda.is_available():
            return
        try:
            if torch.cuda.is_current_stream_capturing():
                return
            start = torch.cuda.Event(enable_timing=True)
            start.record()
        except Exception:
            return
        self._step_timing = [start, None, tokens, bool(had_sync_read)]

    def _end_step_timing(self) -> None:
        timing = self._step_timing
        if timing is None or timing[1] is not None:
            return
        try:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
        except Exception:
            self._step_timing = None
            return
        timing[1] = end
        self._step_timing_pending.append(timing)
        if len(self._step_timing_pending) > _STEP_TIMING_PENDING_LIMIT:
            del self._step_timing_pending[:-_STEP_TIMING_PENDING_LIMIT]
        self._step_timing = None

    def _harvest_step_timing(self) -> None:
        """取走 GPU 上已完成的步计时（非阻塞；未完成的留到下一步）。"""
        self._step_timing = None  # 没走到 wait_for_save 的步（无前向）丢弃
        pending = []
        for start, end, tokens, had_sync_read in self._step_timing_pending:
            try:
                if not end.query():
                    pending.append([start, end, tokens, had_sync_read])
                    continue
                ms = float(start.elapsed_time(end))
            except Exception:
                continue
            if not had_sync_read:
                self._add_sample(self._step_samples, tokens, ms)
        self._step_timing_pending = pending

    # ---- 内部 ----

    def _start_load_layer(self, layer_idx: int) -> None:
        """发起一层的读取批。"""
        if self._load_failed:
            return
        self._load_handles[layer_idx] = self._engine.load_layer(
            self._load_keys, layer_idx, self._load_block_tables
        )

    def _on_async_read_failure(self, error) -> None:
        """Record an asynchronous read failure without blocking callbacks."""
        self._mark_load_failure(error)

    def _prefetch_load_layers(self, first_idx: int) -> None:
        """提交从 ``first_idx`` 起的有限层窗口（**仅测试使用**）。

        生产路径不调用它（09-18 review R4 复核：调用者只有
        tests/python 的 adapter 测试）。它通过 ``_compat_prefetch_active``
        开启 callback 路径的兼容等待分支，用于覆盖无 fence 的旧式后端。

        staging 环窗本身对波次覆盖负责背压；这里仅限制层级在途数，
        因而不会创建无界 async bulk 队列。若环窗容量不足，底层
        ``acquire`` 会在复用前驱槽位时等待其完成，保持既有安全契约。
        """
        self._compat_prefetch_active = True
        end = min(self._num_layers, first_idx + self._lookahead_k)
        for layer_idx in range(first_idx, end):
            if layer_idx not in self._load_handles:
                self._start_load_layer(layer_idx)

    def _finalize_load_state(self, suppress_errors: bool = False) -> None:
        """Drain remaining read callbacks and release any outstanding pin."""
        first_error = None
        handles = list(self._load_handles.values())
        self._load_handles = {}
        if self._read_plan is not None:
            try:
                self._read_plan.abort()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
            self._read_plan = None
        for handle in handles:
            try:
                handle.wait()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if self._pinned:
            try:
                self._engine.unpin(self._load_keys)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
            self._pinned = False
        self._load_keys = []
        self._load_block_tables = []
        if first_error is not None and not suppress_errors:
            raise first_error

    def _abort_step(self, timeout=None):
        """Best-effort full-direction drain while preserving the first error."""
        end_feeder = getattr(self._engine, "end_prefill_feeder", None)
        if callable(end_feeder):
            end_feeder()
        first_error = None
        if self._read_plan is not None:
            try:
                self._read_plan.abort()
            except Exception as exc:
                first_error = exc
            self._read_plan = None
        try:
            self._engine.abort(timeout=timeout)
        except TypeError:
            try:
                self._engine.abort()
            except Exception as exc:
                first_error = exc
        except Exception as exc:
            first_error = exc
        try:
            self._finalize_load_state(suppress_errors=False)
        except Exception as exc:
            if first_error is None:
                first_error = exc
        if self._save_keys:
            try:
                self._engine.confirm_store(self._save_keys, ok=False)
            except Exception:
                pass
            self._record_store_outcome(self._save_keys, ok=False)
        self._save_inflight = []
        self._defer_write_event = None
        self._save_seen_callbacks = set()
        self._save_error = None
        self._save_keys = None
        self._save_generations = []
        self._save_block_tables = []
        return first_error

    def _mark_load_failure(self, error=None) -> None:
        """Record logical request/chunk failures and rebuild local block IDs."""
        self._load_failed = True
        if not self._load_request_spans:
            # Legacy layer-at-a-time callers do not provide scheduler request
            # spans. Preserve their fail-closed contract locally; the real
            # step-feeder path always rebuilds IDs from logical request/chunk
            # coordinates after TP consensus.
            self._load_error_blocks = {
                int(block)
                for chunk_blocks in self._load_block_tables
                for block in chunk_blocks
            }
            return
        failed_flat_chunks = set()
        if (isinstance(error, LoadGateError) and not error.whole_operation
                and error.failed_batch_indices):
            failed_flat_chunks.update(
                index
                for index in error.failed_batch_indices
                if 0 <= index < len(self._load_block_tables)
            )
        failures = []
        for span in self._load_request_spans:
            span_start = span.flat_chunk_start
            span_end = span_start + span.chunk_count
            candidates = [
                index for index in failed_flat_chunks
                if span_start <= index < span_end
            ]
            if failed_flat_chunks and not candidates:
                continue
            local_offset = min(candidates) - span_start if candidates else 0
            first_chunk = span.first_chunk_ordinal + local_offset
            failures.append(_LogicalFailure(
                span.request_ordinal,
                first_chunk,
                span.chunk_count - local_offset,
            ))
        if not failures:
            failures = list(self._all_loaded_request_failures())
        self._install_logical_failures(failures)

    def _all_loaded_request_failures(self):
        return tuple(
            _LogicalFailure(
                span.request_ordinal,
                span.first_chunk_ordinal,
                span.chunk_count,
            )
            for span in self._load_request_spans
        )

    def _install_logical_failures(self, failures) -> None:
        for failure in failures:
            existing = self._load_logical_failures.get(
                failure.request_ordinal
            )
            if existing is not None:
                start = min(
                    existing.first_chunk_ordinal,
                    failure.first_chunk_ordinal,
                )
                end = max(
                    existing.first_chunk_ordinal
                    + existing.affected_chunk_count,
                    failure.first_chunk_ordinal
                    + failure.affected_chunk_count,
                )
                failure = _LogicalFailure(
                    failure.request_ordinal, start, end - start
                )
            self._load_logical_failures[failure.request_ordinal] = failure
        self._load_error_blocks = set()
        self._load_error_request_ids = set()
        for span in self._load_request_spans:
            failure = self._load_logical_failures.get(span.request_ordinal)
            if failure is None:
                continue
            local_start = max(
                0,
                failure.first_chunk_ordinal - span.first_chunk_ordinal,
            )
            local_end = min(
                span.chunk_count,
                failure.first_chunk_ordinal
                + failure.affected_chunk_count
                - span.first_chunk_ordinal,
            )
            if local_start >= local_end:
                continue
            self._load_error_request_ids.add(span.req_id)
            for index in range(
                    span.flat_chunk_start + local_start,
                    span.flat_chunk_start + local_end):
                blocks = self._load_block_tables[index]
                self._load_error_blocks.update(int(block) for block in blocks)

    def _diag_callback(self, direction: str, layer_name: str,
                       callback: int, physical: int) -> None:
        if not self._diag_enabled:
            return
        sequence = (self._diag_wait_sequence if direction == "wait"
                    else self._diag_save_sequence)
        sequence.append(layer_name)
        _LOG.warning(
            "FEEDER_DIAG callback t_ns=%d direction=%s callback_index=%d "
            "callback_ordinal=%d physical_ordinal=%d layer_name=%s",
            time.monotonic_ns(), direction, len(sequence) - 1, callback,
            physical, layer_name,
        )

    def _resolve_callback(self, layer_name: str) -> tuple[int, int]:
        callback = self._callback_by_name.get(layer_name)
        if callback is not None:
            return callback, self._callback_to_physical[callback]
        physical = self._resolve_physical_layer(layer_name)
        if not self._callback_to_physical:
            return physical, physical
        try:
            callback = self._callback_to_physical.index(physical)
        except ValueError as exc:
            raise ValueError(
                f"physical KV layer {physical} has no feeder callback: "
                f"{layer_name!r}"
            ) from exc
        return callback, physical

    def _chunk_block_tables(self, meta, count: int) -> list[list[int]]:
        """计算前 count 个 chunk 各自的块号表（块号可任意分布）。"""
        blocks = meta.block_ids
        physical_tokens = self._physical_chunk_tokens or self._chunk_tokens
        per_chunk = self._blocks_per_chunk or (
            -(-physical_tokens // self._block_size)
        )
        return [
            list(blocks[i * per_chunk:(i + 1) * per_chunk])
            for i in range(count)
        ]

    def _report_load_errors(self, request_ordinal: int, meta,
                            first_chunk: int, n_chunks: int) -> None:
        """把读取未遂区间覆盖的块上报为重算。"""
        per_chunk = self._blocks_per_chunk or (
            -(-(self._physical_chunk_tokens or self._chunk_tokens)
               // self._block_size)
        )
        blocks = meta.block_ids
        start_blk = first_chunk * per_chunk
        end_blk = min((first_chunk + n_chunks) * per_chunk, len(blocks))
        if end_blk > start_blk:
            self._load_error_blocks.update(blocks[start_blk:end_blk])
        self._load_failed = True
        self._load_logical_failures[request_ordinal] = _LogicalFailure(
            request_ordinal, first_chunk, n_chunks
        )
        self._load_error_request_ids.add(str(meta.req_id))

    def _resolve_physical_layer(self, layer_name: str) -> int:
        """把层名解析为层序号。

        两种登记模式统一按名解析：优先提取层名中的序号
        （layers.{i} 约定）；无序号时查学习映射（首次出现序），
        未见过则按已学习层数顺延登记。解析结果校验层号范围；
        登记模式下列表未收录的层名、任何越界结果均抛错——
        层号错位会静默写错层，宁可失败。
        """
        exact = self._physical_by_name.get(layer_name)
        if exact is not None:
            return exact
        if self._kv_caches:
            try:
                return self._layer_names.index(layer_name)
            except ValueError:
                raise ValueError(
                    f"层名未在逐层登记中：{layer_name!r}"
                    f"（已登记 {len(self._layer_names)} 层）"
                )
        match = _LAYER_NAME_RE.search(layer_name)
        if match:
            idx = int(match.group(1))
        else:
            idx = self._name_to_idx.get(layer_name)
            if idx is None:
                idx = len(self._name_to_idx)
                self._name_to_idx[layer_name] = idx
        if not 0 <= idx < self._num_layers:
            raise ValueError(
                f"层名 {layer_name!r} 解析层号 {idx} 越界"
                f"（层数 {self._num_layers}）"
            )
        return idx

    def _configure_callback_map(self, num_layers: int) -> None:
        """Separate callback order from physical KV-cache ordinal."""
        physical_names = tuple(self._layer_names)
        if not physical_names and len(self._kv_group_layer_names) == num_layers:
            physical_names = self._kv_group_layer_names
        self._physical_by_name = {
            name: ordinal for ordinal, name in enumerate(physical_names)
        }

        callback_names = self._kv_group_layer_names or physical_names
        callback_to_physical = []
        for callback, name in enumerate(callback_names):
            physical = self._physical_by_name.get(name)
            if physical is None:
                match = _LAYER_NAME_RE.search(name)
                if match:
                    physical = int(match.group(1))
            if physical is None or not 0 <= physical < num_layers:
                raise ValueError(
                    f"callback layer {name!r} cannot map to physical KV layer"
                )
            callback_to_physical.append(physical)
        if not callback_to_physical:
            callback_to_physical = list(range(num_layers))
        if len(set(callback_to_physical)) != len(callback_to_physical):
            raise ValueError("callback plan maps multiple names to one physical layer")
        self._callback_to_physical = tuple(callback_to_physical)
        self._callback_by_name = {
            name: callback for callback, name in enumerate(callback_names)
        }
        if self._diag_enabled:
            _LOG.warning(
                "FEEDER_DIAG callback_map t_ns=%d physical_count=%d "
                "callback_count=%d callback_to_physical=%r",
                time.monotonic_ns(), num_layers,
                len(self._callback_to_physical), self._callback_to_physical,
            )

    def _ensure_bound(self) -> None:
        """Direct-first 绑定；不满足准入时才分配 staged 环窗。

        池为加速侧内存时构造两端搬运钩子并经 bind 注入（bind 参数
        优先于引擎配置中的同名钩子；逐层常见布局走布局发现 + 搬运
        函数，跨层交织布局走块表索引拷贝）；池为主存或布局无法识别
        时不注入，保持配置钩子或缺省 no-op 行为。
        """
        if self._bound:
            return
        if self._cross_pool is not None:
            if self._cross_pool.dim() < 2:
                raise ValueError(
                    "跨层池至少 2 维（[块数, 层数, ...]），got shape="
                    f"{tuple(self._cross_pool.shape)}"
                )
            # 跨层池布局为 [块数, 层数, 块大小, K/V, 通道]（CROSS_LAYER
            # 模式实测；层数在第 1 维，块数在第 0 维）。
            num_layers = int(self._cross_pool.shape[1])
        elif self._kv_caches:
            num_layers = len(self._kv_caches)
        else:
            raise RuntimeError("尚未登记任何显存对象，无法绑定")
        if num_layers <= 0:
            raise RuntimeError("登记的层数为空，无法绑定")
        if self._chunk_kv_bytes % num_layers != 0:
            raise ValueError(
                f"chunk_kv_bytes({self._chunk_kv_bytes}) 不能按层数"
                f"({num_layers}) 整分"
            )
        self._configure_callback_map(num_layers)
        segment_bytes = self._chunk_kv_bytes // num_layers
        blocks_per_chunk = self._blocks_per_chunk or (
            -(-(self._physical_chunk_tokens or self._chunk_tokens)
               // self._block_size)
        )
        direct_pool = self._cross_pool if self._cross_pool is not None else self._kv_caches
        try_direct = getattr(self._engine, "try_bind_direct", None)
        if callable(try_direct) and try_direct(
                direct_pool, num_layers, blocks_per_chunk):
            self._num_layers = num_layers
            self._window = None
            self._read_window = None
            self._write_window = None
            self._bound = True
            return
        self._bind_staged(num_layers, segment_bytes, blocks_per_chunk)

    def _bind_staged(self, num_layers: int, segment_bytes: int,
                     blocks_per_chunk: int) -> None:
        """Allocate and bind the staged fallback after direct rejection."""
        # 原 staging 总槽数不变，但静态拆为 read/write 两个 bank。
        # 槽位深度只决定 CUDA event 保护下的复用距离；层计划始终
        # 在 start_load_kv 的同一 host enqueue 阶段完整提交。
        window_layers = min(self._lookahead_k, num_layers)
        bank_slots = self._max_chunks_per_wave * window_layers
        slots = 2 * bank_slots
        # Staging must be local to the registered KV pool. The deployment
        # preset binds the matching rank-local DataPath/IO streams to this
        # accelerator; cross-device staging would add P2P traffic and can
        # exhaust one GPU's queue group during TP initialization.
        if self._cross_pool is not None:
            pool_device = self._cross_pool.device
        elif self._kv_caches:
            pool_device = getattr(
                next(iter(self._kv_caches.values())), "device", torch.device("cpu")
            )
        else:
            pool_device = torch.device("cpu")
        if pool_device.type == "cuda":
            # 64 KiB 对齐分配：真机注册 DEVICE 内存要求基址按 snvme
            # GPU 页粒度（64 KiB）对齐，torch 分配器不保证——超量
            # 分配后取对齐切片（共享存储，无拷贝）。
            slack = 65536
            block = torch.empty(
                slots * segment_bytes + slack, dtype=torch.uint8,
                device=pool_device,
            )
            base = block.data_ptr()
            skip = (slack - base % slack) % slack
            staging = block[skip : skip + slots * segment_bytes]
            raw = staging
        else:
            staging = torch.empty(
                slots * segment_bytes, dtype=torch.uint8, pin_memory=True
            )
            raw = staging.numpy()
        read_window = RingWindow(
            raw, bank_slots, segment_bytes,
            capacity_per_wave=self._max_chunks_per_wave,
            slot_base=0,
        )
        write_window = RingWindow(
            raw, bank_slots, segment_bytes,
            capacity_per_wave=self._max_chunks_per_wave,
            slot_base=bank_slots,
        )
        gather_fn = scatter_fn = None
        layer_view = self._layer_view()
        if layer_view is not None and getattr(layer_view(0), "is_cuda", False):
            reference = layer_view(0)
            interleaved = _is_interleaved_kv(reference)
            fmt = (
                None if interleaved else discover_engine_format(
                    reference, use_mla=reference.dim() == 3
                )
            )
            hooks = PagedTransferHooks(
                layer_view, staging, segment_bytes,
                self._physical_chunk_tokens or self._chunk_tokens,
                self._block_size, fmt,
            )
            gather_fn, scatter_fn = hooks.gather, hooks.scatter
        bind_caches = self._kv_caches if self._kv_caches else (
            self._cross_pool if self._cross_pool is not None else {}
        )
        self._engine.bind(
            bind_caches,
            read_window, num_layers, blocks_per_chunk,
            write_window=write_window,
            gather_fn=gather_fn, scatter_fn=scatter_fn,
            force_staged=True,
        )
        self._num_layers = num_layers
        self._window = read_window
        self._read_window = read_window
        self._write_window = write_window
        self._bound = True

    def _validate_direct_or_fail(self, block_tables) -> None:
        """提交前校验直连 block tables；不符即失败，不再降级到 staged。

        触发条件是 block table 长度与该 chunk 的块数不符，即 chunk 不满。保存
        计划按包络推进、只统计完整 chunk，故该条件不该成立；真成立说明上层契约
        已被破坏，此时静默换路径只会掩盖缺陷。
        """
        if not bool(getattr(self._engine, "direct", False)):
            return
        validate = getattr(self._engine, "validate_direct_block_tables", None)
        if not callable(validate):
            return
        try:
            validate(block_tables)
        except Exception as exc:
            # 仍经 Engine 抛出：它把"直连绑定后不再降级"这条契约收在一处，
            # 并把原因包装成 DirectTransferUnavailable。
            reject = getattr(self._engine, "fallback_from_direct", None)
            if callable(reject):
                reject(exc)
            raise

    def _layer_view(self):
        """返回层序号 → paged 张量的访问器；未登记任何池时为 None。

        跨层池布局为 [块数, 层数, ...]（CROSS_LAYER 模式），逐层切片
        取第 1 维。
        """
        if self._cross_pool is not None:
            pool = self._cross_pool
            return lambda idx: pool[:, idx]
        if self._kv_caches:
            names = self._layer_names
            caches = self._kv_caches
            return lambda idx: caches[names[idx]]
        return None
