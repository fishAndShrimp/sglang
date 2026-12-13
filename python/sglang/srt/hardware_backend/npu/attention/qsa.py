# SPDX-License-Identifier: Apache-2.0
# FIA page handling is adapted from vllm_ascend/models/qwen4_exp/fia.py.
# Prefill routing and the indexer's request layout follow attention_dispatch.py
# and lightning_indexer.py in the same directory.
"""Qwen sparse attention with logical block IDs throughout the NPU path."""

from functools import lru_cache
from itertools import accumulate, groupby

import torch
import triton
import triton.language as tl
from sgl_kernel_npu.operators import attention
from sgl_kernel_npu.operators.indexer import lightning_indexer_v2
from sgl_kernel_npu.operators.norm import can_use_qsa_rmsnorm_mrope, qsa_rmsnorm_mrope

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.attention.qsa.metadata import compressed_decode_view
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QSAMTPSharedSparseIndices,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.common import round_up

_QSA_FULL_REFRESH_FUSED = envs.SGLANG_NPU_QSA_FUSED_VERIFY_REFRESH.get()

# Path selection (token counts).
_ROPE_LOOKUP_MAX_ROWS = 128
_GBSA_PREFILL_MIN_PREFIX_TOKENS = 24 * 1024
_MAX_TESTED_DIRECT_VERIFY_TOKENS = 4

# FIA mask workspace. Each row may also update one incomplete tail block.
_FIA_MAX_ROWS = 4096
_FIA_MASK_BYTES = 64 << 20
_FIA_TAIL_UPDATE_SLOTS = 1
_FIA_UPDATE_ALIGNMENT = 8

# CANN mode IDs are specific to each operator.
_GBSA_LAYOUT_KV_HEAD_QUERY_BLOCK_TOPK = 4
_GBSA_CAUSAL_MASK = 1
_GBSA_INCLUDE_PARTIAL_TAIL = 1
_GBSA_FP32_SOFTMAX = 0
_FIA_FULL_MASK = 0
_FIA_HIGH_PRECISION = 0
_INDEXER_RIGHT_ALIGNED_CAUSAL_MASK = 3

_GBSA_QUERY_BLOCK_SIZE = 1
_GBSA_MIN_KV_LENGTH = 1
_INDEXER_MIN_BLOCK_COUNT = 1
_PADDING_PAGE_ID = 0
_INVALID_BLOCK_ID = -1


@lru_cache(maxsize=1)
def _qsa_ops():
    """Load the packaged QSA operators on first use."""
    from sgl_kernel_npu._third_party.sgl_ops_transformer import ops

    return ops


@triton.jit
def _qsa_full_refresh_derived_kernel(
    lengths,
    seqused,
    counts,
    source_pages,
    indexer_pages,
    blocks,
    residual,
    valid,
    source_page_stride,
    counts_stride,
    num_requests,
    max_pages,
    width,
    RATIO: tl.constexpr,
    TOPK: tl.constexpr,
    KV_HEADS: tl.constexpr,
    PAGE_BLOCKS: tl.constexpr,
):
    # One program per query and 128 pages or ranks. The last query
    # owns the request page table. Each query has its own visibility.
    row = tl.program_id(0)
    partition = tl.program_id(1)
    length = tl.load(lengths + row)
    offsets = tl.arange(0, 128)
    if partition == 0:
        tl.store(seqused + row, tl.maximum(length, 1))
        count = tl.minimum(length // RATIO, TOPK)
        for head in tl.static_range(KV_HEADS):
            tl.store(counts + head * counts_stride + row, count)
        is_last = row % width == width - 1
        tl.store(blocks + row // width, tl.maximum(length // RATIO, 1), mask=is_last)
        tl.store(residual + row // width, length % RATIO, mask=is_last)
    if partition < PAGE_BLOCKS:
        request = row // width
        page_offsets = partition * 128 + offsets
        mask = (
            (page_offsets < max_pages)
            & (row % width == width - 1)
            & (request < num_requests)
        )
        page = tl.load(
            source_pages + request * source_page_stride + page_offsets,
            mask=mask,
            other=0,
        )
        tl.store(
            indexer_pages + request * max_pages + page_offsets,
            tl.where(length >= RATIO, page, 0),
            mask=mask,
        )
    else:
        rank = (partition - PAGE_BLOCKS) * 128 + offsets
        tl.store(
            valid + row * TOPK + rank,
            rank < length // RATIO,
            mask=rank < TOPK,
        )


def _refresh_graph_fused(paged, indexer, source_pages, lengths, width):
    page_blocks = triton.cdiv(source_pages.size(1), 128)
    rank_blocks = triton.cdiv(indexer.profile.block_topk, 128)
    _qsa_full_refresh_derived_kernel[(lengths.numel(), page_blocks + rank_blocks)](
        lengths,
        paged.options["seqused_kv"],
        paged.counts,
        source_pages,
        indexer.pages,
        indexer.blocks,
        indexer.residual,
        indexer.valid,
        source_pages.stride(0),
        paged.counts.stride(0),
        source_pages.size(0),
        source_pages.size(1),
        width,
        RATIO=indexer.profile.compress_ratio,
        TOPK=indexer.profile.block_topk,
        KV_HEADS=paged.counts.size(0),
        PAGE_BLOCKS=page_blocks,
        num_warps=1,
    )
    paged.schedule.copy_(paged.build())
    indexer.refresh_schedule(source_pages.size(0))


def norm_rope(tensor, positions, norm, rotary):
    """Normalize and rotate indexer Q or K in one call, or return None to fall back."""
    if not (
        # The fused rotation uses NeoX pairs and interleaves axes for image positions.
        rotary.is_neox_style
        and (positions.ndim == 1 or getattr(rotary, "mrope_interleaved", False))
        and not getattr(rotary, "mrope_interleaved_glm", False)
        and can_use_qsa_rmsnorm_mrope(
            tensor.dtype, norm.weight.dtype, rotary.rotary_dim
        )
    ):
        return None
    cache = rotary.cos_sin_cache
    # For short batches, let the fused kernel look up RoPE values itself.
    lookup = positions.ndim == 2 and positions.size(-1) <= _ROPE_LOOKUP_MAX_ROWS
    return qsa_rmsnorm_mrope(
        tensor,
        norm.weight,
        cache if lookup else cache[positions.long()].to(tensor.dtype),
        norm.variance_epsilon,
        getattr(rotary, "mrope_section", None) or (),
        rotary.rotary_dim,
        positions=positions if lookup else None,
    )


class GBSAMetadata:
    def __init__(
        self, pages, cu_q, lengths, visible, heads, max_query, *, profile, page_size
    ):
        """Prepare the page table, lengths and work schedule that QSA layers share."""
        self.pages = pages
        self.profile = profile
        self.page_size = page_size
        self.options = dict(
            cu_seqlens_q=cu_q,
            seqused_kv=lengths,
            layout_q="TND",
            layout_kv="PA_BBND",
            layout_sparse_pattern=_GBSA_LAYOUT_KV_HEAD_QUERY_BLOCK_TOPK,
            mask_mode=_GBSA_CAUSAL_MASK,
            residual_block_mode=_GBSA_INCLUDE_PARTIAL_TAIL,
            is_consistent_topk=False,
            softmax_precision=_GBSA_FP32_SOFTMAX,
        )
        counts = (visible // profile.compress_ratio).clamp_max(profile.block_topk)
        self.counts = counts.expand(heads[1], -1).contiguous()
        # Only the index shape and counts enter the schedule. IDs are layer-local.
        self.shape = self.counts.new_empty((*self.counts.shape, profile.block_topk))
        self.heads = heads
        self.max_query = max_query
        self.schedule = self.build()

    def build(self):
        """Split GBSA work across cores based on the block count for each query."""
        return _qsa_ops().generic_block_sparse_attention_metadata(
            self.shape,
            self.counts,
            *self.heads,
            [_GBSA_QUERY_BLOCK_SIZE, self.profile.compress_ratio],
            max_seqlen_q=self.max_query,
            max_seqlen_kv=self.pages.shape[1] * self.page_size,
            **self.options,
        )

    def refresh_graph(self, lengths):
        """Update lengths and the schedule at the addresses recorded in the graph."""
        self.options["seqused_kv"].copy_(lengths.clamp_min(_GBSA_MIN_KV_LENGTH))
        counts = (lengths // self.profile.compress_ratio).clamp_max(
            self.profile.block_topk
        )
        self.counts.copy_(counts)
        self.schedule.copy_(self.build())

    def attend(self, q, k, v, blocks, scale):
        """Run GBSA with this layer's selected block IDs and the shared schedule."""
        ids, counts = attention.qsa_sort_count_groups(blocks.contiguous())
        num_kv_heads = k.size(2)
        ids = ids.expand(num_kv_heads, -1, -1).contiguous()
        counts = counts.expand(num_kv_heads, -1).contiguous()
        out, _ = _qsa_ops().generic_block_sparse_attention(
            q.contiguous(),
            k,
            v,
            ids,
            counts,
            [_GBSA_QUERY_BLOCK_SIZE, self.profile.compress_ratio],
            metadata=self.schedule,
            block_table=self.pages,
            softmax_scale=scale,
            **self.options,
        )
        return out


@lru_cache(maxsize=1)
def _fia_workspace(device, stream, block_topk):
    """Reuse the buffer that holds FIA's attention mask on this stream."""
    update_width = round_up(block_topk + _FIA_TAIL_UPDATE_SLOTS, _FIA_UPDATE_ALIGNMENT)
    return attention.QSAFIAMaskWorkspace(
        device, _FIA_MAX_ROWS, _FIA_MASK_BYTES, update_width
    )


def _fia(q, k, v, blocks, visible, pages, length, scale, out):
    """Turn the selected blocks into a token mask and write FIA's result into out."""
    n, h, d = q.shape
    page_size = k.size(1)
    width = round_up(length, page_size)
    pages = pages[:, : width // page_size]
    # FIA expects dense physical pages. Descriptor-backed KV can have whole
    # unused pages between consecutive logical pages.
    page_elements = page_size * k.shape[2] * d
    stride, remainder = divmod(k.stride(0), page_elements)
    if remainder or k.stride() != v.stride() or k.stride(1) != k.shape[2] * d:
        raise ValueError("FIA requires dense KV pages with whole-page strides")
    shape = ((k.shape[0] - 1) * stride + 1, page_size, k.shape[2] * d)
    strides = (page_elements, shape[-1], 1)
    num_kv_heads = k.shape[2]
    k, v = k.as_strided(shape, strides), v.as_strided(shape, strides)
    pages = (pages * stride if stride != 1 else pages).contiguous()
    tile = min(_FIA_MAX_ROWS, max(1, _FIA_MASK_BYTES // width))
    for start in range(0, n, tile):
        rows = slice(start, min(start + tile, n))
        size = rows.stop - start
        mask, selected = attention.build_qsa_fia_mask(
            blocks[rows],
            visible[rows],
            length,
            width,
            _fia_workspace(
                q.device, torch.npu.current_stream(q.device), blocks.size(-1)
            ),
        )
        result, _ = attention.fused_infer_attention_score_v2(
            q[rows].reshape(1, size, h * d).contiguous(),
            k,
            v,
            atten_mask=mask.view(1, 1, size, width),
            actual_seq_qlen=[size],
            actual_seq_kvlen=[length],
            num_query_heads=h,
            num_key_value_heads=num_kv_heads,
            softmax_scale=scale,
            input_layout="BSH",
            sparse_mode=_FIA_FULL_MASK,
            inner_precise=_FIA_HIGH_PRECISION,
            block_table=pages,
            block_size=page_size,
        )
        attention.copy_qsa_fia_output(result.reshape(size, h, d), selected, out[rows])


class LightningIndexerMetadata:
    """Request-level indexer inputs, shared by all layers in a batch."""

    def __init__(
        self,
        pages,
        lengths,
        visible,
        cu_q,
        profile,
        *,
        query_rows=None,
        short_blocks=None,
    ):
        """Allocate the page, length and mask buffers used to score this batch."""
        self.profile = profile
        self.cu_q = cu_q
        self.query_rows = query_rows
        self.short_blocks = short_blocks
        self.ranks = torch.arange(
            profile.block_topk, device=pages.device, dtype=torch.int32
        )
        self.weights = torch.full(
            (visible.numel(), profile.n_heads),
            profile.head_dim**-0.5,
            dtype=torch.float32,
            device=pages.device,
        )
        self.pages = torch.empty_like(pages, memory_format=torch.contiguous_format)
        self.blocks = torch.empty_like(lengths)
        self.residual = torch.empty_like(lengths)
        self.valid = torch.empty(
            (visible.numel(), profile.block_topk), dtype=torch.bool, device=pages.device
        )
        self.options = dict(
            cu_seqlens_q=self.cu_q,
            seqused_k=self.blocks,
            cmp_residual_k=self.residual,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=_INDEXER_RIGHT_ALIGNED_CAUSAL_MASK,
            cmp_ratio=profile.compress_ratio,
        )
        self.meta = None
        self.refresh(pages, lengths, visible)

    def refresh(self, pages, lengths, visible):
        """Split visible history into blocks and a tail (10 tokens = 2 blocks + 2 tokens)."""
        # A graph padding row may have no complete block. Score one safe key
        # on page zero and discard its result using the real visibility below.
        ratio = self.profile.compress_ratio
        self.pages.copy_(
            torch.where(lengths[:, None] >= ratio, pages, _PADDING_PAGE_ID)
        )
        self.blocks.copy_((lengths // ratio).clamp_min(_INDEXER_MIN_BLOCK_COUNT))
        self.residual.copy_(lengths % ratio)
        self.valid.copy_(self.ranks < (visible // ratio)[:, None])
        self.refresh_schedule(pages.size(0))

    def refresh_schedule(self, batch_size):
        """Update the indexer plan without replacing a graph-captured tensor."""
        if is_npu_arch35():
            meta = _qsa_ops().lightning_indexer_metadata(
                self.profile.n_heads,
                self.profile.kv_heads,
                self.profile.head_dim,
                self.profile.block_topk,
                batch_size=batch_size,
                **self.options,
            )
            if self.meta is None:
                self.meta = meta
            else:
                self.meta.copy_(meta)

    def select(self, q, cache):
        """Score the rows that need top-k and return block IDs in query order."""
        if self.query_rows is not None:
            q = q.index_select(0, self.query_rows)
        # The base package supplies IndexerV2 on CANN 9.2 arch22.
        op = getattr(_qsa_ops(), "lightning_indexer", lightning_indexer_v2)
        blocks, _ = op(
            q.contiguous(),
            cache,
            self.weights,
            self.profile.block_topk,
            block_table=self.pages,
            metadata=self.meta,
            **self.options,
        )
        blocks = torch.where(self.valid, blocks.squeeze(1), _INVALID_BLOCK_ID)
        if self.query_rows is not None:
            blocks = self.short_blocks.index_copy(0, self.query_rows, blocks)
        return blocks


def prepare_qsa_metadata(backend, indexer_metadata, batch, mode, spec_info):
    """Use one page table and one set of lengths to prepare both NPU operators."""
    config = backend.runner.model_config
    attn_tp_size = get_parallel().attn_tp_size
    heads = (
        config.get_num_attention_heads(attn_tp_size),
        config.get_num_kv_heads(attn_tp_size),
        config.head_dim,
    )
    profile = backend.qsa_profile
    page_size = indexer_metadata.token_to_kv_pool.page_size
    pages = (
        indexer_metadata.graph_compressed_page_table
        if indexer_metadata.is_cuda_graph
        else indexer_metadata.decode_page_table
    )
    if pages is None:
        pages, _ = compressed_decode_view(
            compressed_page_size=(
                indexer_metadata.token_to_kv_pool.qsa_compressed_page_size
            ),
            compress_ratio=indexer_metadata.compress_ratio,
            sequence_lengths=indexer_metadata.sequence_lengths,
            token_slot_table=indexer_metadata.token_slot_table,
        )
    # Two requests, A and B. Each pages row holds physical page IDs.
    #             Prefill (A:3, B:4)       Decode (A:1, B:1)    Verify (A:4, B:4)
    # pages       [[5, 9, 2],              [[5, 9, 2],          [[5, 9, 2],
    #              [8, 3, 7]]               [8, 3, 7]]           [5, 9, 2],
    #                                                            [5, 9, 2],
    #                                                            [5, 9, 2],
    #                                                            [8, 3, 7],
    #                                                            [8, 3, 7],
    #                                                            [8, 3, 7],
    #                                                            [8, 3, 7]]
    # token_to_batch_idx (one page-table row index per query):
    #             [0,0,0,1,1,1,1]          [0,1]                [0,1,2,3,4,5,6,7]
    # sequence_lengths
    #             [300,350]                [298,347]            [298,299,300,301,
    #                                                            347,348,349,350]
    page_table_already_per_query = (
        indexer_metadata.decode_logical_positions is not None
        or indexer_metadata.is_cuda_graph
    )
    use_per_query_page_table = (
        page_table_already_per_query
        # Grouped prefill needs both the new and total lengths per request.
        or batch.extend_seq_lens_cpu is None
        or indexer_metadata.prefill_sequence_lengths_cpu is None
        # DP padding can present a decode batch as extend.
        or (
            batch._original_forward_mode is not None
            and batch._original_forward_mode.is_decode()
        )
    )
    if page_table_already_per_query:
        visible = indexer_metadata.sequence_lengths
    else:
        pos = batch.positions[0] if batch.positions.ndim == 2 else batch.positions
        visible = pos[: indexer_metadata.token_to_batch_idx.numel()].int() + 1
    if use_per_query_page_table and not page_table_already_per_query:
        pages = pages.index_select(0, indexer_metadata.token_to_batch_idx.long())
        visible = torch.minimum(visible, indexer_metadata.get_seqlens_expanded())
    selection = NPUQSAIndexerMetadata(indexer_metadata.is_cuda_graph, mode, spec_info)
    attention_plan = NPUQSAAttentionMetadata(page_size, visible)
    if use_per_query_page_table:
        cu_q = torch.arange(
            visible.numel() + 1, device=visible.device, dtype=torch.int64
        )
        attention_plan.per_query_gbsa_metadata = GBSAMetadata(
            pages,
            cu_q,
            visible.clamp_min(_GBSA_MIN_KV_LENGTH),
            visible,
            heads,
            max_query=1,
            profile=profile,
            page_size=page_size,
        )
        if not (mode.is_decode() and backend._mtp_shared_sparse_indices is not None):
            # In a verify graph, one indexer page-table row serves the request's queries.
            if indexer_metadata.is_cuda_graph and mode.is_target_verify():
                selection.width = int(spec_info.draft_token_num)
            last = slice(selection.width - 1, None, selection.width)
            selection.indexer = LightningIndexerMetadata(
                pages[last],
                visible[last],
                visible,
                cu_q[:: selection.width].int(),
                profile,
            )
    else:
        sizes = batch.extend_seq_lens_cpu
        ends = list(accumulate(sizes, initial=0))
        selection.prepare_prefill(
            indexer_metadata, sizes, ends, pages, visible, profile
        )
        attention_plan.prepare_prefill(
            indexer_metadata, sizes, ends, pages, heads, profile
        )
    selection.fused_full_refresh = (
        _QSA_FULL_REFRESH_FUSED
        # Verify graphs allocate one indexer page table per request.
        and indexer_metadata.is_cuda_graph
        and mode.is_target_verify()
        and selection.indexer is not None
        # Enable the fused update only for the validated QSA layout.
        and profile.compress_ratio == 4
        and profile.block_topk == 512
        and is_npu_arch35()
    )
    # Only the fused verify path uses device lengths throughout. Extend
    # can stage lengths from the host and cannot be captured this way.
    if selection.fused_full_refresh and envs.SGLANG_NPU_QSA_VERIFY_METADATA_GRAPH.get():
        selection.verify_graph = _QSAMetadataGraph()
    if (
        # Only the per-step paged draft path shares selection across layers.
        indexer_metadata.is_cuda_graph
        and mode.is_decode()
        and backend._mtp_shared_sparse_indices is not None
        # The metadata kernels were validated on this backend.
        and envs.SGLANG_NPU_QSA_DRAFT_METADATA_GRAPH.get()
        and is_npu_arch35()
    ):
        selection.draft_graph = _QSAMetadataGraph()
    return selection, attention_plan


def _refresh_draft_schedule(metadata):
    metadata.npu_attention.per_query_gbsa_metadata.refresh_graph(
        metadata.indexer_metadata.sequence_lengths
    )
    metadata.indexer_metadata.npu_qsa.refresh_graph(metadata.indexer_metadata)


def refresh_draft_schedules(metadata, side_stream):
    """Rebuild per-step schedules after the paired page-table update."""
    if side_stream is None:
        for m in metadata:
            _refresh_draft_schedule(m)
        return

    # Each decode step builds a distinct GBSAMetadata. The steps share
    # sparse IDs read from draft extend, never the writable schedules.
    current = torch.npu.current_stream()
    side_stream.wait_stream(current)
    with torch.npu.stream(side_stream):
        for m in metadata[1::2]:
            _refresh_draft_schedule(m)
    for m in metadata[::2]:
        _refresh_draft_schedule(m)
    current.wait_stream(side_stream)


class _QSAMetadataGraph:
    """Capture device-only metadata updates for one set of graph outputs.

    The caller still installs the Python metadata objects on every step.
    Lengths and request IDs can be views into different runner buffers, so
    stage them at stable addresses. Page table contents remain live.
    """

    def __init__(self):
        self.signature = None
        self.table = None
        self.draft_side_stream = None
        self.graph = None
        self.warmups = 0

    def run(self, lengths, requests, table, update):
        signature = (
            lengths.shape,
            lengths.dtype,
            lengths.device,
            requests.shape,
            requests.dtype,
            requests.device,
        )
        # A replaced table invalidates the graph even if the batch shape matches.
        if self.signature != signature or self.table is not table:
            self.signature = signature
            self.table = table
            self.graph = None
            self.warmups = 0
            self.lengths = torch.empty_like(lengths)
            self.requests = torch.empty_like(requests)

        self.lengths.copy_(lengths)
        self.requests.copy_(requests)
        if self.warmups < 3:
            update(self.lengths, self.requests)
            self.warmups += 1
            return
        if self.graph is None:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, capture_error_mode="thread_local"):
                update(self.lengths, self.requests)
            self.graph = graph
        self.graph.replay()


class NPUQSAIndexerMetadata:
    """NPU inputs for writing index keys and selecting blocks."""

    def __init__(self, is_graph, mode, spec_info):
        # Multi-token verify relies on the pool sizing the ring for the whole verify window.
        # With the old 4-slot ring, writing token 104 overwrote key 100 before
        # keys 100..103 were pooled. Verifying 4 tokens now needs 8 slots per request.
        self.direct_ring_store = is_graph and (
            mode.is_decode()
            or (
                mode.is_target_verify()
                and spec_info.draft_token_num <= _MAX_TESTED_DIRECT_VERIFY_TOKENS
            )
        )
        self.fused_full_refresh = False
        self.verify_graph = None
        self.draft_graph = None
        self.indexer = None
        self.short_blocks = None
        self.width = 1

    def prepare_prefill(self, indexer_metadata, sizes, ends, pages, visible, profile):
        """Only score query rows with more visible blocks than top-k."""
        lengths = indexer_metadata.prefill_sequence_lengths_cpu
        scoring_rows, requests, scoring_sizes = [], [], []
        # Ranking starts when one more complete block is visible than we can keep.
        first_scored_length = (profile.block_topk + 1) * profile.compress_ratio
        for i, (size, length) in enumerate(zip(sizes, lengths)):
            count = min(size, max(0, length - first_scored_length + 1))
            if count:
                requests.append(i)
                scoring_sizes.append(count)
                scoring_rows.append(range(ends[i + 1] - count, ends[i + 1]))
        total = sum(scoring_sizes)
        if total < ends[-1]:
            ranks = torch.arange(
                profile.block_topk, device=pages.device, dtype=torch.int32
            )
            self.short_blocks = torch.where(
                ranks < (visible // profile.compress_ratio)[:, None],
                ranks,
                _INVALID_BLOCK_ID,
            )
        if total:
            rows = None
            if total < ends[-1]:
                rows = torch.cat(
                    [
                        torch.arange(span.start, span.stop, device=pages.device)
                        for span in scoring_rows
                    ]
                )
                visible = visible.index_select(0, rows)
            req = torch.tensor(requests, device=pages.device)
            cu_q = torch.tensor(
                list(accumulate(scoring_sizes, initial=0)),
                device=pages.device,
                dtype=torch.int32,
            )
            self.indexer = LightningIndexerMetadata(
                pages.index_select(0, req),
                indexer_metadata.sequence_lengths.index_select(0, req),
                visible,
                cu_q,
                profile,
                query_rows=rows,
                short_blocks=self.short_blocks,
            )

    def refresh_with_attention(self, indexer_metadata, paged):
        lengths = indexer_metadata.sequence_lengths
        if self.fused_full_refresh:
            last = slice(self.width - 1, None, self.width)
            _refresh_graph_fused(
                paged,
                self.indexer,
                indexer_metadata.graph_compressed_page_table[last],
                lengths,
                self.width,
            )
            return
        paged.refresh_graph(lengths)
        self.refresh_graph(indexer_metadata)

    def refresh_graph(self, indexer_metadata):
        """Refresh the indexer unless this draft step reuses its block IDs."""
        lengths = indexer_metadata.sequence_lengths
        if self.indexer is not None:
            last = slice(self.width - 1, None, self.width)
            self.indexer.refresh(
                indexer_metadata.graph_compressed_page_table[last],
                lengths[last],
                lengths,
            )

    @staticmethod
    def store_ring(pool, layer_id, slots, keys, positions):
        """Keep token keys and positions until their four-token block is complete."""
        from sgl_kernel_npu.operators.mem_cache import qsa_store_cache_rows

        from sglang.srt.layers.attention.qsa.metadata import build_rope_position_matrix

        key_cache = pool.get_qsa_key_state_buffer(layer_id).unsqueeze(1)
        rope_cache = pool.qsa_rope_position_buffer[:, None, None, :]
        qsa_store_cache_rows(key_cache, slots, keys)
        qsa_store_cache_rows(
            rope_cache, slots, build_rope_position_matrix(positions, keys.size(0))
        )

    def select(self, q, pool, layer_id):
        """Keep all blocks when they fit, or let the indexer choose up to 512."""
        if self.indexer is None:
            return self.short_blocks
        cache = pool.get_qsa_compressed_k_buffer(layer_id).view(
            -1,
            pool.qsa_compressed_page_size,
            pool.qsa_index_kv_heads,
            pool.qsa_index_head_dim,
        )
        return self.indexer.select(q, cache)


class NPUQSAAttentionMetadata:
    """FIA and GBSA inputs for attending to the selected blocks."""

    def __init__(self, page_size, visible):
        self.page_size = page_size
        self.visible = visible
        self.per_query_gbsa_metadata = None
        self.prefill = []

    def prepare_prefill(self, indexer_metadata, sizes, ends, pages, heads, profile):
        """Group long cached prefixes for GBSA and keep short prefixes on FIA."""
        lengths = indexer_metadata.prefill_sequence_lengths_cpu
        live = (i for i, size in enumerate(sizes) if size)
        # Single-request runs can opt into GBSA even for an empty prefix.
        # Otherwise keep the cached-prefix split used by the regular path.
        use_gbsa = envs.SGLANG_NPU_QSA_GBSA_PREFILL.get()
        for grouped, group in groupby(
            live,
            lambda i: (
                use_gbsa or lengths[i] - sizes[i] >= _GBSA_PREFILL_MIN_PREFIX_TOKENS
            ),
        ):
            group = list(group)
            if grouped:
                rows = slice(ends[group[0]], ends[group[-1] + 1])
                req = torch.tensor(group, device=pages.device)
                cu_q = torch.tensor(
                    list(accumulate((sizes[i] for i in group), initial=0)),
                    device=pages.device,
                    dtype=torch.int64,
                )
                plan = GBSAMetadata(
                    pages.index_select(0, req),
                    cu_q,
                    indexer_metadata.sequence_lengths.index_select(0, req),
                    self.visible[rows],
                    heads,
                    max(sizes[i] for i in group),
                    profile=profile,
                    page_size=self.page_size,
                )
                self.prefill.append((rows, None, None, plan))
            else:
                for i in group:
                    self.prefill.append(
                        (
                            slice(ends[i], ends[i + 1]),
                            pages[i : i + 1],
                            lengths[i],
                            None,
                        )
                    )

    def attend(self, q, k, v, blocks, scale):
        """Run each group's attention kernel and return results in query order."""
        k = k.view(-1, self.page_size, *k.shape[-2:])
        v = v.view(-1, self.page_size, *v.shape[-2:])
        if self.per_query_gbsa_metadata is not None:
            return self.per_query_gbsa_metadata.attend(q, k, v, blocks, scale)
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        for rows, pages, length, plan in self.prefill:
            if plan is None:
                _fia(
                    q[rows],
                    k,
                    v,
                    blocks[rows],
                    self.visible[rows],
                    pages,
                    length,
                    scale,
                    out[rows],
                )
            else:
                out[rows] = plan.attend(q[rows], k, v, blocks[rows], scale)
        return out


class DraftBlockIndices(QSAMTPSharedSparseIndices):
    """Reuse the captured block IDs during draft decode. GBSA reads the partial tail."""

    def __init__(
        self, *, layer_ids, num_requests, tail_width, device, token_topk, compress_ratio
    ):
        """Cache row for one request, e.g. token_topk=2051 and tail_width=4:

            Token cache: [2051 saved token positions | 4 slots for new draft tokens]
            Block cache: [ 512 saved block IDs       | 0 extra slots]

        A newly completed block goes on the left. If the last block has only
        3 of its 4 tokens, GBSA includes those 3 automatically (see
        residual_block_mode=1 in the GBSA API docs).
        """
        super().__init__(
            layer_ids=layer_ids,
            num_requests=num_requests,
            token_topk=token_topk // compress_ratio,
            tail_width=0,
            device=device,
        )
        self.indices.fill_(_INVALID_BLOCK_ID)
        self.compress_ratio = compress_ratio
        self.max_new_blocks = (tail_width + compress_ratio - 1) // compress_ratio

    def lookup(self, req_pool_indices, current_positions, layer_id):
        """Reuse saved blocks and add any completed by the latest draft tokens."""
        slot = self.layer_slots[int(layer_id)]
        rows = req_pool_indices.long()
        blocks = self.indices[slot, rows]
        first = self.captured_len[slot, rows] // self.compress_ratio
        end = (current_positions + 1) // self.compress_ratio
        for offset in range(self.max_new_blocks):
            block = first + offset
            # argmin picks an empty slot (-1) first, then the oldest block (lowest ID).
            dst = blocks.argmin(dim=1, keepdim=True)
            blocks.scatter_(
                1,
                dst,
                torch.where(
                    (block < end)[:, None], block[:, None], blocks.gather(1, dst)
                ),
            )
        return blocks
