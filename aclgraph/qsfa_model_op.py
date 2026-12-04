"""Functional PyTorch entry for uniform, packed, causal QSFA model inputs."""
import torch

_lib = torch.library.Library('qsfa', 'FRAGMENT')
_lib.define('model_attention(Tensor q, Tensor kv, Tensor indices, Tensor table, '
            'Tensor kv_lengths, float scale) -> Tensor')


def _layout(q, kv, indices, table, kv_lengths):
    if q.ndim != 3 or q.dtype != torch.bfloat16 or q.shape[1:] != (64, 576):
        raise ValueError('expected BF16 q[T,64,576]')
    if kv.ndim != 4 or kv.shape[1:] != (128, 1, 656) or kv.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise ValueError('expected packed uint8/FP8 kv[P,128,1,656]')
    if table.ndim != 2 or table.dtype != torch.int32 or min(table.shape) < 1:
        raise ValueError('expected nonempty int32 table[B,pages]')
    rows, batch = q.shape[0], table.shape[0]
    if rows == 0 or rows % batch or kv_lengths.shape != (batch,) or kv_lengths.dtype != torch.int32:
        raise ValueError('expected positive uniform T/B and int32 kv_lengths[B]')
    if indices.dtype != torch.int32 or indices.shape not in ((rows, 2048), (rows, 1, 2048)):
        raise ValueError('expected int32 indices[T,2048] or [T,1,2048]')
    if not all(t.is_contiguous() and t.device == q.device for t in (q, kv, indices, table, kv_lengths)):
        raise ValueError('inputs must be contiguous and on the same device')
    return batch, rows // batch


@torch.library.impl(_lib, 'model_attention', 'Meta')
def _meta(q, kv, indices, table, kv_lengths, scale):
    _layout(q, kv, indices, table, kv_lengths)
    return q.new_empty((q.shape[0], 64, 512))


@torch.library.impl(_lib, 'model_attention', 'PrivateUse1')
def _npu(q, kv, indices, table, kv_lengths, scale):
    import qsfa
    from qsfa_uniform_partition import model_offsets

    batch, span = _layout(q, kv, indices, table, kv_lengths)

    pages = table.shape[1]
    if (span == 6 and 1 <= batch <= 20 and 0 < kv.shape[0] < (1 << 32) // 128
            and ((pages == 8 and batch <= 5) or 1536 < pages <= 8192)):
        from qsfa_decode_launch import decode
        return decode(q, kv, indices, table, kv_lengths, scale)

    # Select only from static tensor metadata so page remapping remains live on graph replay.
    max_regular_rows = 1 + (2**31 - 1) // (64 * 576)
    use_decoded_pool = (
        span in (4096, 8192) and max_regular_rows < q.shape[0] <= 20 * span
        and table.shape[1] == 80
        and 0 < kv.shape[0] <= batch * table.shape[1]
    )
    if use_decoded_pool:
        from long_attention import run as run_decoded

        with model_offsets(batch, span, q.device) as cu:
            y, _ = run_decoded(q, 2, ori_kv=kv, ori_sparse_indices=indices, ori_block_table=table,
                               cu_seqlens_q=cu, seqused_ori_kv=kv_lengths, softmax_scale=scale,
                               ori_mask_mode=3, layout_q='TND', layout_kv='PA_BBND',
                               packed_causal_topk=True, sinks=None, return_softmax_lse=False)
        return y

    # Limit the direct-output paths to the long prefill grid measured on 950DT.
    tiled_output = (span in (4096, 8192) and batch <= 20 and q.shape[0] > max_regular_rows
                    and (800 <= pages <= 1024 or (batch == 20 and 1024 < pages <= 1536)))
    wide_output = span == 8192 and 8 <= batch <= 20 and pages == 8192
    # At large batch the long sparse stream benefits from admitting selected
    # physical rows to L2. The pair gather computes signed int32 row deltas.
    wide_admission = (batch == 20 and span in (4096, 8192) and 1536 < pages <= 8192
                      and kv.shape[0] * 128 < (1 << 30))
    if tiled_output or wide_output or wide_admission:
        if tiled_output:
            from qsfa_tile_attention import _run_quant_mode2 as run_chunk
            chunk_batch = max_regular_rows // span
        else:
            from qsfa_group_wide import _run_quant_mode2 as run_chunk
            chunk_batch = 1 if span == 8192 else batch
        output = q.new_empty((q.shape[0], 64, 512))
        for first in range(0, batch, chunk_batch):
            last = min(first + chunk_batch, batch)
            rows = slice(first * span, last * span)
            with model_offsets(last - first, span, q.device) as offsets:
                run_chunk(q[rows], kv, indices[rows], table[first:last], offsets, None, kv_lengths[first:last],
                          None, None, scale, 3, False, True, destination=output[rows],
                          context_policy=tiled_output or wide_admission)
        return output

    use_row_chunks = (
        batch > 1
        and span in (4096, 8192)
        and 64 <= table.shape[1] <= 1024
        and batch * span > max_regular_rows
    )
    if not use_row_chunks:
        with model_offsets(batch, span, q.device) as cu:
            y, _ = qsfa.run(q, 2, ori_kv=kv, ori_sparse_indices=indices, ori_block_table=table,
                            cu_seqlens_q=cu, seqused_ori_kv=kv_lengths, softmax_scale=scale,
                            ori_mask_mode=3, layout_q='TND', layout_kv='PA_BBND',
                            packed_causal_topk=True, sinks=None, return_softmax_lse=False)
        return y

    chunk_batch = max(1, max_regular_rows // span)
    pieces = []
    for first in range(0, batch, chunk_batch):
        last = min(batch, first + chunk_batch)
        row_first, row_last = first * span, last * span
        with model_offsets(last - first, span, q.device) as cu:
            y, _ = qsfa.run(q[row_first:row_last], 2, ori_kv=kv,
                            ori_sparse_indices=indices[row_first:row_last],
                            ori_block_table=table[first:last], cu_seqlens_q=cu,
                            seqused_ori_kv=kv_lengths[first:last], softmax_scale=scale,
                            ori_mask_mode=3, layout_q='TND', layout_kv='PA_BBND',
                            packed_causal_topk=True, sinks=None,
                            return_softmax_lse=False)
        pieces.append(y)
    return torch.cat(pieces, dim=0)


class QSFAModelAttention(torch.nn.Module):
    def __init__(self, scale=576 ** -0.5):
        super().__init__()
        self.scale = float(scale)

    def forward(self, q, kv, indices, table, kv_lengths):
        return torch.ops.qsfa.model_attention.default(q, kv, indices, table, kv_lengths, self.scale)


def model_graph_backend():
    """npugraph_ex for inference in fixed input buffers (no second full KV allocation)."""
    import npugraph_ex

    config = npugraph_ex.CompilerConfig()
    config.clone_input = False
    return npugraph_ex.get_npu_backend(compiler_config=config)
