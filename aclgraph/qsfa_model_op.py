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
    from qsfa_group_wide import _run_quant_mode2
    from qsfa_uniform_partition import model_offsets

    batch, span = _layout(q, kv, indices, table, kv_lengths)
    with model_offsets(batch, span, q.device) as offsets:
        y, _ = _run_quant_mode2(q, kv, indices, table, offsets, None, kv_lengths,
                                None, None, scale, 3, False, True,
                                context_policy=batch >= 12 and table.shape[1] >= 1536)
    return y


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
