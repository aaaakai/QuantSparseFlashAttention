"""Run one fixed-shape model in eager mode or capture it with npugraph_ex."""
import argparse

import torch
import torch_npu  # registers the NPU backend

from common import PERF_SCALE, model_inputs
from qsfa_model_op import QSFAModelAttention, model_graph_backend


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph', action='store_true')
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    _, data = model_inputs(1, 6, 1024, 'npu:0')
    q, kv, ids, table, _, _, lengths, *_ = data
    inputs = (q, kv, ids, table, lengths)
    model = QSFAModelAttention(scale=PERF_SCALE).eval()
    output = model(*inputs)
    torch.npu.synchronize()
    if args.graph:
        compiled = torch.compile(model, backend=model_graph_backend(), fullgraph=True, dynamic=False)
        assert torch.equal(compiled(*inputs), output)
        q.neg_()
        assert torch.equal(compiled(*inputs), model(*inputs))
    print(f'{tuple(output.shape)} {output.dtype} on {output.device}')


if __name__ == '__main__':
    main()
