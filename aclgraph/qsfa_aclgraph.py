"""Capture one quant_mode=2 QSFA specialization on the torch_npu current device."""
import torch
import torch_npu

import qsfa


class QSFAGraph:
    """Keep inputs alive and replay into the same output buffers on the calling stream.

    Use one instance per query partition, tensor layout, and operator configuration.
    Write new Q, KV, sparse indices, page table and KV lengths in place before replay.
    Consume the returned buffers before the next replay, or clone a retained result.
    """

    @torch.no_grad()
    def __init__(self, q, *, cu_seqlens_q=None, seqused_q=None, **kwargs):
        if q.device.type != "npu":
            raise ValueError("QSFA capture requires an NPU query tensor")
        if kwargs.pop("quant_mode", 2) != 2:
            raise ValueError("This entry captures quant_mode=2")
        if cu_seqlens_q is None and seqused_q is None:
            raise ValueError("Pass cu_seqlens_q or seqused_q for the fixed query partition")
        self.q = q
        with torch.npu.device(q.device):
            # The dispatch derives host q_span from these offsets. Keep a private
            # snapshot and warm the same tensor identity immediately before capture.
            if cu_seqlens_q is not None:
                offsets = cu_seqlens_q.detach().clone().contiguous()
            else:
                if seqused_q.device != q.device or seqused_q.dtype != torch.int32 or seqused_q.ndim != 1:
                    raise ValueError("seqused_q must be a 1-D int32 tensor on the query device")
                offsets = torch.cat((seqused_q.new_zeros(1), seqused_q.cumsum(0, dtype=torch.int32)))
            if isinstance(kwargs.get("softmax_scale"), torch.Tensor):
                kwargs["softmax_scale"] = float(kwargs["softmax_scale"])
            self._kwargs = dict(kwargs, cu_seqlens_q=offsets, seqused_q=seqused_q)
            caller = torch.npu.current_stream()
            self._capture_stream = torch.npu.Stream(device=q.device)
            self._capture_stream.wait_stream(caller)
            with torch.npu.stream(self._capture_stream):
                for _ in range(2):
                    qsfa.run(q, 2, **self._kwargs)
            self._capture_stream.synchronize()
            self.graph = torch.npu.NPUGraph()
            with torch.npu.graph(self.graph, stream=self._capture_stream):
                self._outputs = qsfa.run(q, 2, **self._kwargs)
            caller.wait_stream(self._capture_stream)

    def replay(self):
        """Enqueue a replay and return (attention_output, softmax_lse)."""
        with torch.npu.device(self.q.device):
            self.graph.replay()
        return self._outputs
