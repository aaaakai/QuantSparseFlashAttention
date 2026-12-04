"""Feed the saved QSFA BF16 output, FP64 golden, and selected BF16 reference to ATK."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi


@register('qsfa_model_pytest')
class ModelGuard(BaseApi):
    def __call__(self, input_data, with_output=False):
        case = self.task_result.case_config
        case_id = int(case.inputs[0].range_values[0])
        capture = Path(os.environ['QSFA_MODEL_CAPTURES']) / str(case_id) / 'outputs.npz'
        with np.load(capture) as tensors:
            if str(self.device).split(':')[0] == 'npu':
                # Captures store BF16 device values losslessly in an FP32 NumPy array.
                return [torch.from_numpy(tensors['qsfa']).to(torch.bfloat16)]
            if self.task_result.is_benchmark_task:
                golden = torch.from_numpy(tensors['golden'])
                if golden.dtype != torch.float64:
                    raise TypeError(f'expected an FP64 golden in {capture}, got {golden.dtype}')
                return [golden]
            metadata = json.loads(capture.with_name('case.json').read_text())
            if 'low_reference' in metadata or 'low_mode' in tensors or 'low_bf16' in tensors:
                if (tensors['low_mode'].item(), metadata['low_reference']['mode']) != ('pytest', 'pytest'):
                    raise ValueError(f'mismatched BF16 peer in {capture}')
                return [torch.from_numpy(tensors['low_bf16']).to(torch.bfloat16)]
            # Historical captures only stored the upstream FP32 tensor.
            return [torch.from_numpy(tensors['pytest_default']).to(torch.bfloat16)]
