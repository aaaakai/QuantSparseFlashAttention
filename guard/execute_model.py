"""Feed the saved QSFA BF16 output, FP64 golden, and BF16 pytest reference to ATK."""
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
            return [torch.from_numpy(tensors['pytest_default']).to(torch.bfloat16)]
