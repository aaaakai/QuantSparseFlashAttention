"""Parametrize the upstream compute_cpu/check_result method over the QSFA model guard."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from accuracy import configure_device
from model_rows import capture
from pytest_reference import ROOT, pytest_outputs
import result_compare_method

MANIFEST = Path(os.environ.get('QSFA_MODEL_MANIFEST', Path(__file__).with_name('model_96.json')))
CHECK_SHA256 = '3cfc42ce1529b2be035825fef3790ccba431c7ba2f75bb0e859f5205ee994536'


@pytest.fixture(scope='module', autouse=True)
def device():
    path = Path(result_compare_method.__file__).resolve()
    assert path == (ROOT / 'result_compare_method.py').resolve()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == CHECK_SHA256
    configure_device('npu:0')
    torch.set_num_threads(2)
    return dict(visible_devices=os.environ.get('ASCEND_RT_VISIBLE_DEVICES'))


def compare(expected, actual):
    assert expected.shape == actual.shape
    assert expected.dtype == torch.float32 and actual.dtype == torch.bfloat16
    assert torch.isfinite(expected).all() and torch.isfinite(actual).all()
    with contextlib.redirect_stdout(io.StringIO()):
        status, percent = result_compare_method.check_result(expected, actual)
    # Retrieve counts for the report. The verdict above comes directly from upstream.
    x = actual.float().numpy()
    close = np.isclose(x, expected.numpy(), rtol=0.0078125, atol=0.0001)
    matched = int(close.sum())
    assert abs(percent - 100 * matched / close.size) < 1e-10
    return dict(status=status, matched_percent=percent, matched_elements=matched,
                elements=close.size, output_sha256=hashlib.sha256(x.tobytes()).hexdigest())


def write_result(result):
    folder = os.getenv('QSFA_PYTEST_EVIDENCE')
    if folder:
        path = Path(folder) / f"{result['id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as out:
            json.dump(result, out, allow_nan=False)


CASES = json.loads(MANIFEST.read_bytes())


@pytest.mark.parametrize('case', CASES, ids=[c['strategy']['case_spec']['uuid'] for c in CASES])
@torch.inference_mode()
def test_model_attention(case, device):
    spec = case['strategy']['case_spec']
    q, records, qsfa, trace, ascendc = capture(spec)
    expected = pytest_outputs(q, records, 771001 + case['id'], spec['softmax_scale'])['default']
    result = dict(**device, id=case['id'], uuid=spec['uuid'], B=spec['B'], S1=spec['S1'], S2=spec['S2'],
                  rows=spec['rows'], live_counts=[len(r) for r in records], dispatch=trace,
                  qsfa=compare(expected, qsfa), ascendc=compare(expected, ascendc),
                  golden_sha256=hashlib.sha256(expected.numpy().tobytes()).hexdigest())
    write_result(result)
    for name in ('ascendc', 'qsfa'):
        detail = result[name]
        assert detail['status'] == 'Pass', f"{name}: {detail['matched_percent']:.6f}% matched"
