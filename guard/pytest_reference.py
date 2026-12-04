"""Use the unmodified server pytest compute_cpu on order-preserving row projections."""

import contextlib
import hashlib
import io
import os
from pathlib import Path
import sys
import torch

ROOT = Path(
    os.environ.get(
        "QSFA_PYTEST_DIR",
        Path(__file__).resolve().parent / "pytest_source",
    )
)
SOURCE = ROOT / "kv_quant_sparse_flash_attention_v2_golden.py"
EXPECTED = "b1a169730813570ad16d152dc545cc40150a7705477d0768ca53930cd3869a0b"
sys.path.insert(0, str(ROOT))
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != EXPECTED:
    raise RuntimeError(f"pytest golden source has changed: {SOURCE}")
import kv_quant_sparse_flash_attention_v2_golden as ref


def pack_rows(queries, records, seed):
    lengths = [len(keys) for keys in records]
    n = len(lengths)
    pages = max(1, (max(lengths) + 127) // 128)
    packed = torch.zeros(n, pages * 128, 1, 656, dtype=torch.uint8)
    orders = []
    gen = torch.Generator().manual_seed(seed)
    for b, (keys, count) in enumerate(zip(records, lengths)):
        # compute_cpu chooses a new sparse order. Use its inverse when filling logical KV.
        if count:
            order = torch.cat(
                [
                    torch.randperm(count - 1, generator=gen, dtype=torch.int32),
                    torch.tensor([count - 1], dtype=torch.int32),
                ]
            ).long()
            packed[b, order, 0] = keys
        else:
            order = torch.empty(0, dtype=torch.long)
        orders.append(order)
    k = packed[..., :512].contiguous().view(torch.float8_e4m3fn)
    rope = packed[..., 512:640].contiguous().view(torch.bfloat16)
    scales = packed[..., 640:].contiguous().view(torch.float32)
    inputs = dict(
        query=queries[..., :512].contiguous(),
        query_rope=queries[..., 512:].contiguous(),
        key=k,
        value=k,
        key_rope=rope,
        dequant_scale=scales,
        v_dequant_scale=scales,
        sparse_indices=torch.zeros(n, 1, 2048, dtype=torch.int32),
        block_table=torch.zeros(n, pages, dtype=torch.int32),
        sinks=None,
    )
    shapes = {k: list(t.shape) for k, t in inputs.items() if torch.is_tensor(t)}
    shapes.update(
        query_cache=[n, 64, 576],
        key_cache=[n * pages, 128, 1, 656],
        value_cache=[n * pages, 128, 1, 656],
    )
    dtypes = dict(
        query="bf16",
        query_rope="bf16",
        key="float8_e4m3fn",
        value="float8_e4m3fn",
        key_rope="bf16",
        dequant_scale="fp32",
        sparse_indices="int32",
        block_table="int32",
        query_cache="bf16",
        key_cache="float8_e4m3fn",
        value_cache="float8_e4m3fn",
    )
    params = dict(
        actualseqlengths=list(range(1, n + 1)),
        actualseqlengthskv=lengths,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparsemode=3,
        sparse_blocksize=1,
        shape_input=shapes,
        dtype_input=dtypes,
        dtype_output=["bf16"],
    )
    return inputs, params, orders


def pytest_outputs(queries, records, seed, scale, *, include_no_sink=False):
    inputs, params, orders = pack_rows(queries, records, seed)
    params["scalevalue"] = scale
    outputs = {}
    modes = [("default", None)]
    if include_no_sink:
        modes.append(("minus_infinity", torch.full((64,), -torch.inf)))
    for name, sink in modes:
        with (
            torch.random.fork_rng(devices=[]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            torch.random.default_generator.manual_seed(seed)
            out, emitted, _ = ref.compute_cpu(dict(inputs, sinks=sink), params.copy())
        if out is None or not torch.equal(emitted["query_cache"], queries):
            raise RuntimeError("pytest compute_cpu or Q round-trip failed")
        cache = emitted["key_cache"].view(torch.uint8)
        for b, order in enumerate(orders):
            ids = emitted["sparse_indices"][b, 0].long()
            if not (
                torch.equal(ids[: len(order)], order)
                and bool((ids[len(order) :] == -1).all())
            ):
                raise RuntimeError("pytest consumed different sparse slots")
            pages = emitted["block_table"][b, order // 128].long()
            if not torch.equal(cache[pages, order % 128, 0], records[b]):
                raise RuntimeError("pytest consumed different KV records")
        outputs[name] = out[0].clone()
    return outputs
