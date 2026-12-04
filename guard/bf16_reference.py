"""BF16 reference used by the packed mode-2 model guard."""
import torch

PEER_NAMES = {"pytest": "upstream pytest online softmax over 128 KV tokens, rounded to BF16"}


def stored_mode(case):
    return case.get("low_reference", {"mode": "pytest"})["mode"]


def pytest_bf16(output):
    if output.device.type != "cpu" or output.dtype != torch.float32:
        raise TypeError("expected the upstream CPU FP32 attention output")
    return output.bfloat16()
