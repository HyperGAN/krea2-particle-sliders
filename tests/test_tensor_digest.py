"""Keep frozen identities and old RAW digests exact, including buffers."""
import hashlib
from types import SimpleNamespace

import pytest
import torch

from krea2.cuda_train import CudaUNI
from krea2.paired import transformer_digest
from krea2.tensor_digest import update_tensor


def legacy_bytes(value):
    return value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16, torch.int64, torch.bool])
def test_exact_bytes_for_noncontiguous_scalar_and_empty(dtype):
    values = torch.arange(12).reshape(3, 4).to(dtype)
    expected = hashlib.sha256()
    observed = hashlib.sha256()
    for value in (values.t(), values[:, 2], values[0, 1], values[:0]):
        expected.update(legacy_bytes(value))
        update_tensor(observed, value)
    assert observed.hexdigest() == expected.hexdigest()


def test_preexisting_hash_protocol_and_content_changes():
    model = torch.nn.Linear(6, 4, dtype=torch.bfloat16)
    model.register_buffer("ranges", torch.arange(12).reshape(2, 6).t())
    vae = torch.nn.Linear(3, 2)
    expected = hashlib.sha256()
    for name, value in model.state_dict().items():
        expected.update(f"{name}:{tuple(value.shape)}:{value.dtype}".encode())
        expected.update(legacy_bytes(value))
    assert transformer_digest(model) == CudaUNI.module_identity(model) == expected.hexdigest()
    full = hashlib.sha256()
    for prefix, module in (("transformer", model), ("vae", vae)):
        for name, value in module.state_dict().items():
            full.update(f"{prefix}.{name}:{tuple(value.shape)}:{value.dtype}".encode())
            full.update(legacy_bytes(value))
    target = SimpleNamespace(model=model, pipe=SimpleNamespace(vae=vae))
    assert CudaUNI.frozen_identity(target) == full.hexdigest()
    model.ranges[0, 0] += 1
    assert transformer_digest(model) != expected.hexdigest()
    assert CudaUNI.frozen_identity(target) != full.hexdigest()
