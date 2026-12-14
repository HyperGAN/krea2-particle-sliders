"""Hash the exact native storage bytes of one logical tensor at a time."""

import torch


def update_tensor(checksum, value):
    """Preserve contiguous row-major order without a second Python bytes copy."""
    data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    checksum.update(memoryview(data.numpy()))
