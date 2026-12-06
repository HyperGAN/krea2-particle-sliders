"""Krea's native Q/K/V/O attachment and portable RAW cycle28 artifact."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import math

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn

from particle_sliders.routed_mixer import Mixer
from .defaults import MODEL_ID

FORMAT = 'krea2-anima-2b-v2-raw-v1'
CHECKPOINT_SCHEMA = 'krea2-gan-adapter-paired-v1'
LEGACY = 'legacy-peft'
PROJECTIONS = ('to_q', 'to_k', 'to_v', 'to_out.0')


def resolve_raw(path):
    path = Path(path)
    if path.is_dir() and (path / 'adapter_identity.json').exists():
        from .checkpoints import verified_checkpoint
        identity = verified_checkpoint(path)
        if identity['schema'] == CHECKPOINT_SCHEMA:
            return path / identity['native_weights']
        return None
    if path.is_file():
        with safe_open(str(path), framework='pt', device='cpu') as f:
            if (f.metadata() or {}).get('format') == FORMAT:
                return path
    return None


def artifact_profile(path):
    return 'anima-2b-v2' if resolve_raw(path) is not None else LEGACY


def transformer_digest(transformer):
    """Hash frozen weights in their native dtype, one tensor at a time."""
    h = hashlib.sha256()
    for name, value in transformer.state_dict().items():
        h.update(f'{name}:{tuple(value.shape)}:{value.dtype}'.encode())
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class KreaBranches(nn.Module):
    def __init__(self, transformer):
        super().__init__()
        from particle_sliders import anima_v2 as recipe
        groups = {name: layer for name, layer in transformer.named_modules()
                  if hasattr(layer, 'to_q') and hasattr(layer, 'to_k')}
        if not groups:
            raise ValueError('Krea native attention projections missing')
        self.scale = 1.
        self.names = []
        self.branches = nn.ModuleList()
        for name, layer in groups.items():
            for suffix in PROJECTIONS:
                projection = layer.get_submodule(suffix)
                if not isinstance(projection, nn.Linear):
                    raise ValueError(f'Expected native linear at {name}.{suffix}')
                self.names.append(f'{name}.{suffix}')
                self.branches.append(recipe.Cycle28Branch(projection.in_features, projection.out_features))
        self.particles = recipe.shared_particles()
        self.to(device=next(transformer.parameters()).device, dtype=torch.float32)

    @contextmanager
    def scaled(self, value):
        before = self.scale
        with self._attachment.scaled(value):
            self.scale = float(value)
            try:
                yield
            finally:
                self.scale = before


def load_raw(transformer, path):
    """Read and validate all portable weights before attaching hooks to a model."""
    from particle_sliders import anima_v2 as recipe
    with safe_open(str(path), framework='pt', device='cpu') as f:
        meta = f.metadata() or {}
        if (meta.get('format') != FORMAT or meta.get('model') != MODEL_ID
                or json.loads(meta['geometry']) != recipe.geometry()
                or meta.get('transformer_sha256') != transformer_digest(transformer)):
            raise ValueError('Krea RAW base or cycle28 geometry differs')
        with torch.random.fork_rng(devices=[]):
            route = KreaBranches(transformer)
        if json.loads(meta['targets']) != route.names:
            raise ValueError('Krea RAW target layout differs')
        expected = route.state_dict()
        if set(f.keys()) != set(expected):
            raise ValueError('Krea RAW branch or shared bank missing or unexpected')
        for name, value in expected.items():
            tensor = f.get_tensor(name)
            if tensor.shape != value.shape or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                raise ValueError(f'Invalid Krea RAW tensor {name}')
            value.copy_(tensor)
    return route


class Attachment:
    """The frozen transformer owns hooks only. FULL and RAW contain trainables only."""
    def __init__(self, transformer, route):
        if hasattr(transformer, '_krea_cycle28'):
            raise ValueError('Krea already has a cycle28 attachment')
        self.route = route
        self.mixer = Mixer(transformer)
        self.mixer.add('slider', route)
        transformer._krea_cycle28 = self
        route._attachment = self

    @contextmanager
    def scaled(self, scale):
        if not math.isfinite(scale):
            raise ValueError('Krea scale must be finite')
        with self.mixer.scales({'slider': float(scale)}):
            yield

    def close(self):
        self.mixer.close()
        del self.mixer.transformer._krea_cycle28
        del self.route._attachment


def save_raw(attachment, path, base_digest):
    from particle_sliders import anima_v2 as recipe
    route = attachment.route
    meta = dict(format=FORMAT, model=MODEL_ID, geometry=json.dumps(recipe.geometry(), sort_keys=True),
                targets=json.dumps(route.names), transformer_sha256=base_digest)
    save_file({k: v.detach().cpu().contiguous() for k, v in route.state_dict().items()}, str(path), metadata=meta)
