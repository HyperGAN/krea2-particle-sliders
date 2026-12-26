"""Krea's native Q/K/V/O attachment and portable RAW paired artifacts.

Fresh jobs train the joint2 winner (``particle-joint2-r16-v1``): shared-net
rank-16 branches with one shared width-384 mixing net and the 256x4 bank.
Archived ``anima-2b-v2`` (cycle28) RAWs keep their own format and still load.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import math
import re

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn

from particle_sliders.paired_profiles import paired_profile
from particle_sliders.routed_mixer import Mixer
from .defaults import MODEL_ID
from .tensor_digest import update_tensor

JOINT2 = 'particle-joint2-r16-v1'
CYCLE28 = 'anima-2b-v2'
PROFILE = JOINT2  # fresh default
PAIRED_PROFILES = (JOINT2, CYCLE28)
FORMATS = {JOINT2: 'krea2-joint2-r16-v1-raw-v1', CYCLE28: 'krea2-anima-2b-v2-raw-v1'}
PROFILE_OF_FORMAT = {value: key for key, value in FORMATS.items()}
FORMAT = FORMATS[PROFILE]
CHECKPOINT_SCHEMA = 'krea2-gan-adapter-paired-v1'
LEGACY = 'legacy-peft'
PROJECTIONS = ('to_q', 'to_k', 'to_v', 'to_out.0')


def recipe_for(profile):
    """The core module of a paired profile: joint2 for fresh runs, anima_v2 for archived RAWs."""
    return paired_profile(profile).module


def raw_profile(path):
    with safe_open(str(path), framework='pt', device='cpu') as f:
        return PROFILE_OF_FORMAT.get((f.metadata() or {}).get('format'))


def resolve_raw(path):
    path = Path(path)
    if path.is_dir() and (path / 'adapter_identity.json').exists():
        from .checkpoints import verified_checkpoint
        identity = verified_checkpoint(path)
        if identity['schema'] == CHECKPOINT_SCHEMA:
            return path / identity['native_weights']
        return None
    if path.is_file() and raw_profile(path) is not None:
        return path
    return None


def artifact_profile(path):
    raw = resolve_raw(path)
    return LEGACY if raw is None else raw_profile(raw)


def transformer_digest(transformer):
    """Hash frozen weights in their native dtype, one tensor at a time."""
    h = hashlib.sha256()
    for name, value in transformer.state_dict().items():
        h.update(f'{name}:{tuple(value.shape)}:{value.dtype}'.encode())
        update_tensor(h, value)
    return h.hexdigest()


class KreaBranches(nn.Module):
    def __init__(self, transformer, profile=PROFILE):
        super().__init__()
        stamp = paired_profile(profile)
        self.profile, net = profile, None
        if stamp.shared_net:
            # One shared width-384 mixing net, registered and saved once here.
            self.net = net = stamp.module.shared_net()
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
                self.branches.append(stamp.new_branch(projection.in_features, projection.out_features, net))
        self.particles = stamp.module.shared_particles()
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
    with safe_open(str(path), framework='pt', device='cpu') as f:
        meta = f.metadata() or {}
        profile = PROFILE_OF_FORMAT.get(meta.get('format'))
        if (profile is None or meta.get('model') != MODEL_ID
                or not paired_profile(profile).matches_raw_geometry(json.loads(meta['geometry']),
                                                                    pg_version=meta.get('pg_version', ...))
                or meta.get('transformer_sha256') != transformer_digest(transformer)):
            raise ValueError('Krea RAW base or paired geometry differs')
        with torch.random.fork_rng(devices=[]):
            route = KreaBranches(transformer, profile)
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


def load_teacher(transformer, path, *, expected_sha256):
    """Require the exact exported Joint2 parent before capturing LoRA targets."""
    from particle_sliders.export_v2 import verify_receipt
    raw = resolve_raw(path)
    if raw is None or raw_profile(raw) != JOINT2:
        raise ValueError('Krea2 distillation requires a Joint2 teacher')
    proof = verify_receipt(raw)
    if proof['sha256'] != expected_sha256:
        raise ValueError('Krea2 distillation teacher checksum differs')
    step, digest = proof.get('completed_steps'), proof.get('checkpoint_sha256')
    if (type(step) is not int or step < 1 or not isinstance(digest, str)
            or re.fullmatch(r'[0-9a-f]{64}', digest) is None):
        raise ValueError('Krea2 distillation requires a fitted checkpoint receipt')
    return load_raw(transformer, raw)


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
    route = attachment.route
    recipe = recipe_for(route.profile)
    meta = dict(format=FORMATS[route.profile], model=MODEL_ID, geometry=json.dumps(recipe.geometry(), sort_keys=True),
                targets=json.dumps(route.names), transformer_sha256=base_digest)
    save_file({k: v.detach().cpu().contiguous() for k, v in route.state_dict().items()}, str(path), metadata=meta)
