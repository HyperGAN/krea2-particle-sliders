"""Krea2 product binding; shared particle-sliders owns the entire GAN update.

Frozen native trajectory targets remain on CPU. Only selected latent/context rows
move to the staged model. Fresh runs use the shared cycle28 bank and native target/neutral pairs.
"""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math

import torch

from particle_sliders.engine import ConditionalParticleGAN, PG_SOURCE_PROFILE, validate_engine_domain
from krea2.formulation import KREA_PRESET
from particle_sliders.backends import PreparedResponse, ResponseRow
from krea2.checkpoints import file_digest
from krea2.image_bindings import (
    ImageResponseAdapter, image_condition_features, image_lora_parameters,
)
from particle_sliders.field_critic import FieldCritic


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def tensor_identity(value):
    tensor = value.detach().cpu().contiguous()
    return dict(shape=list(tensor.shape), dtype=str(tensor.dtype),
                sha256=hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())


def single_image_field(native_field):
    """Expose the native Krea image lattice to the stock 2D ParticleGAN penalty."""
    if native_field.ndim != 5 or native_field.shape[2] != 1:
        raise ValueError('Krea paired velocity must be one native frame [B,C,1,H,W]')
    return native_field.squeeze(2)


class Krea2Rows:
    """Frozen cached positive velocity on native Krea spatial fields.

    Balanced row sampling contains exactly four edited rows per preservation
    row over a full cycle. Historical MSE hold_weight is not an optimized term.
    Critic context uses shared full native conditioning projections, never IDs.
    """
    def __init__(self, native, cache, *, cache_sha256):
        self.native, self.device = native, native.device
        self.edit, self.preserve = cache['edit'], cache['preserve']
        if not self.edit or not self.preserve:
            raise ValueError('nonempty edited and preservation response pools required')
        self.contexts = {}
        for pool in (self.edit, self.preserve):
            for record in pool:
                for text in (record['prompt'], record['positive']):
                    if text not in self.contexts:
                        embeds, mask = native.embeddings[text]
                        self.contexts[text] = dict(
                            embeds=embeds.detach().cpu().clone(), mask=mask.detach().cpu().clone(),
                            position_ids=native.pipe.prepare_position_ids(
                                embeds.shape[1], native.args.resolution //
                                (native.pipe.vae_scale_factor * native.pipe.patch_size),
                                native.args.resolution // (native.pipe.vae_scale_factor * native.pipe.patch_size),
                                'cpu'))
        self.paired = hasattr(native.model, '_krea_cycle28')
        native_example = self._unpack(self.edit[0]['z'])
        self.response_shape = tuple(single_image_field(native_example).shape if self.paired else native_example.shape)
        validate_engine_domain(self.response_shape, response_domain='continuous_field')
        self.edit_slots = math.lcm(len(self.edit), 4 * len(self.preserve))
        self.preserve_slots = self.edit_slots // 4
        # Project each immutable context pair once. Native 4B encoder outputs can
        # be large; retaining/reprojecting an encoding per trajectory state would
        # multiply both host memory and work by the number of sampled timesteps.
        if not self.paired:
            pairs = list(dict.fromkeys((r['prompt'], r['positive'])
                                      for pool in (self.edit, self.preserve) for r in pool))
            context_rows = []
            for neutral, positive in pairs:
                row = ResponseRow(self.contexts[neutral], self.contexts[positive], self.contexts[neutral],
                                  torch.zeros(1, 1, 1, 1, 1), timestep=torch.tensor(0.))
                context_rows.append(PreparedResponse(row, row.latent, row.latent))
            projected = image_condition_features(context_rows).cpu()
            templates = {pair: projected[i] for i, pair in enumerate(pairs)}
        features, identities = [], []
        energy, count = 0., 0
        edited_pairs = {(r['prompt'], r['positive']) for r in self.edit}
        pairs_with_contrast = set()
        for holding, pool in ((False, self.edit), (True, self.preserve)):
            for record in pool:
                if (not torch.isfinite(record['t']).all() or record['t'].numel() != 1
                        or not 0 <= float(record['t']) <= 1000):
                    raise ValueError('invalid native cached timestep')
                fields = [self._response_field(record[k]).float() for k in ('z', 'teacher', 'baseline')]
                if any(tuple(t.shape) != self.response_shape or not torch.isfinite(t).all() for t in fields):
                    raise ValueError('invalid native cached response field')
                if holding and (record['prompt'] != record['positive'] or not torch.equal(fields[1], fields[2])):
                    raise ValueError('preservation must target its exact frozen neutral response')
                if not holding:
                    pair = (record['prompt'], record['positive'])
                    if pair[0] == pair[1]:
                        raise ValueError('edit teacher requires distinct positive and neutral prompts')
                    delta = fields[1].double() - fields[2].double()
                    row_energy = float(delta.square().sum())
                    if row_energy > 0:
                        pairs_with_contrast.add(pair)
                    energy += row_energy
                    count += delta.numel()
                if not self.paired:
                    feature = templates[(record['prompt'], record['positive'])].clone()
                    feature[0] = float(record['t']) / 1000.
                    features.append(feature)
                identities.append({k: tensor_identity(record[k]) for k in ('z', 't', 'teacher', 'baseline')})
        self.features = None if self.paired else torch.stack(features)
        self.condition_width = 2 * math.prod(self.response_shape[1:]) if self.paired else self.features.shape[1]
        if edited_pairs != pairs_with_contrast or not math.isfinite(energy):
            raise ValueError('nonzero finite training edit contrast required for every prompt pair')
        self.response_scale = math.sqrt(energy / count)
        self._identity = dict(schema='krea2-native-response-cache-v1', cache_sha256=cache_sha256,
            cache_key=deepcopy(cache['key']), tensors=identities,
            contexts={p: {k: tensor_identity(v) for k, v in c.items()} for p, c in self.contexts.items()},
            features=tensor_identity(self.features) if self.features is not None else None, response_shape=list(self.response_shape),
            conditioning_policy='shared full-native projections once per immutable context pair; native time/1000',
            mixture='balanced cycles: edit4:preserve1', edit_slots=self.edit_slots,
            preserve_slots=self.preserve_slots, teacher='frozen positive velocity',
            scale=1., training_cfg='direct conditional (native pipeline guidance_scale=0)',
            optimized_mse=False, particles=None)

        if self.paired:
            self._identity.update(conditioning_policy='frozen target and neutral in [B,C,H,W] order',
                                  native_response_shape=list(native_example.shape), particles=[256, 4])

    def _unpack(self, value):
        return self.native.pipe._unpack_latents(value, self.native.args.resolution, self.native.args.resolution)

    def _response_field(self, packed):
        native = self._unpack(packed)
        return single_image_field(native) if self.paired else native

    def _row(self, source, latent, *, device):
        def context(text):
            return {k: v.to(device).clone() for k, v in self.contexts[text].items()}
        neutral, positive = context(source['prompt']), context(source['positive'])
        # guidance=1 means direct conditional in the shared mathematical CFG convention.
        # negative is neutral and is never evaluated; there is no negative teacher.
        return ResponseRow(neutral, positive, neutral, latent,
                           timestep=source['t'].to(device).clone(), scale=1., guidance=1.)

    def __len__(self):
        return self.edit_slots + self.preserve_slots

    def _address(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError(index)
        if index < self.edit_slots:
            return self.edit[index % len(self.edit)], index % len(self.edit)
        index = (index - self.edit_slots) % len(self.preserve)
        return self.preserve[index], len(self.edit) + index

    def __getitem__(self, index):
        source, _ = self._address(index)
        row = self._row(source, self._unpack(source['z']).to(self.device).clone(), device=self.device)
        return PreparedResponse(row, self._response_field(source['teacher']).float().detach().clone(),
                                self._response_field(source['baseline']).float().detach().clone())

    def conditions(self, indices):
        if self.paired:
            from particle_sliders.joint2 import pair_condition  # the shared packing law of both paired profiles
            sources = [self._address(int(i))[0] for i in indices]
            return pair_condition(*(torch.cat([self._response_field(row[key]) for row in sources])
                                    for key in ('teacher', 'baseline')), channel_axis=1)
        return torch.stack([self.features[self._address(int(i))[1]] for i in indices])

    def identity(self):
        return deepcopy(self._identity)


class KreaPairedAdapter(ImageResponseAdapter):
    def generated(self, prepared):
        if prepared.target.ndim == 5:
            # Adapters prepared directly through the native response API use
            # the original Krea tensor on both sides of the comparison.
            return super().generated(prepared)
        # The sampler and DiT consume the native 5D field. Keep the upstream
        # generated-response validation in that layout and expose only its image.
        native = replace(prepared, target=prepared.target.unsqueeze(2), neutral=prepared.neutral.unsqueeze(2))
        return single_image_field(super().generated(native))

    def metadata(self):
        from .paired import JOINT2, recipe_for
        profile = self.network.profile
        if profile == JOINT2:
            labels = dict(protocol='krea2-native-joint2-image-v1', particle_bank='shared-net joint2')
        else:
            labels = dict(protocol='krea2-native-paired-image-v2', particle_bank='shared cycle28')
        return dict(super().metadata(), **labels, geometry=recipe_for(profile).geometry(),
                    conditioning_features='frozen native [target,neutral]',
                    text_encoder='frozen precomputed Krea native conditioning')


def response_adapter(native, identity):
    attachment = getattr(native.model, '_krea_cycle28', None)
    if attachment is None:
        params = image_lora_parameters(native.model)
        cls = ImageResponseAdapter
    else:
        params = attachment.route
        cls = KreaPairedAdapter
    return cls('krea2', native.model, params, pipeline=native.pipe,
               scheduler=native.pipe.scheduler, model_identity=identity)


def build_game(native, cache, *, cache_sha256, model_identity, total_steps, seed=7,
               batch_size=2, preset=KREA_PRESET, lr=None, d_lr_mult=None):
    """Bind staged native components; never load weights or start a device job."""
    from .learning_rates import recipe_overrides
    rates = recipe_overrides(lr=lr, d_lr_mult=d_lr_mult)
    from krea2.shared import validate_shared_runtime
    validate_shared_runtime()
    rows = Krea2Rows(native, cache, cache_sha256=cache_sha256)
    adapter = response_adapter(native, dict(model_identity, frozen_cache=rows.identity()))
    native.params = list(adapter.network.parameters())
    game_type = ConditionalParticleGAN
    options = dict(particles=None, response_scale=rows.response_scale, pg_source_profile=PG_SOURCE_PROFILE)
    with torch.random.fork_rng(devices=[native.device.index or 0] if native.device.type == 'cuda' else []):
        torch.manual_seed(seed)
        if rows.paired:
            from .paired import JOINT2, recipe_for
            route = native.model._krea_cycle28.route
            recipe = recipe_for(route.profile)
            if route.profile == JOINT2:
                from particle_sliders.joint2_game import Joint2Game as game_type
                critic_type = recipe.JointComparatorCritic
            else:
                from particle_sliders.anima_v2_game import AnimaV2Game as game_type
                critic_type = recipe.PairedFormCritic
            if preset != recipe.PRESET:
                raise ValueError(f'Krea {route.profile} requires unified_v17')
            critic = critic_type(rows.response_shape[1], channel_axis=1).to(native.device)
            adapter.model_identity['initialization'] = recipe.initialize_fresh(
                route, critic, seed=seed, cohort_id=cache_sha256,
                source_identity=model_identity, particles=route.particles)
            rates = dict(dict(lr=.00075, d_lr_mult=12., prior_lr_mult=40.), **rates)
            options = dict(particles=route.particles, response_scale=recipe.RESPONSE_SCALE,
                           sigma=recipe.SIGMA, pg_source_profile=PG_SOURCE_PROFILE)
        else:
            critic = FieldCritic(rows.response_shape[1], rows.condition_width).to(native.device)
    game = game_type(adapter, rows, critic, response_domain='continuous_field',
        preset=preset, batch_size=batch_size, seed=seed, total_steps=total_steps,
        recipe_overrides=rates, sampling='balanced', **options)
    if not rows.paired:
        from importlib.metadata import version
        from particle_sliders.anima_v2_game import PG_SOURCE_COMMIT, PG_WHEEL_SHA256
        game._signature.update(pg_version=version('particlegan'), pg_release_wheel_sha256=PG_WHEEL_SHA256,
                               pg_source_commit=PG_SOURCE_COMMIT)
    return game
