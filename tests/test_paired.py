"""Native Krea cycle28 game, FULL and standalone safetensors on real tiny Diffusers modules."""
import torch
import pytest

from krea2.checkpoints import verified_checkpoint
from krea2.engine import build_game
from krea2.merged_lora import load_model, set_strength
from krea2.paired import CHECKPOINT_SCHEMA, LEGACY, artifact_profile, load_raw
from krea2.synthetic import staged_fixture, staged_native
from krea2.train import parse_args
from particle_sliders.anima_v2 import PROFILE, geometry, pair_condition


def test_paired_game_and_raw(tmp_path):
    torch.set_num_threads(1)
    args = parse_args(['--live'])
    assert args.training_profile == PROFILE
    n, cache = staged_fixture(profile=args.training_profile)
    n.out, n.args.name = tmp_path, 'fixture'
    g = build_game(n, cache, cache_sha256='native-fixture', model_identity={'kind': 'tiny'}, total_steps=2)
    route = n.model._krea_cycle28.route
    assert g.prior.z is route.particles and g._signature['pg_version'] == '0.16.2'
    assert g.recipe.name == 'unified_v17' and g.response_scale == 1. and g.sigma == .15
    assert g.backend.metadata()['geometry'] == geometry()
    assert len(route.names) == 12
    r = g.rows[0]
    assert torch.equal(g.rows.conditions([0]), pair_condition(r.target, r.neutral))
    assert torch.equal(g.backend.generated(r), r.neutral)
    stat = g.step()
    assert stat['prior_regularization'] > 0
    loc = n.checkpoint(1, g)
    assert verified_checkpoint(loc)['schema'] == CHECKPOINT_SCHEMA
    raw = loc/'fixture.safetensors'
    assert artifact_profile(raw) == PROFILE and artifact_profile(loc) == PROFILE
    state = torch.load(loc/'training_state.pt', weights_only=True, map_location='cpu')
    assert state['completed_steps'] == 1
    ref = cache['edit'][0]

    fresh = staged_native(profile=PROFILE)
    fresh.model._krea_cycle28.close()
    model = load_model(fresh.model, raw)
    for strength in (-1., 0., .5, 1.):
        set_strength(model, strength)
        with torch.no_grad(), n.scale(strength):
            result = fresh.forward(ref['prompt'], ref['z'], ref['t'])
            assert torch.equal(result, n.forward(ref['prompt'], ref['z'], ref['t']))
            if strength == 1.:
                assert not torch.equal(result, ref['baseline'])
    model._krea_cycle28.close()
    with torch.no_grad():
        next(model.parameters()).add_(1.)
    with pytest.raises(ValueError, match='base'):
        load_raw(model, raw)
    assert not hasattr(model, '_krea_cycle28')
    assert parse_args(['--live', '--training-profile', LEGACY]).training_profile == LEGACY
