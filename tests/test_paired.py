"""Native Krea joint2 (and archived cycle28) game, FULL and standalone safetensors on real tiny Diffusers modules."""
import json

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import pytest

from krea2.checkpoints import verified_checkpoint
from krea2.engine import build_game
from krea2.merged_lora import load_model, set_strength
from krea2.paired import CHECKPOINT_SCHEMA, LEGACY, artifact_profile, load_raw
from krea2.synthetic import staged_fixture, staged_native
from krea2.train import build_parser, main, parse_args
from particle_sliders import anima_v2, joint2
from particle_sliders.joint2 import PROFILE, pair_condition


@pytest.mark.parametrize("recipe", [joint2, anima_v2], ids=["joint2", "archived-cycle28"])
def test_paired_game_and_raw(tmp_path, recipe):
    torch.set_num_threads(1)
    args = parse_args(['--live'] + ([] if recipe is joint2 else ['--training-profile', recipe.PROFILE]))
    assert args.training_profile == recipe.PROFILE
    n, cache = staged_fixture(profile=args.training_profile)
    n.out, n.args.name = tmp_path, 'fixture'
    g = build_game(n, cache, cache_sha256='native-fixture', model_identity={'kind': 'tiny'}, total_steps=2)
    route = n.model._krea_cycle28.route
    assert g.prior.z is route.particles and g._signature['pg_version'] == '0.18.0'
    assert g.recipe.name == 'unified_v20' and g.response_scale == 1. and g.sigma == .15
    assert g.backend.metadata()['geometry'] == recipe.geometry()
    game_class = "Joint2Game" if recipe is joint2 else "AnimaV2Game"
    assert type(g).__name__ == game_class and route.profile == recipe.PROFILE
    if recipe is joint2:
        assert type(g.critic).__name__ == "JointComparatorCritic"
        assert {id(branch.net) for branch in route.branches} == {id(route.net)}
    assert len(route.names) == 12
    r = g.rows[0]
    assert torch.equal(g.rows.conditions([0]), pair_condition(r.target, r.neutral))
    assert torch.equal(g.backend.generated(r), r.neutral)
    native_row = g.backend.prepare(r.row)
    assert native_row.target.shape == r.target.unsqueeze(2).shape
    assert torch.equal(g.backend.generated(native_row), r.neutral.unsqueeze(2))
    stat = g.step()
    assert stat['prior_regularization'] > 0
    loc = n.checkpoint(1, g)
    assert verified_checkpoint(loc)['schema'] == CHECKPOINT_SCHEMA
    raw = loc/'fixture.safetensors'
    assert artifact_profile(raw) == recipe.PROFILE and artifact_profile(loc) == recipe.PROFILE
    state = torch.load(loc/'training_state.pt', weights_only=True, map_location='cpu')
    assert state['completed_steps'] == 1
    ref = cache['edit'][0]

    fresh = staged_native(profile=recipe.PROFILE)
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

    # Pre-v20 files identify the optimizer preset only in their full geometry.
    archived = tmp_path / 'archived.safetensors'
    with safe_open(raw, framework='pt') as reader:
        metadata = reader.metadata()
    weights = load_file(raw)
    metadata['geometry'] = json.dumps(recipe.geometry(pg_version='0.17.0'))
    save_file(weights, archived, metadata=metadata)
    restored = load_raw(model, archived).state_dict()
    assert restored.keys() == weights.keys()
    assert all(torch.equal(tensor, restored[key]) for key, tensor in weights.items())
    metadata['geometry'] = json.dumps(dict(recipe.geometry(), preset='unknown'))
    save_file(weights, archived, metadata=metadata)
    with pytest.raises(ValueError, match='geometry'):
        load_raw(model, archived)
    with torch.no_grad():
        next(model.parameters()).add_(1.)
    with pytest.raises(ValueError, match='base'):
        load_raw(model, raw)
    assert not hasattr(model, '_krea_cycle28')
    assert parse_args(['--live', '--training-profile', LEGACY]).training_profile == LEGACY


def test_training_cli_uses_built_in_or_saved_recipe(tmp_path, monkeypatch):
    profiles = []
    monkeypatch.setattr("krea2.train.train", lambda args: profiles.append(args.training_profile))
    assert "--training-profile" not in build_parser().format_help()
    main(["--live"])
    with pytest.raises(SystemExit) as error:
        main(["--live", "--training-profile", LEGACY])
    assert error.value.code == 2
    (tmp_path / "run.json").write_text('{"training_contract":{}}')
    main(["--live", "--resume", str(tmp_path / "checkpoint-0001")])
    assert profiles == [PROFILE, LEGACY]


def test_256px_paired_penalty_uses_true_single_image_lattice():
    from krea2.engine import single_image_field
    native, cache = staged_fixture(profile=PROFILE, resolution=256, in_channels=64)
    game = build_game(native, cache, cache_sha256='256px-16ch-fixture',
                      model_identity={'qualification': 'native CPU fixture'}, total_steps=2)
    assert game.response_shape == (1, 16, 32, 32)
    row = game.rows[0]
    assert row.row.latent.shape == (1, 16, 1, 32, 32)
    assert torch.equal(game.backend.generated(row), row.neutral)
    assert torch.equal(game.rows.conditions([0]), pair_condition(row.target, row.neutral))
    assert torch.equal(row.target.unsqueeze(2), game.rows._unpack(cache['edit'][0]['teacher']))
    with pytest.raises(ValueError, match='one native frame'):
        single_image_field(torch.empty(1, 16, 2, 32, 32))
    first, second = game.step(), game.step()
    assert all(torch.isfinite(torch.tensor([s[k] for k in ('g_loss', 'd_loss', 'd_pen')])).all()
               for s in (first, second))
    assert not torch.equal(game.backend.generated(row), row.neutral)
