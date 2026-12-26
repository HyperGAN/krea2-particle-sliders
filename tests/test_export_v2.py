"""Tiny native CPU forwards, including FULL, both delivery formats and previews."""
import json

import pytest
import torch
from safetensors.torch import load_file

from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
from krea2.checkpoints import file_digest, verified_checkpoint
from krea2.cuda_train import _copy_delivery
from krea2.engine import build_game
from krea2.paired import JOINT2, load_teacher
from krea2.synthetic import staged_fixture


def fit(tmp_path, *, legacy=False, steps=1, resume=None):
    torch.set_num_threads(1)
    native, cache = staged_fixture(profile=JOINT2)
    native.out = tmp_path
    native.args.name = 'slider'
    native.args.resume = 'historical' if legacy else resume
    identity = dict(kind='tiny', steps=steps)
    if not legacy:
        identity['export_policy'] = EXPORT_V2
    game = build_game(native, cache, cache_sha256='native-fixture', model_identity=identity,
                      total_steps=steps)
    if resume is not None:
        game.load_state_dict(torch.load(resume / 'training_state.pt', map_location='cpu', weights_only=True))
    game.step()
    return native, cache, game


def test_intermediate_full_replays_the_same_training_and_export(tmp_path):
    native, _, game = fit(tmp_path, steps=2)
    first = native.checkpoint(1, game)
    assert 'export_policy' not in verified_checkpoint(first)
    assert not list(first.glob('*.export-v2.json'))
    game.step()
    final = native.checkpoint(2, game)
    branch = tmp_path / 'resume'
    branch.mkdir()
    resumed, _, continued = fit(branch, steps=2, resume=first)
    restored = resumed.checkpoint(2, continued)
    assert verified_checkpoint(restored)['export_policy'] == EXPORT_V2
    assert all(torch.equal(t, game.network.state_dict()[k]) for k, t in continued.network.state_dict().items())
    left, right = final / 'slider.safetensors', restored / 'slider.safetensors'
    assert verify_receipt(left)['report'] == verify_receipt(right)['report']
    expected = load_file(left)
    assert all(torch.equal(t, expected[k]) for k, t in load_file(right).items())


def test_delivery_is_restored_and_reloaded_for_previews_and_teacher(tmp_path):
    native, cache, game = fit(tmp_path)
    route = native.model._krea_cycle28.route
    before = game.state_dict()['network']
    dest = native.checkpoint(1, game)
    raw = dest / 'slider.safetensors'
    proof = verify_receipt(raw)
    identity = verified_checkpoint(dest)
    assert identity['export_policy'] == proof['policy'] == EXPORT_V2
    assert proof['status'] == 'calibrated'
    assert proof['report']['num_groups'] == 2
    assert proof['report']['num_examples'] == len(game.rows)
    assert proof['checkpoint_sha256'] == identity['files']['training_state.pt']
    assert proof['sha256'] == identity['files'][raw.name]
    assert 'neutral' not in json.dumps(proof)
    full = torch.load(dest / 'training_state.pt', map_location='cpu', weights_only=True)
    exported = torch.load(dest / 'gan_adapter.pt', map_location='cpu', weights_only=True)
    delivered = load_file(raw)
    assert before.keys() == delivered.keys() == exported['network'].keys()
    assert all(torch.equal(t, full['network'][k]) for k, t in before.items())
    assert all(torch.equal(t, route.state_dict()[k]) for k, t in before.items())
    assert all(torch.equal(t, exported['network'][k]) for k, t in delivered.items())
    changed = [k for k, value in delivered.items() if not torch.equal(value, before[k])]
    assert changed and all(k.endswith('.up.weight') for k in changed)
    with pytest.raises(ValueError, match='teacher checksum'):
        load_teacher(native.model, dest, expected_sha256='0' * 64)
    teacher = load_teacher(native.model, raw, expected_sha256=proof['sha256'])
    assert all(torch.equal(t, teacher.state_dict()[k]) for k, t in delivered.items())

    record = cache['edit'][0]
    with pytest.raises(RuntimeError, match='sample interrupted'):
        with native.open_delivery(dest) as parent:
            assert parent == proof['sha256']
            assert route is native.model._krea_cycle28.route
            assert all(torch.equal(t, route.state_dict()[k]) for k, t in delivered.items())
            with torch.no_grad(), native.scale(0):
                off = native.forward(record['prompt'], record['z'], record['t'])
            assert torch.equal(off, record['baseline'])
            with native.scale(1):
                on = native.forward(record['prompt'], record['z'], record['t'])
            assert not torch.equal(on, off)
            raise RuntimeError('sample interrupted')
    assert all(torch.equal(t, route.state_dict()[k]) for k, t in before.items())

    branch = tmp_path / 'branch'
    branch.mkdir()
    copied = _copy_delivery(dest, identity, branch, 'copy')
    assert verify_receipt(copied / 'copy.safetensors') == proof
    receipt = raw.with_name(raw.name + '.export-v2.json')
    receipt.write_text(json.dumps(dict(proof, completed_steps=True)))
    with pytest.raises(ValueError, match='fitted checkpoint'):
        load_teacher(native.model, raw, expected_sha256=proof['sha256'])
    receipt.write_text(json.dumps(dict(proof, completed_steps=10)))
    identity['files'][receipt.name] = file_digest(receipt)
    (dest / 'adapter_identity.json').write_text(json.dumps(identity))
    with pytest.raises(ValueError, match='fitted checkpoint'):
        verified_checkpoint(dest)


def test_unmarked_historical_resume_keeps_original_delivery(tmp_path):
    native, _, game = fit(tmp_path, legacy=True)
    dest = native.checkpoint(1, game)
    assert 'export_policy' not in verified_checkpoint(dest)
    assert not list(dest.glob('*.export-v2.json'))
    state = game.state_dict()['network']
    assert all(torch.equal(v, state[k]) for k, v in load_file(dest / 'slider.safetensors').items())


@pytest.mark.parametrize('writer', ['krea2.paired.save_raw', 'particle_sliders.export_v2.write_receipt'])
def test_failed_export_keeps_full_and_never_announces_a_delivery(tmp_path, monkeypatch, writer):
    native, _, game = fit(tmp_path)
    before = game.state_dict()['network']
    dest = tmp_path / 'checkpoint-0001'

    def fail(*args, **kwargs):
        assert (dest / 'training_state.pt').is_file()
        if writer.endswith('save_raw'):
            assert any(not torch.equal(t, game.network.state_dict()[k]) for k, t in before.items())
        raise OSError('cannot write delivery')

    monkeypatch.setattr(writer, fail)
    with pytest.raises(OSError, match='cannot write delivery'):
        native.checkpoint(1, game)
    assert not (tmp_path / 'latest_checkpoint.json').exists()
    assert list(dest.iterdir()) == [dest / 'training_state.pt']
    assert all(torch.equal(t, game.network.state_dict()[k]) for k, t in before.items())
    game.load_state_dict(torch.load(dest / 'training_state.pt', weights_only=True, map_location='cpu'))
    assert game.completed_steps == 1
