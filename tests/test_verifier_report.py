"""The artifact verifier reports its observed evidence without claiming gradient inspection."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest
from PIL import Image
from safetensors.torch import save_file
import torch
from krea2.checkpoints import file_digest


@pytest.mark.parametrize('pretraining', [False, True])
def test_gan_verifier_reports_logged_losses_without_gradient_claim(tmp_path, monkeypatch, pretraining):
    run = dict(steps=2, name='fixture', sample_seed=42, sample_resolution=32, save_every=1,
               final_resolution=0, optimized_mse=False, objective='shared conditional GAN')
    baseline = 'preview-step-0001-scale-0.png'
    cases = {label: 'prompt ' + label for label in ('knight', 'cave-warrior', 'heldout-bridge', 'fruit-control')}
    if pretraining:
        run['save_every'] = 20
        baseline = run['verification_baseline'] = 'preview-step-0000-scale-0.png'
        cases = {label: 'prompt ' + label for label in ('knight', 'heldout-bridge', 'fruit-control')}
        run['verification_prompts'] = cases
    (tmp_path / 'run.json').write_text(json.dumps(run))
    (tmp_path / 'status.json').write_text(json.dumps(dict(phase='complete')))
    (tmp_path / 'train.jsonl').write_text(''.join(json.dumps(dict(step=i, g_adv=.3, d_adv=.4, d_pen=.1)) + '\n'
                                                for i in (1, 2)))
    checkpoint = tmp_path / 'checkpoint-0002'
    checkpoint.mkdir()
    module = 'transformer_blocks.0.attn.to_q'
    factors = {module + '.lora_A.weight': torch.ones(2, 4), module + '.lora_B.weight': torch.ones(4, 2)}
    save_file({'base_model.model.' + k: v for k, v in factors.items()}, checkpoint / 'adapter_model.safetensors')
    save_file({'transformer.' + k: v for k, v in factors.items()}, checkpoint / 'fixture.safetensors')
    for name in ('adapter_config.json', 'gan_adapter.pt', 'training_state.pt'):
        (checkpoint / name).write_bytes(b'qualification fixture')
    sidecar = checkpoint / 'adapter_identity.json'
    identity = dict(schema='krea2-gan-adapter-v1', model_identity={}, completed_steps=2,
                    native_weights='fixture.safetensors', files={p.name: file_digest(p) for p in checkpoint.iterdir()})
    sidecar.write_text(json.dumps(identity))
    samples = tmp_path / 'samples'
    samples.mkdir()
    records = []
    image = Image.new('RGB', (32, 32), 'white')
    for label, prompt in cases.items():
        for scale in (0., .5, 1.):
            name = f'{label}-scale-{scale:g}-seed-42.png'
            image.save(samples / name)
            records.append(dict(file=name, prompt=prompt, scale=scale, seed=42, resolution=32))
    image.save(tmp_path / baseline)
    (samples / 'metadata.json').write_text(json.dumps(dict(steps=8, guidance=0, mu=1.15, samples=records)))
    (tmp_path / 'prompt_token_counts.json').write_text(json.dumps(dict(fixture=3)))
    script = Path(__file__).resolve().parents[1] / 'scripts/verify_slider_run.py'
    spec = importlib.util.spec_from_file_location('krea2_verifier_fixture', script)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    monkeypatch.setattr(sys, 'argv', [str(script), str(tmp_path), '--visual-review', 'fixture statement',
                                     '--cpu-tests-passed', '1'])
    verifier.main()
    report = json.loads((tmp_path / 'verification.json').read_text())
    assert report['finite_logged_losses'] is True
    assert report['gradients_independently_inspected'] is False
    assert report['finite_logged_gradient_norms'] is False
    assert 'finite_losses_and_gradients' not in report
    assert report['scale_zero_reference'] == baseline

    # Preserving the sample count does not preserve a matched grid.
    for change in ({'file': 'unrelated.png'}, {'prompt': 'wrong scene'}, {'scale': 0.}, {'seed': 43}):
        bad = [*records]
        bad[1] = dict(bad[1], **change)
        with pytest.raises(ValueError):
            verifier.verify_samples(tmp_path, bad, run)

    if pretraining:
        sidecar.write_text(json.dumps(dict(identity, completed_steps=1)))
        with pytest.raises(ValueError, match='Final checkpoint receipt'):
            verifier.main()
        sidecar.write_text(json.dumps(identity))
        verifier.main()
        Image.new('RGB', (32, 32), 'black').save(tmp_path / baseline)
        result = subprocess.run([sys.executable, '-O', *sys.argv], capture_output=True, text=True)
        assert result.returncode != 0 and 'Scale-zero baseline drifted' in result.stderr
        assert not (tmp_path / 'verification.json').exists()
        # Swapping BOTH formats still fails their final checkpoint hashes.
        for key in factors:
            factors[key] += 1
        save_file({'base_model.model.' + k: v for k, v in factors.items()}, checkpoint / 'adapter_model.safetensors')
        save_file({'transformer.' + k: v for k, v in factors.items()}, checkpoint / 'fixture.safetensors')
        with pytest.raises(ValueError, match='checksum differs'):
            verifier.main()
