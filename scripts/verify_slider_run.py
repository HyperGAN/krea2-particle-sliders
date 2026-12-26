#!/usr/bin/env python3
"""Validate a completed local slider run and record a human visual review."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from krea2.checkpoints import verified_checkpoint

def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_samples(root, samples, run):
    by_file = {row['file']: row for row in samples}
    seed, size = run['sample_seed'], run['sample_resolution']
    first_case, bridge, control = 'knight', 'heldout-bridge', 'fruit-control'
    if 'verification_prompts' in run:
        cases = dict(run['verification_prompts'])
        required = {first_case, bridge, control}
        require(cases.keys() in (required, required | {'cave-warrior'}), 'Unexpected verification panel')
    else:
        # Historical manifests recorded the prompt on each actual sample.
        # Compare every ON to its measured OFF caption and seed.
        cases = {label: by_file[f'{label}-scale-0-seed-{seed}.png']['prompt']
                 for label in (first_case, 'cave-warrior', bridge, control)}
    expected = {}
    for label, prompt in cases.items():
        require(isinstance(prompt, str) and prompt.strip(), 'Invalid verification case')
        for scale in (0., .5, 1.):
            expected[f'{label}-scale-{scale:g}-seed-{seed}.png'] = (prompt, scale, seed, size)
    if run['final_resolution']:
        for scale in (0., 1.):
            expected[f'showcase-scale-{scale:g}-seed-1234.png'] = (cases[bridge], scale, 1234, run['final_resolution'])
    require(len(samples) == len(expected) and by_file.keys() == expected.keys(), 'Incomplete or duplicate sample set')
    for name, (prompt, scale, seed_value, resolution) in expected.items():
        sample = by_file[name]
        require((sample['prompt'], sample['scale'], sample['seed'], sample['resolution'])
                == (prompt, scale, seed_value, resolution), f'Unmatched sample settings for {name}')
        with Image.open(root / 'samples' / name) as image:
            require(image.size == (resolution,) * 2, 'Sample dimensions differ')
            image.verify()
    return root / 'samples' / f'{first_case}-scale-0-seed-{seed}.png'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--visual-review', required=True)
    parser.add_argument('--cpu-tests-passed', required=True, type=int)
    args = parser.parse_args()
    root = args.run.resolve()
    # Release tools consume the presence of this receipt. A failed recheck
    # must invalidate a prior pass for files that may have changed since.
    receipt = root / 'verification.json'
    receipt.unlink(missing_ok=True)
    run = json.loads((root / 'run.json').read_text())
    status = json.loads((root / 'status.json').read_text())
    require(status['phase'] == 'complete', 'Training status is incomplete')
    records = [json.loads(line) for line in (root / 'train.jsonl').read_text().splitlines()]
    require(run['steps'] >= 1 and [r['step'] for r in records] == list(range(1, run['steps'] + 1)),
            'Training log does not cover the full budget')
    gan = run.get('optimized_mse') is False
    loss_keys = ('g_adv', 'd_adv', 'd_pen') if gan else ('loss', 'raw_loss', 'baseline_gap', 'adapter_delta', 'grad_norm')
    require(all(math.isfinite(r[key]) for r in records for key in loss_keys), 'Non-finite training log')
    checkpoint = root / f"checkpoint-{run['steps']:04d}"
    weights = checkpoint / f"{run['name']}.safetensors"
    if gan:
        identity = verified_checkpoint(checkpoint)
        require((identity['completed_steps'], identity['native_weights']) == (run['steps'], weights.name),
                'Final checkpoint receipt differs from the training step or export')
    exported = load_file(weights)
    require(all(torch.isfinite(value).all().item() for value in exported.values()), 'Non-finite adapter')
    if gan and identity['schema'] == 'krea2-gan-adapter-paired-v1':
        from krea2.paired import raw_profile
        engine = torch.load(checkpoint / 'gan_adapter.pt', map_location='cpu', weights_only=True)
        require(engine.get('schema') == 'conditional-engine-adapter-v1'
                and engine.get('completed_steps') == run['steps']
                and engine['config']['backend']['model_identity'] == identity['model_identity'],
                'Engine export does not match the native checkpoint')
        expected = engine['network']
        require(exported.keys() == expected.keys() and all(
            t.dtype == expected[k].dtype == torch.float32 and torch.equal(t, expected[k])
            for k, t in exported.items()), 'Native and engine weights differ')
        require(any(v.count_nonzero().item() for k, v in exported.items() if k.endswith('.up.weight')),
                'No updated paired up weights')
        contract = run['training_contract']
        require(raw_profile(weights) == contract['training_profile']
                and identity.get('export_policy') == contract.get('export_policy'),
                'Native profile or export policy differs from training')
        checks = dict(native_export_matches_engine=True)
        if 'export_policy' in identity:
            require(status.get('teacher_sha256') == identity['files'][weights.name],
                    'Final previews used a different teacher')
            checks.update(export_policy=identity['export_policy'], teacher_sha256=status['teacher_sha256'])
    else:
        peft = load_file(checkpoint / 'adapter_model.safetensors')
        expected = {'transformer.' + key.removeprefix('base_model.model.'): value
                    for key, value in peft.items()}
        require(exported.keys() == expected.keys(), 'Diffusers and PEFT keys differ')
        require(all(torch.equal(value, expected[key]) for key, value in exported.items()),
                'Diffusers and PEFT weights differ')
        require(any(value.count_nonzero().item() for key, value in exported.items() if 'lora_B' in key),
                'No updated LoRA B weights')
        checks = dict(diffusers_export_matches_peft=True)
    metadata = json.loads((root / 'samples/metadata.json').read_text())
    require((metadata['steps'], metadata['guidance'], metadata['mu']) == (8, 0, 1.15),
            'Sample settings differ from the native card')
    samples = metadata['samples']
    final_off = verify_samples(root, samples, run)
    baseline = run.get('verification_baseline', f"preview-step-{run['save_every']:04d}-scale-0.png")
    if 'verification_baseline' in run:
        require(baseline == 'preview-step-0000-scale-0.png', 'Invalid pre-training reference')
    with Image.open(root / baseline) as first, Image.open(final_off) as last:
        require(np.array_equal(np.asarray(first), np.asarray(last)), 'Scale-zero baseline drifted during training')
    counts = json.loads((root / 'prompt_token_counts.json').read_text())
    require(max(counts.values()) <= 507, 'Prompt token count exceeded the native limit')
    recent = [] if gan else [r for r in records[-50:] if r['kind'] == 'edit']
    report = dict(
        completed_updates=len(records), finite_logged_losses=True,
        finite_logged_gradient_norms=(not gan),
        gradients_independently_inspected=False,
        gradient_check_contract=('shared ConditionalParticleGAN finite-gradient gate' if gan
                                 else 'historical clipped-gradient norm log'),
        adapter_tensors=len(exported), adapter_parameters=sum(v.numel() for v in exported.values()),
        adapter_finite=True, **checks,
        adapter_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        objective=run['objective'], optimized_mse=not gan,
        recent_edit_error_over_base=(sum(r['raw_loss'] for r in recent) / sum(r['baseline_gap'] for r in recent)
                                     if recent else None),
        max_prompt_tokens=max(counts.values()), cpu_tests_passed=args.cpu_tests_passed,
        scale_zero_matches_early_baseline_exactly=True, scale_zero_reference=baseline,
        sample_files_verified=len(samples),
        showcase_resolution=max(s['resolution'] for s in samples),
        visual_review=args.visual_review,
    )
    report_json = json.dumps(report, indent=2, allow_nan=False)
    pending = tempfile.NamedTemporaryFile(mode='w', dir=root, delete=False)
    pending_path = Path(pending.name)
    try:
        with pending as stream:
            stream.write(report_json + '\n')
        pending_path.replace(receipt)
    finally:
        pending_path.unlink(missing_ok=True)
    print(report_json)


if __name__ == '__main__':
    main()
