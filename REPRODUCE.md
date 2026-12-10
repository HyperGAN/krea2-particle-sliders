> The [archived checkout](https://github.com/HyperGAN/krea2-particle-sliders/tree/cf8a452bd55588598a2d538aadc5dc13aa654656) records the original environment and qualification scope for earlier releases.
> The [original dependency-only installer](https://github.com/HyperGAN/krea2-particle-sliders/blob/f737a5cfbf48a01907125ebc3b5164b1f44291c5/requirements-legacy.txt) is also available from its archived checkout.

# Reproduction and new GAN training

The finished Krea-2 slider releases on the Hub retain their historical MSE
provenance. Reproduce those bytes with their archived source, not this new GAN
trainer. The original package pin was
`a119ca1ecd3d5d6c437065839d22739b04f2f4d8`;
`winning_formulation()` and `particle-gmix-1600-v2` were metadata, not the live
loss. See FORMULATION.md and the release source archive linked from README.md.

For the current source:

```bash
python -m pip install -r requirements.txt
python -I scripts/check_install.py
python scripts/train_krea2.py --dummy --save_dir /tmp/krea2-diagnostic
python scripts/infer_krea2.py --help
```

The exact installed API is `particle_sliders.engine.ConditionalParticleGAN`, from
`subdirectory=packages/particle-sliders-core`, using ParticleGAN 0.17.0 and the shared `AnimaV2Game` recipe identity.
The diagnostic downloads no weights and trains no Krea2 slider. Tests execute
both public presets through actual tiny Krea2 models on CPU.

The installer registers this product and its commands. Native tiny-model tests
and live loading additionally require `python -m pip install '.[native,test]'`
in a compatible isolated Torch/Torchvision environment. The
[installation check](scripts/check_install.py) verifies the installed distribution,
backend registrations, and pinned runtime.

A resource owner must admit full model GPU work. After admission, use a new
cohort directory:

```bash
python scripts/train_krea2.py --live --allow_hub \
  --name new-gan-cohort --prompts_file configs/krea2/prompts-final-boss.yaml \
  --model_id jimmycarter/krea2-turbo-bbox \
  --transformer_subfolder epoch-14-step-73184/transformer \
  --skeleton_model krea/Krea-2-Raw \
  --gan_preset bispf_optimized --gan_batch_size 2 \
  --steps 400 --lr 0.00005 --save_dir outputs/new-gan-cohort
```

The default frozen revisions are exact commit SHAs. Native rendering remains
8 steps, CFG off, mu=1.15. CPU tests do not qualify full model mixed precision,
large image attention, native GPU sampler parity, or image quality.

Resume the full GAN checkpoint with the same objective, budget, source, runtime,
and model identities. If a crash left log records after the saved checkpoint,
choose a new directory; the old log remains intact:

```bash
python scripts/train_krea2.py --live [same training arguments] \
  --resume outputs/new-gan-cohort/checkpoint-0050 \
  --save_dir outputs/new-gan-continuation
```

New runs capture the adapter-disabled verification image before the first
update. A continuation with the same sample seed and size carries that image
forward. A new output with different sample settings measures a matching
reference against the frozen model before restoring the adapter. The verifier
compares the final OFF render against this reference, including for budgets
shorter than the checkpoint interval. Earlier runs still use their recorded
first-checkpoint preview. Resume source identity is exact. Use the source
commit in the original run manifest when continuing an earlier cohort.

Live inference loads a joint2 RAW file, an archived cycle28 RAW file or an existing PEFT adapter. Use an empty output
directory. New GAN checkpoints validate their model identity and artifact hashes;
historical PEFT folders are explicitly recorded as unverified training provenance:

```bash
python scripts/infer_krea2.py --live \
  --load_te_lora outputs/new-gan-cohort/checkpoint-0400 \
  --prompts_file configs/krea2/prompts-final-boss.yaml \
  --save_dir outputs/new-gan-samples
```

Full GAN state and inference export are separate. Loading an inference export
cannot resume training. There is no routed particle bank or trained negative pole.
