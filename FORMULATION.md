> The [archived checkout](https://github.com/HyperGAN/krea2-particle-sliders/tree/cf8a452bd55588598a2d538aadc5dc13aa654656) records the scope and qualification of earlier releases.

# Krea2 training formulation

Fresh `krea2-particle-sliders` runs use `anima-2b-v2` with ParticleGAN 0.16.2 and the stock `unified_v17` training engine. `python scripts/train_krea2.py --live` stages the frozen `jimmycarter/krea2-turbo-bbox` transformer and Krea-2-Raw skeleton. Each diffusion and text-fusion attention projection (Q, K, V, O) gets a rank-16 cycle28 branch with alpha 8, width 96, router width 16, and a single shared 256 × 4 particle bank. The frozen text encoder still supplies all prompt embeddings.

The training cache records positive and neutral velocities at the same latent and native timestep. The student evaluates the neutral prompt. The critic compares the generated and target candidates against the same neutral through a shared, per-position, spectrally normalized width-128 MLP. The stock engine supplies common noise at sigma 0.15 and response scale 1. The DiT, sampler and native response API retain Krea’s `[B,C,1,H,W]` velocity field. During paired training, the target, neutral and generated velocity use the native image lattice `[B,C,H,W]`. The product removes the singleton frame as a view, preserving channels, every position and its gradient. This exposes the image to the stock high-dimensional spatial penalty at 256 pixels and above. Krea retains its 4:1 edit/preservation sampler and direct conditional turbo card. The default G, D and bank learning rates are 0.00075, 0.009 and 0.03. The host keeps its step budget and accepts explicit learning-rate overrides. Training and export use RAW weights with EMA disabled.

Each checkpoint stores `training_state.pt` for FULL resume and a named `.safetensors` for standalone loading. The latter includes all routed leaves, the shared bank, target order, geometry and a digest of the frozen transformer. The native loader recognizes previous PEFT archives and signed strengths. Select `--training-profile legacy-peft` for the previous generator and field critic. To resume an older source cohort, use the original source and dependency versions recorded in its run manifest. In particular, 0.3.0 FULL packets used the five-dimensional PG input, and require the 0.3.0 trainer. Its portable RAW uses the same native transformer/target checks and signed strength interface in 0.3.1.

## Historical releases

The published Final Boss and Eldritch LoRAs were produced by the historical
velocity MSE trainer. The old `winning_formulation()` / `stamp.require` metadata
(`particle-gmix-1600-v2`, gmix) and separate CPU smoke did not make its live loop
a GAN. The reproduction pin was
`a119ca1ecd3d5d6c437065839d22739b04f2f4d8`, from
`HyperGAN/particle-sliders`, package `subdirectory=packages/particle-sliders-core`.
Earlier work also used the `HyperGAN/conceptmod` namespace. Those historical
weights and source archives retain their original identity. This change creates
a new training cohort and does not relabel or resume their optimizer state.
`comfy_krea2.py` remains the native Comfy adapter loader.
