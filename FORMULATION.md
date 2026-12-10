> The [archived checkout](https://github.com/HyperGAN/krea2-particle-sliders/tree/cf8a452bd55588598a2d538aadc5dc13aa654656) records the scope and qualification of earlier releases.

# Krea2 training formulation

Fresh `krea2-particle-sliders` runs use `particle-joint2-r16-v1`, the current leaderboard winner, with Particle Sliders Core 0.17.0, ParticleGAN 0.17.0 and the stock `unified_v17` training engine. `python scripts/train_krea2.py --live` stages the frozen `jimmycarter/krea2-turbo-bbox` transformer and Krea-2-Raw skeleton. Each diffusion and text-fusion attention projection (Q, K, V, O) gets a rank-16 shared-net branch with alpha 8, its own router of width 16 and a zero-initialized up projection. All branches route through one shared width-384 mixing net and a single shared 256 × 4 particle bank. The frozen text encoder still supplies all prompt embeddings. Archived `anima-2b-v2` runs (rank-16, width-96 cycle28 branches and the paired-form critic) keep their RAW format `krea2-anima-2b-v2-raw-v1` and loading (their FULLs resume with the product revision that wrote them); fresh joint2 RAWs use `krea2-joint2-r16-v1-raw-v1`.

The training cache records positive and neutral velocities at the same latent and native timestep. The student evaluates the neutral prompt. The joint2 critic reads each position's [candidate, target, neutral] triplet in one width-128 encoder with fixed stateless spectral normalization and scores `0.5 * (J(c, t, n) - J(t, c, n))`, mean-pooled, so the target itself scores exactly zero. The stock engine supplies common noise at sigma 0.15 and response scale 1. The DiT, sampler and native response API retain Krea’s `[B,C,1,H,W]` velocity field. During paired training, the target, neutral and generated velocity use the native image lattice `[B,C,H,W]`. The product removes the singleton frame as a view, preserving channels, every position and its gradient. This exposes the image to the stock high-dimensional spatial penalty at 256 pixels and above. Krea retains its 4:1 edit/preservation sampler and direct conditional turbo card. The default G, D and bank learning rates are 0.00075, 0.009 and 0.03. The host keeps its step budget and accepts explicit learning-rate overrides. Training and export use RAW weights with EMA disabled.

Each checkpoint stores `training_state.pt` for FULL resume and a named `.safetensors` for standalone loading. The latter includes all routed leaves, the shared bank, target order, geometry and a digest of the frozen transformer. The native loader recognizes previous PEFT archives and signed strengths. The resume command reads the profile from the original run manifest. Use the original source and dependency versions for an older source cohort. In particular, 0.3.0 FULL packets used the five-dimensional PG input and require the 0.3.0 trainer. Its portable RAW uses the same native transformer/target checks and signed strength interface in 0.3.1.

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
