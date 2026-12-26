> **Calculated memory planning:** training **60 GiB VRAM / 40 GiB host RAM** (512×512, B=2, BF16 frozen; FP32 LoRA/critic); sampling **44 GiB VRAM / 40 GiB host RAM** (1536×1536). See [MEMORY.md](MEMORY.md) for checkpointed/phase variants, attention fallback and exact limits. These are conservative calculated budgets, not measured peaks.

[Measured Modal fit and playback](MEMORY.md#measured-modal-training-and-saved-slider-playback) used an L40S, one CPU core and 3.5 GiB host RAM at 256 px.

**Opt-in fresh initialization:** [explicit scoped guide](docs/explicit-fresh-initialization.md). Four new installed-package software cases pass, including exact FULL resume and RAW skip-init. Native loading/rendering through this opt-in API remains unqualified; existing defaults and LR results are unchanged.

> **Current source: core 0.20.1 / ParticleGAN 0.20.1.** See [the runtime and checkpoint guide](LIFECYCLE.md) and [installation checks for the optional HNDL wheel](docs/modernization.md).

Fresh Joint2 training now runs [Export V2](REPRODUCE.md#export-v2-and-distillation)
after saving the final FULL checkpoint. Final previews and new distillations use the
verified native export. The memory estimates above predate this additional
calibration and replay. The historical release samples below retain their
original training and distillation methods.

Current [finished-output rate guidance](docs/finished-output-learning-rates.md):
**Warm Amber G=0.036, RAW32**, best of five saved matched-budget rates on four
examined cases (mean intended-effect ON−OFF gain 0.012435747931400934).
A separately completed fresh four-case result is 0.011814538389444351; no new
confirmation is required. This uses the original captured native source/model
and RAW identities, with fixed D=0.018000000000000002 and no particle bank.
It does not change defaults or the historical Final Boss/Eldritch weights.

Common lifecycle draft: **43 selected CPU checks passed** on the tested runtime below. See [publication and qualification status](PUBLICATION-STATUS.md); native/pretrained limits remain explicit.

For the new common session/CLI interface, see [LIFECYCLE.md](LIFECYCLE.md).
For timed inference with a scoped RAW owner, see
[Krea2 scheduled strength](docs/scheduled-strength.md).
New sessions use `ema_decay=None` and RAW weights throughout; no EMA averaging,
comparison or selection is part of current ParticleGAN guidance.

The separate [strict native BF16/math-SDPA route](native-strict/README.md)
preserves the released/default and historical HNDL routes. Its older CPU
readiness receipts remain software evidence only; the current rate record
has its own captured native source and finished-output scope.

# Krea2 Turbo-BBox Particle Sliders

**Final Boss and Eldritch**, with original rank-16 LoRAs and compressed rank-8 distills.
Use **strength 1** for the calibrated effect. Same prompt, seed and sampler across each comparison.

Built on [jimmycarter/krea2-turbo-bbox](https://huggingface.co/jimmycarter/krea2-turbo-bbox),
`epoch-14-step-73184/transformer`. These are ordinary attention LoRAs. The originals
were trained directly as LoRAs; the distills compress those linear adapters.

[Measured Sliders GPU jobs](MEMORY.md#measured-sliders-provider-jobs) · [Provider JSON](docs/modal-provider.json)

## Samples

Each comparison shows **Off / On (Original)**, followed by **Off / Distill**.
On and Distill both use **strength 1**.
Click any image to open its full-resolution PNG.
All images below are AI-generated, 768 × 768, 8 steps, guidance 0, mu=1.15.
Each comparison states its seed and keeps it fixed across Original, Distill and Off.
They were rendered from the released files, with no external alpha multiplier.

### Final Boss

#### Robot in a rainy yard

A plain blue service robot gains angular shoulder and chest armor, heavier mechanical limbs and weathered panels. Same rainy factory yard, prompt and seed.

Seed **31415** · [Side-by-side overview](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/assets/final-boss-photo-rainy-yard-robot-seed-31415.jpg)

<table width="100%">
<tr><th width="50%">Off</th><th width="50%">On (Original) · strength 1</th></tr>
<tr>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/photo-rainy-yard-robot-seed-31415/off.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/photo-rainy-yard-robot-seed-31415/off.png" alt="Final Boss — Robot in a rainy yard: Off" width="768"></a></td>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/photo-rainy-yard-robot-seed-31415/original.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/photo-rainy-yard-robot-seed-31415/original.png" alt="Final Boss — Robot in a rainy yard: On (Original)" width="768"></a></td>
</tr>
</table>

<table width="100%">
<tr><th width="50%">Off</th><th width="50%">Distill · strength 1</th></tr>
<tr>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/photo-rainy-yard-robot-seed-31415/off.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/photo-rainy-yard-robot-seed-31415/off.png" alt="Final Boss — Robot in a rainy yard: Off" width="768"></a></td>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/photo-rainy-yard-robot-seed-31415/distill.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/photo-rainy-yard-robot-seed-31415/distill.png" alt="Final Boss — Robot in a rainy yard: Distill" width="768"></a></td>
</tr>
</table>

<details><summary>Exact prompt</summary>

```text
A full-body documentary photograph of an industrial robot standing outside after rain.
@35mm documentary photography, realistic wet metal, natural overcast daylight; Photograph
~A quiet factory yard with puddles, a brick wall and distant steel pipes.
o[230,80,770,950] A life-size humanoid service robot with a compact flat head, a single dark camera visor, plain faded blue metal panels and black mechanical joints, two arms and two legs, standing still with both hands lowered, feet firmly on the wet concrete.
```

</details>

<details><summary>Additional comparisons and unrelated fruit control</summary>

#### Heldout Bridge

Seed **42** · [Side-by-side overview](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/assets/final-boss-heldout-bridge.jpg)

<table width="100%">
<tr><th width="50%">Off</th><th width="50%">On (Original) · strength 1</th></tr>
<tr>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/heldout-bridge/off.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/heldout-bridge/off.png" alt="Final Boss — Heldout Bridge: Off" width="768"></a></td>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/heldout-bridge/original.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/heldout-bridge/original.png" alt="Final Boss — Heldout Bridge: On (Original)" width="768"></a></td>
</tr>
</table>

<table width="100%">
<tr><th width="50%">Off</th><th width="50%">Distill · strength 1</th></tr>
<tr>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/heldout-bridge/off.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/heldout-bridge/off.png" alt="Final Boss — Heldout Bridge: Off" width="768"></a></td>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/heldout-bridge/distill.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/heldout-bridge/distill.png" alt="Final Boss — Heldout Bridge: Distill" width="768"></a></td>
</tr>
</table>

<details><summary>Exact prompt</summary>

```text
A lone warrior guarding a volcanic bridge.
@dramatic lighting, detailed fantasy game art; Digital illustration
~A stone bridge above a glowing lava river.
pe:1[220,80,780,950] An adult warrior in steel armor, holding a sword, standing guard.
```

</details>

#### Knight

Seed **42** · [Side-by-side overview](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/assets/final-boss-knight.jpg)

<table width="100%">
<tr><th width="50%">Off</th><th width="50%">On (Original) · strength 1</th></tr>
<tr>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/knight/off.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/knight/off.png" alt="Final Boss — Knight: Off" width="768"></a></td>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/knight/original.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/knight/original.png" alt="Final Boss — Knight: On (Original)" width="768"></a></td>
</tr>
</table>

<table width="100%">
<tr><th width="50%">Off</th><th width="50%">Distill · strength 1</th></tr>
<tr>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/knight/off.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/knight/off.png" alt="Final Boss — Knight: Off" width="768"></a></td>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/knight/distill.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/knight/distill.png" alt="Final Boss — Knight: Distill" width="768"></a></td>
</tr>
</table>

<details><summary>Exact prompt</summary>

```text
A full-body armored knight in a ruined cathedral.
@cinematic lighting, detailed game concept art; Digital illustration
~Ruined gothic arches and a cold stone floor.
pe:1[230,100,770,940] An adult knight in practical steel armor, plain helmet, holding a longsword, calm stance.
```

</details>

#### Street Photo

Seed **4242** · [Side-by-side overview](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/assets/final-boss-street-photo.jpg)

<table width="100%">
<tr><th width="50%">Off</th><th width="50%">On (Original) · strength 1</th></tr>
<tr>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/street-photo/off.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/street-photo/off.png" alt="Final Boss — Street Photo: Off" width="768"></a></td>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/street-photo/original.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/street-photo/original.png" alt="Final Boss — Street Photo: On (Original)" width="768"></a></td>
</tr>
</table>

<table width="100%">
<tr><th width="50%">Off</th><th width="50%">Distill · strength 1</th></tr>
<tr>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/street-photo/off.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/street-photo/off.png" alt="Final Boss — Street Photo: Off" width="768"></a></td>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/street-photo/distill.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/street-photo/distill.png" alt="Final Boss — Street Photo: Distill" width="768"></a></td>
</tr>
</table>

<details><summary>Exact prompt</summary>

```text
A candid full-body street photograph of a commuter on a rainy night in Tokyo.
@35mm street photography, realistic skin texture, natural proportions, cinematic neon reflections; Photograph
~A narrow city street with small restaurants, wet asphalt, red and blue neon reflections, soft background bokeh and gentle rain.
pe:1[240,100,760,950] An adult man with short dark hair in a simple dark wool overcoat, gray sweater, jeans and ordinary leather shoes, holding a closed black umbrella at his side, standing casually and looking toward the camera.
```

</details>

#### Fruit Control

Seed **42** · [Side-by-side overview](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/assets/final-boss-fruit-control.jpg)

<table width="100%">
<tr><th width="50%">Off</th><th width="50%">On (Original) · strength 1</th></tr>
<tr>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/fruit-control/off.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/fruit-control/off.png" alt="Final Boss — Fruit Control: Off" width="768"></a></td>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/fruit-control/original.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/fruit-control/original.png" alt="Final Boss — Fruit Control: On (Original)" width="768"></a></td>
</tr>
</table>

<table width="100%">
<tr><th width="50%">Off</th><th width="50%">Distill · strength 1</th></tr>
<tr>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/fruit-control/off.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/fruit-control/off.png" alt="Final Boss — Fruit Control: Off" width="768"></a></td>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/fruit-control/distill.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/fruit-control/distill.png" alt="Final Boss — Fruit Control: Distill" width="768"></a></td>
</tr>
</table>

<details><summary>Exact prompt</summary>

```text
a bowl of fruit on a table
```

</details>

#### Workshop robot

Seed **2026** · [Side-by-side overview](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/assets/final-boss-photo-robot-seed-2026.jpg)

<table width="100%">
<tr><th width="50%">Off</th><th width="50%">On (Original) · strength 1</th></tr>
<tr>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/photo-robot-seed-2026/off.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/photo-robot-seed-2026/off.png" alt="Final Boss — Workshop robot: Off" width="768"></a></td>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/photo-robot-seed-2026/original.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/photo-robot-seed-2026/original.png" alt="Final Boss — Workshop robot: On (Original)" width="768"></a></td>
</tr>
</table>

<table width="100%">
<tr><th width="50%">Off</th><th width="50%">Distill · strength 1</th></tr>
<tr>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/photo-robot-seed-2026/off.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/photo-robot-seed-2026/off.png" alt="Final Boss — Workshop robot: Off" width="768"></a></td>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/photo-robot-seed-2026/distill.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/final-boss/photo-robot-seed-2026/distill.png" alt="Final Boss — Workshop robot: Distill" width="768"></a></td>
</tr>
</table>

<details><summary>Exact prompt</summary>

```text
A full-body photograph of a humanoid robot in an engineering workshop.
@industrial editorial photography, realistic metal and plastic, soft window light; Photograph
~A real workshop with concrete floors, workbenches and neatly arranged tools.
o[200,80,800,960] A life-size humanoid research robot with a simple rounded head, plain silver panels, exposed black joints and two ordinary arms, standing upright facing the camera.
```

</details>

</details>

### Eldritch

#### Heldout Bridge

Seed **42** · [Side-by-side overview](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/assets/eldritch-heldout-bridge.jpg)

<table width="100%">
<tr><th width="50%">Off</th><th width="50%">On (Original) · strength 1</th></tr>
<tr>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/heldout-bridge/off.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/heldout-bridge/off.png" alt="Eldritch — Heldout Bridge: Off" width="768"></a></td>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/heldout-bridge/original.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/heldout-bridge/original.png" alt="Eldritch — Heldout Bridge: On (Original)" width="768"></a></td>
</tr>
</table>

<table width="100%">
<tr><th width="50%">Off</th><th width="50%">Distill · strength 1</th></tr>
<tr>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/heldout-bridge/off.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/heldout-bridge/off.png" alt="Eldritch — Heldout Bridge: Off" width="768"></a></td>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/heldout-bridge/distill.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/heldout-bridge/distill.png" alt="Eldritch — Heldout Bridge: Distill" width="768"></a></td>
</tr>
</table>

<details><summary>Exact prompt</summary>

```text
A lone warrior guarding a volcanic bridge.
@dramatic lighting, detailed fantasy game art; Digital illustration
~A stone bridge above a glowing lava river.
pe:1[220,80,780,950] An adult warrior in steel armor, holding a sword, standing guard.
```

</details>

<details><summary>Additional comparisons and unrelated fruit control</summary>

#### Knight

Seed **42** · [Side-by-side overview](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/assets/eldritch-knight.jpg)

<table width="100%">
<tr><th width="50%">Off</th><th width="50%">On (Original) · strength 1</th></tr>
<tr>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/knight/off.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/knight/off.png" alt="Eldritch — Knight: Off" width="768"></a></td>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/knight/original.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/knight/original.png" alt="Eldritch — Knight: On (Original)" width="768"></a></td>
</tr>
</table>

<table width="100%">
<tr><th width="50%">Off</th><th width="50%">Distill · strength 1</th></tr>
<tr>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/knight/off.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/knight/off.png" alt="Eldritch — Knight: Off" width="768"></a></td>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/knight/distill.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/knight/distill.png" alt="Eldritch — Knight: Distill" width="768"></a></td>
</tr>
</table>

<details><summary>Exact prompt</summary>

```text
A full-body armored knight in a ruined cathedral.
@cinematic lighting, detailed game concept art; Digital illustration
~Ruined gothic arches and a cold stone floor.
pe:1[230,100,770,940] An adult knight in practical steel armor, plain helmet, holding a longsword, calm stance.
```

</details>

#### Fruit Control

Seed **42** · [Side-by-side overview](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/assets/eldritch-fruit-control.jpg)

<table width="100%">
<tr><th width="50%">Off</th><th width="50%">On (Original) · strength 1</th></tr>
<tr>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/fruit-control/off.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/fruit-control/off.png" alt="Eldritch — Fruit Control: Off" width="768"></a></td>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/fruit-control/original.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/fruit-control/original.png" alt="Eldritch — Fruit Control: On (Original)" width="768"></a></td>
</tr>
</table>

<table width="100%">
<tr><th width="50%">Off</th><th width="50%">Distill · strength 1</th></tr>
<tr>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/fruit-control/off.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/fruit-control/off.png" alt="Eldritch — Fruit Control: Off" width="768"></a></td>
<td width="50%"><a href="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/fruit-control/distill.png"><img src="https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/samples/eldritch/fruit-control/distill.png" alt="Eldritch — Fruit Control: Distill" width="768"></a></td>
</tr>
</table>

<details><summary>Exact prompt</summary>

```text
a bowl of fruit on a table
```

</details>

</details>

The bridge prompt was excluded from the original six-pair training set, then used for
development comparisons. These examples are not a final-test benchmark. The featured
Final Boss photograph was visually selected from eight robot photo prompts at strength 1,
following an earlier eight-subject photo search. The Tokyo street photo and first workshop
robot remain available in the additional examples.
The [robot selection notes and all eight comparisons](https://huggingface.co/ntc-ai/krea2-particle-sliders/tree/main/evidence/preview-selection-robots-v3)
and [earlier photo search](https://huggingface.co/ntc-ai/krea2-particle-sliders/tree/main/evidence/preview-selection-v2)
record the curation.
The original
Eldritch effect emphasizes organic armor and curling appendages; extra eyes and facial
tentacles remain weak. The fruit control shows some rendering-style drift.

## Downloads

| Slider | Original · ComfyUI | Distill · ComfyUI | Original · Diffusers | Distill · Diffusers |
|---|---|---|---|---|
| Final Boss | [Download](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/weights/comfyui/krea2-final-boss-unit-alpha.safetensors?download=true) | [Download](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/distilled/comfyui/krea2-final-boss-unit-alpha.safetensors?download=true) | [Download](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/weights/native/krea2-final-boss-unit-alpha.safetensors?download=true) | [Download](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/distilled/native/krea2-final-boss-unit-alpha.safetensors?download=true) |
| Eldritch | [Download](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/weights/comfyui/krea2-eldritch-unit-alpha.safetensors?download=true) | [Download](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/distilled/comfyui/krea2-eldritch-unit-alpha.safetensors?download=true) | [Download](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/weights/native/krea2-eldritch-unit-alpha.safetensors?download=true) | [Download](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/distilled/native/krea2-eldritch-unit-alpha.safetensors?download=true) |

Original files are about 77 MB; distills are about 38 MB. Both contain 128 projection adapters.
[PEFT originals](https://huggingface.co/ntc-ai/krea2-particle-sliders/tree/main/weights/peft) · [PEFT distills](https://huggingface.co/ntc-ai/krea2-particle-sliders/tree/main/distilled/peft) ·
[Catalog](https://huggingface.co/ntc-ai/krea2-particle-sliders/blob/main/catalog.json) · [File hashes](https://huggingface.co/ntc-ai/krea2-particle-sliders/blob/main/release-manifest.json).

## ComfyUI

Use standard **Load LoRA** with a **ComfyUI export**, MODEL strength **1**, CLIP strength **0**.
No custom node is required. The optional `comfy_krea2.py` node, **Krea2 Turbo-BBox LoRA**
under **NTC/Krea2**, also handles these files and the native exports' alpha metadata.
[Plugin ZIP](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/comfyui/krea2-particle-sliders.zip?download=true) · [Setup](https://github.com/HyperGAN/krea2-particle-sliders/blob/main/COMFYUI.md).

Use `krea2-bbox-turbo-comfy-latest.safetensors` with the stock text encoder and VAE from
[Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2). Start from the Krea-2 Turbo
template: **8 steps**, **CFG 1.0**. The Diffusers equivalent is `guidance_scale=0.0`.
The bbox checkpoint uses the distilled timestep shift **mu=1.15**.

## Diffusers

Use a Diffusers build with `Krea2Pipeline` and Krea LoRA metadata support. The release
validation records the tested versions. After loading the bbox transformer with the
`krea/Krea-2-Raw` pipeline components:

```python
pipe.register_to_config(is_distilled=True)  # selects mu=1.15
pipe.load_lora_weights(
    "ntc-ai/krea2-particle-sliders",
    weight_name="weights/native/krea2-eldritch-unit-alpha.safetensors",
    adapter_name="eldritch",
)
pipe.set_adapters("eldritch", adapter_weights=1.0)
image = pipe(prompt, height=768, width=768, num_inference_steps=8,
             guidance_scale=0.0).images[0]
```

The alpha is inside the file. For direct `transformer.load_lora_adapter` calls, use
`use_safetensors=True` so the loader reads that metadata. PEFT users can load the
corresponding folder and its `adapter_config.json`.

Grounded captions use x-first `[x0,y0,x1,y1]` boxes on a 0–1000 grid, one element per
line, numeric character IDs, and panel-contained text. [Prompting guide](https://github.com/HyperGAN/krea2-particle-sliders/blob/main/PROMPTING.md).
The actual model tokenizer checked the 507-token content budget before training.

## Distillation and alpha

| Slider | Original rank / alpha | Distill rank / alpha | Projection relative MSE | Full-edit relative MSE | Edit cosine |
|---|---:|---:|---:|---:|---:|
| Final Boss | 16 / 16 | 8 / 8 | 0.000006 | 0.002129 | 0.998935 |
| Eldritch | 16 / 24 | 8 / 12 | 0.000006 | 0.001236 | 0.999382 |

Distills fit output principal components on 480 training activations per projection.
Alpha selection uses 16 separate development states and complete denoiser edits. These
errors measure approximation, not image quality. Compare the images before choosing
a format. [Method and all candidate measurements](https://github.com/HyperGAN/krea2-particle-sliders/blob/main/DISTILLATION.md).

The originals retain every learned matrix. Final Boss embeds alpha 16 at rank 16;
Eldritch embeds alpha 24 at rank 16, making released strength 1 equivalent to its
previous strength 1.5. Student alphas are selected separately. Both formats keep
the base's 8-step schedule; this distillation reduces adapter rank, not denoising steps.

## Training and source

Both originals used physical GPU 0, rank 16, 400 updates, learning rate 5e-5, 512px,
six paired captions, two cached trajectory seeds per pair, and preservation weight 0.1
every fifth update. The base and text encoder stayed frozen. Source, configurations,
validation and reproduction belong to [krea2-particle-sliders](https://github.com/HyperGAN/krea2-particle-sliders), following
the release layout of [anima-particle-sliders](https://github.com/HyperGAN/anima-particle-sliders).
The published Final Boss and Eldritch originals are linear LoRAs trained with the historical velocity MSE loop. Its `winning_formulation()` / `particle-gmix-1600-v2` metadata did not execute a GAN update. Fresh live training uses the joint2 winner (`particle-joint2-r16-v1`: shared-net rank-16 generator with one width-384 mixing net, and the joint2 comparator critic) through stock ParticleGAN 0.20.1, preset `unified_v22`, sigma 0.15, and RAW weights; archived cycle28 runs still load. Krea uses matched frozen positive and neutral spatial velocities. Resume and inference select the recipe from the saved run or adapter. See [the formulation](FORMULATION.md) and [new cohort instructions](REPRODUCE.md).

A pretrained Krea2 turbo-bbox smoke run completed two paired updates at 128 × 128 on a single RTX A6000. It attached 22,156,800 trainable parameters across 128 attention projections and one shared particle bank. The second update resumed from FULL. Standalone RAW reproduced the native OFF and ON responses on the edited training row, and the frozen transformer digest matched after reload. Held-out visual quality remains unmeasured. [Pretrained run, losses and weight hashes](evidence/anima-v2-pretrained-krea2-smoke.json).

The GitHub repository does not ship slider weights or logs. Download weights from this Hub release.
[Reproduction](https://github.com/HyperGAN/krea2-particle-sliders/blob/main/REPRODUCE.md) · [Training formulation](https://github.com/HyperGAN/krea2-particle-sliders/blob/main/docs/final-boss.md) ·
[Release source archive](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/source.zip) · [Source provenance](https://huggingface.co/ntc-ai/krea2-particle-sliders/blob/main/source-provenance.json).

```bash
python -m pip install -r requirements.txt
python scripts/train_krea2.py --dummy
python scripts/infer_krea2.py --help
bash scripts/train_final_boss_gpu0.sh
bash scripts/train_eldritch_gpu0.sh
```

The release tests real ComfyUI Krea modules, all 128 patch mappings, embedded alpha
and clone isolation on CPU. Images are rendered through Diffusers. Full ComfyUI GPU
generation is not part of this audit.

## License

These adapters modify Krea 2 and are distributed under the [Krea 2 Community License
Agreement](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/KREA2-LICENSE.pdf). By accessing or using these weights, recipients
must agree to and be bound by that agreement. See [NOTICE](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/NOTICE).
This is an independent ntc-ai release, not an official or endorsed Krea product.
Independently authored source code is [MIT](https://huggingface.co/ntc-ai/krea2-particle-sliders/resolve/main/LICENSE); that does not relicense the weights.

Learning-rate controls and preserved defaults: [LEARNING-RATES.md](LEARNING-RATES.md).

Earlier training environments and install instructions are in the [archived source](https://github.com/HyperGAN/krea2-particle-sliders/tree/cf8a452bd55588598a2d538aadc5dc13aa654656). Packaging and CPU qualification receipts are in the [archived evidence tree](https://github.com/HyperGAN/krea2-particle-sliders/tree/f737a5cfbf48a01907125ebc3b5164b1f44291c5/evidence).

### Merge sliders

The shared `particle-slider merge` task combines ordinary Krea2 LoRAs at
the requested signed strengths. Each input may have a different rank or
embedded alpha. The task maps the published Krea2 Diffusers, PEFT and ComfyUI
names onto their native projections. In an existing Krea2 environment, install
the standalone companion from the Particle Sliders checkout with
`python -m pip install /path/to/particle-sliders/packages/particle-slider-merging`.
The companion also exposes the command below through
`python -m particle_slider_merging.task` for pinned older core environments.

```sh
particle-slider merge --model krea-2 --slider final-boss.safetensors 1 --slider eldritch.safetensors -0.5 --out blend.safetensors
```

Load the resulting file in the Krea2 ComfyUI node or pass its path as
`--load_te_lora blend.safetensors` in a normal live Krea2 sample command.
For a staged pipeline, assign `pipe.transformer = load_model(pipe.transformer, path)`
and call `set_strength(pipe.transformer, value)` from `krea2.merged_lora`.
This loader also accepts native Diffusers and ComfyUI Krea2 LoRAs and PEFT
directories. Strength one applies the signed mix. Strength zero gives the base model.
