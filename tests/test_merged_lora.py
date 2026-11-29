import pytest
import torch
from safetensors.torch import save_file

from krea2.merged_lora import load_model


@pytest.mark.parametrize("comfy", [True, False])
def test_native_reader_loads_one_file_and_preserves_unit_gain_for_sparse_ranks(tmp_path, comfy):
    rng = torch.Generator().manual_seed(908)
    base = torch.nn.Module()
    block = torch.nn.Module()
    block.attn = torch.nn.Module()
    base.transformer_blocks = torch.nn.ModuleList([block])
    state = {}
    delta = {}
    x = torch.randn(5, 8, generator=rng)
    reference = {}
    for name, rank in [("to_q", 3), ("to_k", 7)]:
        layer = torch.nn.Linear(8, 8)
        block.attn.add_module(name, layer)
        reference[name] = layer(x).detach()
        a = torch.randn(rank, 8, generator=rng)
        b = torch.randn(8, rank, generator=rng)
        delta[name] = (x @ a.T) @ b.T
        if comfy:
            stem = "diffusion_model.blocks.0.attn." + {"to_q": "wq", "to_k": "wk"}[name]
            state[stem + ".lora_down.weight"] = a
            state[stem + ".lora_up.weight"] = b
            state[stem + ".alpha"] = torch.tensor(float(rank))
        else:
            stem = "transformer.transformer_blocks.0.attn." + name
            state[stem + ".lora_A.weight"] = a
            state[stem + ".lora_B.weight"] = b
    file = tmp_path / "merged.safetensors"
    save_file(state, str(file), {"particle_slider_model":"krea-2","particle_slider_method":"lora_rank_concat"})
    model = load_model(base, file)
    for name in reference:
        layer = model.get_base_model().transformer_blocks[0].attn.get_submodule(name)
        torch.testing.assert_close(layer(x), reference[name] + delta[name])
        with model.disable_adapter():
            torch.testing.assert_close(layer(x), reference[name])


def test_ordinary_comfy_and_diffusers_use_embedded_source_strength(tmp_path):
    import json
    from krea2.merged_lora import set_strength
    for comfy in [True, False]:
        base = torch.nn.Module()
        block = torch.nn.Module()
        block.attn = torch.nn.Module()
        base.transformer_blocks = torch.nn.ModuleList([block])
        block.attn.to_q = torch.nn.Linear(4, 4, bias=False)
        x = torch.randn(3, 4)
        original = block.attn.to_q(x).detach()
        a,b = torch.randn(2,4),torch.randn(4,2)
        p = tmp_path / f"source-{comfy}.safetensors"
        if comfy:
            prefix="diffusion_model.blocks.0.attn.wq."
            save_file({prefix+"lora_down.weight":a,prefix+"lora_up.weight":b,prefix+"alpha":torch.tensor(3.)},str(p))
        else:
            prefix="transformer.transformer_blocks.0.attn.to_q."
            save_file({prefix+"lora_A.weight":a,prefix+"lora_B.weight":b},str(p),
                      {"lora_adapter_metadata":json.dumps({"transformer.r":2,"transformer.lora_alpha":3.})})
        model=load_model(base,p)
        set_strength(model,-.4)
        layer=model.get_base_model().transformer_blocks[0].attn.to_q
        torch.testing.assert_close(layer(x),original + (-.4*1.5)*(x @ a.T @ b.T))
        set_strength(model,0.)
        torch.testing.assert_close(layer(x),original)
