"""Attach a one-file core LoRA merge to the ordinary native Krea2 PEFT model."""
import json
import re
from pathlib import Path

from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors import safe_open


def _module(prefix):
    if prefix.startswith("transformer."):
        return prefix.removeprefix("transformer.")
    # Krea's published ComfyUI files use the original short projection names.
    match = re.fullmatch(r"diffusion_model\.(blocks\.\d+|txtfusion\.(?:layerwise|refiner)_blocks\.\d+)\.attn\.(w[qkvo])", prefix)
    if match:
        block, projection = match.groups()
        block = block.replace("txtfusion.", "text_fusion.")
        if block.startswith("blocks."):
            block = "transformer_" + block
        return block + ".attn." + {"wq": "to_q", "wk": "to_k", "wv": "to_v", "wo": "to_out.0"}[projection]
    raise ValueError(f"Unknown Krea2 LoRA target {prefix}")


def load_model(transformer, path):
    path = Path(path)
    if not path.is_file():
        return PeftModel.from_pretrained(transformer, str(path), is_trainable=False)
    pairs = {}
    with safe_open(str(path), framework="pt", device="cpu") as file:
        meta = file.metadata() or {}
        if (meta.get("particle_slider_method") != "lora_rank_concat" or
                meta.get("particle_slider_model") not in ("krea-2", "krea2")):
            raise ValueError("Expected a Krea2 particle-slider merge file or a PEFT adapter directory")
        config = json.loads(meta.get("lora_adapter_metadata", "{}"))
        suffixes = {".lora_A.weight": "A", ".lora_B.weight": "B",
                    ".lora_down.weight": "A", ".lora_up.weight": "B", ".alpha": "alpha"}
        for key in file.keys():
            suffix = next((s for s in suffixes if key.endswith(s)), None)
            if suffix is None:
                raise ValueError(f"Unexpected tensor in Krea2 merge: {key}")
            name = _module(key[:-len(suffix)])
            pair = pairs.setdefault(name, {})
            side = suffixes[suffix]
            if side in pair:
                raise ValueError(f"Duplicated Krea2 projection: {name}")
            pair[side] = file.get_tensor(key)

    ranks = {}
    state = {}
    for name, pair in pairs.items():
        if "A" not in pair or "B" not in pair:
            raise ValueError(f"Missing factor at {name}")
        down, up = pair["A"], pair["B"]
        base = transformer.get_submodule(name)
        if (down.ndim != 2 or up.ndim != 2 or down.shape[0] != up.shape[1]
                or (up.shape[0], down.shape[1]) != tuple(base.weight.shape)
                or not all(t.is_floating_point() and t.isfinite().all() for t in (up, down))):
            raise ValueError(f"Invalid Krea2 LoRA factors at {name}")
        ranks[name] = down.shape[0]
        if config:
            rank = config.get("transformer.rank_pattern", {}).get(name, config.get("transformer.r"))
            alpha = config.get("transformer.alpha_pattern", {}).get(name, config.get("transformer.lora_alpha"))
            if rank != ranks[name] or alpha != rank or config.get("transformer.use_rslora"):
                raise ValueError(f"Expected unit alpha/rank after signed composition at {name}")
        if "alpha" in pair and (pair["alpha"].numel() != 1 or pair["alpha"].item() != ranks[name]):
            raise ValueError(f"Expected unit alpha/rank after signed composition at {name}")
        for side in ("A", "B"):
            state[f"base_model.model.{name}.lora_{side}.weight"] = pair[side]
    if not ranks:
        raise ValueError("The merged Krea2 file contains no LoRA factors")
    default = max(ranks.values())
    pattern = {k: v for k, v in ranks.items() if v != default}
    config = LoraConfig(r=default, lora_alpha=default, rank_pattern=pattern, alpha_pattern=pattern,
                        target_modules=list(ranks), inference_mode=True, lora_dropout=0., bias="none")
    model = get_peft_model(transformer, config)
    expected = get_peft_model_state_dict(model)
    if expected.keys() != state.keys() or any(expected[k].shape != v.shape for k, v in state.items()):
        raise ValueError("Merged Krea targets differ from the installed native transformer")
    result = set_peft_model_state_dict(model, state)
    if result.unexpected_keys or any(".lora_" in key for key in result.missing_keys):
        raise ValueError("Could not load all merged Krea2 factors")
    return model.requires_grad_(False).eval()
