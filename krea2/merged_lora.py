"""Attach a one-file core LoRA merge to the ordinary native Krea2 PEFT model."""
import json
import math
import re
from pathlib import Path

from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors import safe_open


def _module(prefix):
    if prefix.startswith("base_model.model."):
        return prefix.removeprefix("base_model.model.")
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
    if path.name == "adapter_model.safetensors" and (path.parent / "adapter_config.json").is_file():
        path = path.parent
    from .paired import Attachment, load_raw, resolve_raw
    raw = resolve_raw(path)
    if raw is not None:
        route = load_raw(transformer, raw).requires_grad_(False).eval()
        attached = Attachment(transformer, route)
        attached.mixer.strengths['slider'] = 1.
        return transformer
    if not path.is_file():
        return PeftModel.from_pretrained(transformer, str(path), is_trainable=False)
    pairs = {}
    with safe_open(str(path), framework="pt", device="cpu") as file:
        meta = file.metadata() or {}
        merged = "particle_slider_method" in meta
        if merged and (meta["particle_slider_method"] != "lora_rank_concat"
                       or meta.get("particle_slider_model") not in ("krea-2", "krea2")):
            raise ValueError("Expected a compatible Krea2 LoRA merge")
        if not merged and meta.get("model", "jimmycarter/krea2-turbo-bbox") != "jimmycarter/krea2-turbo-bbox":
            raise ValueError("LoRA metadata identifies a different Krea base model")
        config = json.loads(meta.get("lora_adapter_metadata", "{}"))
        config = {k.removeprefix("transformer."): v for k, v in config.items()}
        if config.get("use_dora") or config.get("fan_in_fan_out"):
            raise ValueError("Expected ordinary Krea2 LoRA factors")
        suffixes = {".lora_A.weight": "A", ".lora_B.weight": "B",
                    ".lora_down.weight": "A", ".lora_up.weight": "B", ".alpha": "alpha"}
        for key in file.keys():
            suffix = next((s for s in suffixes if key.endswith(s)), None)
            if suffix is None:
                raise ValueError(f"Unexpected tensor in Krea2 merge: {key}")
            prefix = key[:-len(suffix)]
            if (prefix.startswith("base_model.model.") and "lora_alpha" not in config and "alpha" not in meta):
                raise ValueError("PEFT exports require their adapter_config.json or embedded alpha")
            name = _module(prefix)
            pair = pairs.setdefault(name, {})
            side = suffixes[suffix]
            if side in pair:
                raise ValueError(f"Duplicated Krea2 projection: {name}")
            pair[side] = file.get_tensor(key)

    ranks, alphas = {}, {}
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
        def parameter(pattern, default):
            for key, value in config.get(pattern, {}).items():
                if re.fullmatch(r"(?:.*\.)?(?:" + key + ")", name):
                    return value
            return default
        rank = parameter("rank_pattern", config.get("r", ranks[name]))
        alpha = parameter("alpha_pattern", config.get("lora_alpha", meta.get("alpha", rank)))
        if "alpha" in pair:
            if pair["alpha"].numel() != 1:
                raise ValueError(f"Expected scalar alpha at {name}")
            alpha = pair["alpha"].item()
        alpha = float(alpha)
        if rank != ranks[name] or not math.isfinite(alpha):
            raise ValueError(f"Invalid recorded Krea2 rank or alpha at {name}")
        alphas[name] = alpha * math.sqrt(rank) if config.get("use_rslora") else alpha
        if merged and alphas[name] != rank:
            raise ValueError(f"Expected unit alpha/rank after signed composition at {name}")
        for side in ("A", "B"):
            state[f"base_model.model.{name}.lora_{side}.weight"] = pair[side]
    if not ranks:
        raise ValueError("The merged Krea2 file contains no LoRA factors")
    default = max(ranks.values())
    pattern = {k: v for k, v in ranks.items() if v != default}
    alpha_default = next(iter(alphas.values()))
    alpha_pattern = {k: v for k, v in alphas.items() if v != alpha_default}
    config = LoraConfig(r=default, lora_alpha=alpha_default, rank_pattern=pattern, alpha_pattern=alpha_pattern,
                        target_modules=list(ranks), inference_mode=True, lora_dropout=0., bias="none")
    model = get_peft_model(transformer, config)
    expected = get_peft_model_state_dict(model)
    if expected.keys() != state.keys() or any(expected[k].shape != v.shape for k, v in state.items()):
        raise ValueError("Merged Krea targets differ from the installed native transformer")
    result = set_peft_model_state_dict(model, state)
    if result.unexpected_keys or any(".lora_" in key for key in result.missing_keys):
        raise ValueError("Could not load all merged Krea2 factors")
    return model.requires_grad_(False).eval()


def set_strength(model, strength):
    """Apply one signed strength to the loaded default PEFT adapter."""
    from peft.tuners.tuners_utils import BaseTunerLayer
    value = float(strength)
    if not math.isfinite(value):
        raise ValueError("Krea2 LoRA strength must be finite")
    if attachment := getattr(model, '_krea_cycle28', None):
        attachment.mixer.strengths['slider'] = value
        return
    for layer in model.modules():
        if isinstance(layer, BaseTunerLayer) and "default" in layer.r:
            layer.set_scale("default", value)
