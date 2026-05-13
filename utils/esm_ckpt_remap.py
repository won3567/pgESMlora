"""
Helpers to load checkpoints when `esmadapter` uses `LoRALinearWrapper`
(`*.q_proj.linear.*`) but the checkpoint was saved with plain fair-esm
projections (`*.q_proj.weight`).

Also merge standalone `train_esm2_lora.py` checkpoints (keys like `layers.0...`)
into a full `Pocket_Design_new` state dict under the `esmadapter.` prefix.
"""
from __future__ import annotations

import re
from typing import Dict, MutableMapping, Optional, Tuple, Union

import torch

# esmadapter.layers.{i}.self_attn.(q_proj|v_proj).(weight|bias)  ->  ...q_proj.linear.weight
_RE_ESM_FLAT_PROJ = re.compile(
    r"^(?P<prefix>.*\.self_attn\.(?P<proj>q_proj|v_proj))\.(?P<wb>weight|bias)$"
)


def remap_esmadapter_flat_proj_to_lora_linear(
    state_dict: Dict[str, torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], int]:
    """
    Rename keys so plain `nn.Linear` q/v projections match `LoRALinearWrapper`
    frozen backbone (`linear.weight` / `linear.bias`).

    LoRA matrices (`lora_a`, `lora_b`) are not in old checkpoints and stay as
    initialized in the model (typically zero low-rank path if lora_b is zero).

    Returns:
        (new_state_dict, num_renamed_keys)
    """
    out: Dict[str, torch.Tensor] = {}
    renamed = 0
    for k, v in state_dict.items():
        if ".lora_" in k:
            out[k] = v
            continue
        m = _RE_ESM_FLAT_PROJ.match(k)
        if m is not None:
            new_k = f"{m.group('prefix')}.linear.{m.group('wb')}"
            out[new_k] = v
            renamed += 1
        else:
            out[k] = v
    return out, renamed


def prefix_esm2_standalone_state_dict(
    sd: MutableMapping[str, torch.Tensor],
    prefix: str = "esmadapter.",
) -> Dict[str, torch.Tensor]:
    """Prefix keys from `ESM2PocketSequenceLoRA.state_dict()` for full-model load."""
    out = {}
    for k, v in sd.items():
        if k.startswith(prefix):
            out[k] = v
        else:
            out[prefix + k] = v
    return out


def load_esm_lora_submodule_state(
    path: str,
    map_location: Optional[Union[str, torch.device]] = None,
) -> Dict[str, torch.Tensor]:
    """Load `train_esm2_lora.py` checkpoint dict of tensors (handles ``{'model': ...}``)."""
    try:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=map_location)
    if isinstance(ckpt, dict) and "model" in ckpt:
        sd = ckpt["model"]
    else:
        sd = ckpt
    if not isinstance(sd, dict):
        raise TypeError(f"Expected state dict in {path}, got {type(sd)}")
    return prefix_esm2_standalone_state_dict(sd)
