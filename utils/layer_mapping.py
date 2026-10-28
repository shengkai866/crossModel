from __future__ import annotations

from typing import Dict


def build_last_aligned_mapping(num_target_layers: int, num_source_layers: int) -> Dict[int, int]:
    """
    Terminal (last-aligned) mapping.

    Example:
      target L-1 -> source S-1
      target L-2 -> source S-2
      ...

    If layer counts differ, we keep aligning backwards until one side reaches layer 0.
    Unmapped earlier target layers will map to source layer 0 (clamped).
    """
    if num_target_layers <= 0 or num_source_layers <= 0:
        raise ValueError("num_target_layers and num_source_layers must be positive.")

    mapping: Dict[int, int] = {}
    # Align from the end
    for t in range(num_target_layers):
        # t is forward index; convert to reverse distance
        rev = (num_target_layers - 1) - t
        s = (num_source_layers - 1) - rev
        s = max(0, min(num_source_layers - 1, s))
        mapping[t] = s
    return mapping


def build_proportional_mapping(num_target_layers: int, num_source_layers: int) -> Dict[int, int]:
    """
    Proportional (depth-ratio) mapping: target layer t -> source layer floor(t * S / L).

    Unlike last_aligned, this spreads all source layers over the target stack when
    the depths differ a lot (e.g. Qwen2.5-14B 48 layers vs DeepSeek-OCR2 12 layers:
    every 4 target layers share one source layer, first->first and last->last).
    """
    if num_target_layers <= 0 or num_source_layers <= 0:
        raise ValueError("num_target_layers and num_source_layers must be positive.")
    return {
        t: min(num_source_layers - 1, (t * num_source_layers) // num_target_layers)
        for t in range(num_target_layers)
    }


def build_layer_mapping(name: str, num_target_layers: int, num_source_layers: int) -> Dict[int, int]:
    if name == "last_aligned":
        return build_last_aligned_mapping(num_target_layers, num_source_layers)
    if name == "proportional":
        return build_proportional_mapping(num_target_layers, num_source_layers)
    raise ValueError(f"Unsupported mapping: {name}")
