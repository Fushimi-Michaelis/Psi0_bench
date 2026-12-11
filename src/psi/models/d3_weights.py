"""Warm-start a D3 action head from a pretrained Psi0 action head."""


def resize_d3_projections(source, target):
    """Keep shared coordinates and the target initializer on newly added coordinates."""
    axes = {
        "action_proj_in.ac_proj.0.weight": (0, 1),
        "action_proj_in.ac_proj.0.bias": (0,),
        "action_proj_in.ac_proj.2.weight": (1,),
        "action_proj_out.linear.weight": (0,),
        "action_proj_out.linear.bias": (0,),
        "obs_proj._obs_proc.1.weight": (1,),
        "action_proj_in.dec_pos": (0,),
    }
    missing = axes.keys() - source.keys()
    if missing:
        raise ValueError(f"Pretrained action head is missing D3 projection parameters: {sorted(missing)}")
    result = dict(source)
    for name, allowed in axes.items():
        src, dst = source[name], target[name]
        if src.shape == dst.shape:
            continue
        if src.ndim != dst.ndim or any(
            a != b and dim not in allowed for dim, (a, b) in enumerate(zip(src.shape, dst.shape))
        ):
            raise ValueError(f"Incompatible hidden dimension for {name}: {src.shape} -> {dst.shape}")
        overlap = tuple(slice(0, min(a, b)) for a, b in zip(src.shape, dst.shape))
        merged = dst.detach().clone()
        merged[overlap].copy_(src[overlap])
        result[name] = merged
    return result
