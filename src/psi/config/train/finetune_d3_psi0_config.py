"""D3 absolute actions at 40 Hz for the native Psi0 finetuning trainer."""
import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field

from psi.config import transform as pt
from psi.config.config import LaunchConfig
from psi.config.data_lerobot import LerobotDataConfig
from psi.config.model_psi0 import Psi0ModelConfig


CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


class D3Repack(pt.LerobotRepackTransform):
    dataset_name: Literal["d3"] = "d3"

    def delta_timestamps(self, fps):
        if fps != 40:
            raise ValueError(f"D3 requires 40 Hz, got {fps} Hz")
        # A camera without a temporal query is returned as the current CHW frame.
        return {"action": [i / fps for i in range(40)]}

    def __call__(self, data, **kwargs):
        state = np.asarray(data["observation.state"], dtype=np.float32)
        actions = np.asarray(data["action"], dtype=np.float32)
        if state.shape != (55,) or actions.shape != (40, 55):
            raise ValueError(f"Unexpected D3 state/action shapes: {state.shape}, {actions.shape}")
        if not np.isfinite(state).all() or not np.isfinite(actions).all():
            raise ValueError("Non-finite D3 state or target")
        images = [pt.pt_to_pil(data[f"observation.images.{cam}"], normalized=False) for cam in CAMERAS]
        return {"dataset": "d3", "observations": images, "states": state[None], "actions": actions,
                "actions_mask": np.ones_like(actions, dtype=bool), "instruction": data["task"]}


class D3Field(pt.ActionStateTransform):
    stat_path: str = "meta/d3_psi0_bounds.json"
    stat_state_key: Literal["observation.state"] = "observation.state"
    normalize_state: Literal[True] = True
    use_norm_mask: Literal[False] = False
    yaw_sincos: Literal[False] = False
    action_norm_type: Literal["bounds"] = "bounds"

    def model_post_init(self, context):
        # A saved run already carries its own bounds; never overwrite them at deployment.
        if self.action_min is None and Path(self.stat_path).is_absolute():
            super().model_post_init(context)

    def check_bounds(self):
        for name in ("state", "action"):
            lo = np.asarray(getattr(self, name + "_min"), dtype=np.float32)
            hi = np.asarray(getattr(self, name + "_max"), dtype=np.float32)
            if (lo.shape != (55,) or hi.shape != (55,) or not np.isfinite(lo).all()
                    or not np.isfinite(hi).all() or (hi < lo).any()):
                raise ValueError(f"Expected 55 finite D3 {name} bounds from the training split")


class D3Transforms(pt.DataTransform):
    repack: D3Repack = Field(default_factory=D3Repack)
    field: D3Field = Field(default_factory=D3Field)
    model: pt.Psi0ModelTransform = Field(default_factory=lambda: pt.Psi0ModelTransform(
        resize=pt.ResizeImage(size=(240, 320)), center_crop=pt.CenterCrop(size=(240, 320)), img_aug=True
    ))


class D3Data(LerobotDataConfig):
    transform: D3Transforms = Field(default_factory=D3Transforms)

    def __call__(self, split="train", **kwargs):
        self.transform.field.check_bounds()
        repos = self.train_repo_ids if split == "train" else self.val_repo_ids
        for repo in repos:
            info = json.loads((Path(self.root_dir) / repo / "meta/info.json").read_text())
            self.transform.repack.delta_timestamps(info["fps"])
        return super().__call__(split, **kwargs)


class D3Model(Psi0ModelConfig):
    odim: Literal[55] = 55
    action_dim: Literal[55] = 55
    action_chunk_size: Literal[40] = 40
    action_exec_horizon: Literal[40] = 40
    observation_horizon: Literal[1] = 1
    n_cams: Literal[3] = 3
    n_conditions: int = 0
    # HUMANO and the pad36 baseline use the original x * scale + shift output layer.
    final_layer_norm: bool = False
    view_feature_dim: int = 2048
    resize_d3_action_head: Literal[True] = True
    tune_vlm: Literal[False] = False
    tune_mm_llm: Literal[False] = False
    tune_mm_mlp: Literal[False] = False
    tune_mm_vision: Literal[False] = False


class DynamicLaunchConfig(LaunchConfig):
    model: D3Model = Field(default_factory=D3Model)
    data: D3Data
