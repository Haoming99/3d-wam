from __future__ import annotations

import gc
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


class VGGTOmegaRunner:
    def __init__(
        self,
        vggt_root: str | Path,
        checkpoint: str | Path,
        device: str = "cuda",
        image_resolution: int = 512,
        preprocess_mode: str = "balanced",
    ) -> None:
        vggt_root = Path(vggt_root).resolve()
        checkpoint = Path(checkpoint).resolve()
        if not vggt_root.is_dir():
            raise FileNotFoundError(f"VGGT-Omega repository not found: {vggt_root}")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"VGGT-Omega checkpoint not found: {checkpoint}")
        if str(vggt_root) not in sys.path:
            sys.path.insert(0, str(vggt_root))

        import torch
        from vggt_omega.models import VGGTOmega
        from vggt_omega.utils.load_fn import load_and_preprocess_images
        from vggt_omega.utils.pose_enc import encoding_to_camera

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch cannot see a GPU")
        self.torch = torch
        self.device = torch.device(device)
        self.image_resolution = image_resolution
        self.preprocess_mode = preprocess_mode
        self.load_and_preprocess_images = load_and_preprocess_images
        self.encoding_to_camera = encoding_to_camera

        print(f"Loading VGGT-Omega checkpoint: {checkpoint}", flush=True)
        model = VGGTOmega().eval()
        try:
            state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except TypeError:
            state_dict = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state_dict)
        del state_dict
        gc.collect()
        self.model = model.to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        print(f"VGGT-Omega ready on {self.device}", flush=True)

    def infer(self, frame_paths: list[str | Path]) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        torch = self.torch
        frame_paths = [str(Path(path)) for path in frame_paths]
        if not frame_paths:
            raise ValueError("At least one frame is required")

        preprocess_start = time.perf_counter()
        images = self.load_and_preprocess_images(
            frame_paths,
            mode=self.preprocess_mode,
            image_resolution=self.image_resolution,
        ).to(self.device)
        preprocess_seconds = time.perf_counter() - preprocess_start

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        inference_start = time.perf_counter()
        with torch.inference_mode():
            predictions = self.model(images)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        inference_seconds = time.perf_counter() - inference_start

        extrinsics, intrinsics = self.encoding_to_camera(
            predictions["pose_enc"],
            predictions["images"].shape[-2:],
        )
        output: dict[str, np.ndarray] = {
            "depth": predictions["depth"][0, ..., 0].detach().float().cpu().numpy(),
            "depth_conf": predictions["depth_conf"][0].detach().float().cpu().numpy(),
            "extrinsics": extrinsics[0].detach().float().cpu().numpy(),
            "intrinsics": intrinsics[0].detach().float().cpu().numpy(),
            "input_images": predictions["images"][0].detach().float().cpu().numpy(),
        }
        image_hw = tuple(int(value) for value in predictions["images"].shape[-2:])
        output["image_hw"] = np.asarray(image_hw, dtype=np.int64)

        peak_memory_gb = 0.0
        if self.device.type == "cuda":
            peak_memory_gb = torch.cuda.max_memory_allocated(self.device) / (1024**3)
        runtime = {
            "preprocess_seconds": preprocess_seconds,
            "inference_seconds": inference_seconds,
            "frames": len(frame_paths),
            "seconds_per_frame": inference_seconds / len(frame_paths),
            "peak_cuda_memory_gb": peak_memory_gb,
        }

        del predictions, images, extrinsics, intrinsics
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return output, runtime
