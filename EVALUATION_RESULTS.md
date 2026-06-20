# VGGT-Omega Evaluation on CALVIN ABC_D

## Status

This document reports the first end-to-end smoke evaluation of
`VGGT-Omega-1B-512` on CALVIN `task_ABC_D`. It verifies the complete pipeline:

1. reconstruct a continuous clip from CALVIN's per-timestep `.npz` files;
2. create synchronized static-camera and gripper-camera videos;
3. run VGGT-Omega independently on each camera stream;
4. evaluate depth, camera pose, and intrinsics;
5. generate depth videos, trajectory plots, and colored point clouds.

These are **preliminary results from one 65-frame validation clip**, not the
aggregate result over all 1,087 ABC_D validation annotations.

## Evaluated clip

| Field | Value |
|---|---|
| CALVIN split | `task_ABC_D/validation` |
| Annotation | `validation_ann_000000` |
| Task | `open_drawer` |
| Instruction | “open the drawer” |
| Frame IDs | `40` through `104`, inclusive |
| Number of frames | 65 |
| Source recording boundary | `0` through `37,682` |
| Camera streams | static and gripper |
| Model | `VGGT-Omega-1B-512` |
| Input mode | balanced, resolution 512 |
| GPU | NVIDIA A100-SXM4-80GB |

### Continuity verification

The clip is continuous rather than a collection of unrelated observations:

- frame IDs are exactly `40, 41, ..., 104`;
- no source frame is missing;
- all frames lie inside one CALVIN recording range, `[0, 37682]`;
- static and gripper images use the same frame ID at every timestep.

CALVIN's misleadingly named `episode_XXXXXXX.npz` files each hold one timestep.
The sequence is reconstructed using the inclusive ranges in the language
annotations.

## Metric protocol

### Depth

VGGT-Omega reconstructs geometry up to a global scale. We therefore report:

- **raw** depth metrics, which expose the checkpoint's uncalibrated scale;
- **scale-aligned** metrics after applying one robust median scale per clip.

The scale-aligned results are the primary geometry measurements. Valid pixels
exclude non-finite values and pixels at the camera far plane.

### Camera pose

Direct absolute extrinsic comparison is not meaningful because VGGT-Omega and
CALVIN use different world-frame gauges. The evaluator therefore reports:

- consecutive-frame relative pose error (RPE);
- Sim(3)-aligned absolute trajectory error (ATE) for moving cameras;
- globally gauge-aligned camera orientation error;
- position and rotation jitter for the fixed static camera.

The gripper-camera ground truth is recovered analytically from CALVIN's recorded
TCP pose and fixed URDF transforms. It was checked against PyBullet forward
kinematics with a residual of 1.23 mm and 0.149 degrees.

## Quantitative results

### Depth prediction

| Camera | Alignment | AbsRel ↓ | RMSE (m) ↓ | SILog ↓ | δ1 ↑ | δ2 ↑ | δ3 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| static | raw | 0.7874 | 3.3916 | 3.8781 | 0.0000 | 0.0000 | 0.0000 |
| static | scale-aligned | **0.0292** | **0.1929** | **3.8781** | **0.9992** | **1.0000** | **1.0000** |
| gripper | raw | 0.8416 | 0.2955 | 15.1603 | 0.0026 | 0.0245 | 0.7077 |
| gripper | scale-aligned | **0.1193** | **0.0363** | **15.1603** | **0.9145** | **0.9657** | **0.9939** |

Additional scale-aligned depth values:

| Camera | Median scale | MAE (m) ↓ | Median error (m) ↓ | RMSE-log ↓ |
|---|---:|---:|---:|---:|
| static | 4.7468 | 0.1339 | 0.0780 | 0.0397 |
| gripper | 0.5787 | 0.0282 | 0.0240 | 0.1599 |

The static stream is geometrically strong after resolving scale. The gripper
stream is harder: its native input is only 84×84, has a 75-degree FoV, and
contains rapid viewpoint change and close-range occlusion.

### Camera pose prediction

| Metric | Static camera | Gripper camera |
|---|---:|---:|
| RPE rotation mean (deg) ↓ | 0.0117 | 0.3526 |
| RPE rotation median (deg) ↓ | 0.0109 | 0.3032 |
| RPE translation mean (m) ↓ | 0.00012 | 0.00450 |
| RPE translation median (m) ↓ | 0.00012 | 0.00378 |
| GT mean motion per frame (m) | 0.00000 | 0.00629 |
| Predicted center jitter, depth-scaled (m) ↓ | 0.00022 | 0.08967 |
| Predicted rotation jitter mean (deg) ↓ | 0.0686 | 4.0801 |
| Sim(3)-aligned ATE RMSE (m) ↓ | n/a | 0.0368 |
| Depth-scale-aligned ATE RMSE (m) ↓ | n/a | 0.0380 |

The fixed-camera output is stable: its predicted center varies by roughly
0.22 mm after depth scaling. For the moving gripper camera, consecutive
rotations are fairly accurate, while translation is substantially noisier
relative to the small 6.3 mm average inter-frame motion.

### Camera intrinsics

| Camera | GT vertical FoV | Predicted vertical FoV | Mean FoV error ↓ | Mean `fy` relative error ↓ |
|---|---:|---:|---:|---:|
| static | 10.0° | 15.76° | 5.76° | 0.3681 |
| gripper | 75.0° | 56.00° | 19.00° | 0.4437 |

Intrinsics are a clear weakness in this clip, especially for the low-resolution
gripper camera.

### Runtime

| Camera | Inference time | Seconds/frame | Peak allocated CUDA memory |
|---|---:|---:|---:|
| static | 10.52 s | 0.1619 | 10.82 GB |
| gripper | 3.40 s | 0.0523 | 10.82 GB |

Both square streams are resized to the same model resolution. The static stream
ran first, so its timing includes CUDA/kernel warm-up; these two single-run
timings should not be interpreted as a camera-dependent throughput benchmark.

## Visual outputs produced by the evaluator

For every visualized clip and camera, the pipeline writes:

- `comparison.mp4`: RGB, ground-truth depth, aligned prediction, and error;
- `depth_montage.png`: beginning, middle, and final comparison frames;
- `trajectory.png`: ground-truth and aligned camera paths;
- `pointcloud_gt.ply`: colored CALVIN depth point cloud;
- `pointcloud_pred_aligned.ply`: colored VGGT-Omega point cloud;
- `metrics.json`: clip-level quantitative results.

Large generated artifacts are intentionally excluded from Git. They can be
reproduced with the commands in [README.md](README.md).

## Interpretation and limitations

- The model captures static-scene depth very well after scale alignment on this
  example.
- Gripper-camera depth remains useful but degrades under low resolution,
  occlusion, and wide FoV.
- Static-camera pose is stable, while gripper translation has visible drift.
- Predicted focal length/FoV is inaccurate for both CALVIN cameras.
- One clip cannot characterize task-level or dataset-level performance.
- CALVIN validation clips overlap because different language annotations may
  refer to overlapping frame ranges. Full reporting should therefore include
  both annotation-weighted and unique-frame-aware summaries.

## Next evaluation

The next run should process all 1,087 validation annotations and report:

- macro averages over clips;
- per-task averages over the 34 CALVIN tasks;
- static versus gripper camera performance;
- confidence-filtered depth metrics;
- bootstrap confidence intervals;
- optional deduplication or stratified sampling for overlapping annotations.
