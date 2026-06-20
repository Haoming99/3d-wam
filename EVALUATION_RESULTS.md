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

#### Scale alignment before evaluation

Scale alignment is performed **before** computing every metric labeled
scale-aligned. For depth, one robust scale is estimated over the complete clip:

```text
s_depth = median(D_gt / D_pred)
D_pred_aligned = s_depth × D_pred
```

The median uses valid positive depth pixels only. For this smoke clip,
`s_depth = 4.7468` for the static camera and `s_depth = 0.5787` for the wrist
camera. Raw metrics are retained only to expose the model's original scale.

### Camera pose

Direct absolute extrinsic comparison is not meaningful because VGGT-Omega and
CALVIN use different world-frame gauges. The evaluator therefore reports:

- consecutive-frame relative pose error (RPE);
- Sim(3)-aligned absolute trajectory error (ATE) for moving cameras;
- globally gauge-aligned camera orientation error;
- position and rotation jitter for the fixed static camera.

For translation RPE, predicted translation increments are multiplied by
`s_depth` before error calculation. Absolute trajectory error is also retained
as a secondary reference metric; for ATE only, the predicted camera centers are
aligned with a full similarity transform:

```text
C_pred_aligned = s_pose × R_align × C_pred + t_align
```

The transform is estimated with Umeyama alignment over the complete camera
trajectory. It removes the arbitrary world-frame scale, rotation, and
translation while preserving the predicted motion.

The motion-following evaluation and animation deliberately do **not** fit the
complete predicted path to GT. They only:

1. place the predicted and GT cameras at the same first pose;
2. rotate the predicted world frame using the first camera orientation;
3. multiply predicted translations by the independently estimated wrist-depth
   scale, `s_depth = 0.5787`.

```text
R_0 = R_gt(0) × R_pred(0)^T
C_motion(t) = C_gt(0) + s_depth × R_0 × (C_pred(t) - C_pred(0))
```

This makes the comparison answer “does the motion go along?” without allowing
a full-trajectory optimization to pull the curves together.

The gripper-camera ground truth is recovered analytically from CALVIN's recorded
TCP pose and fixed URDF transforms. It was checked against PyBullet forward
kinematics with a residual of 1.23 mm and 0.149 degrees.

### Adjustments applied to raw predictions

The report keeps both motion-following and exact-difference metrics. The
adjustment used by each result is:

| Result | Adjustment applied before measurement |
|---|---|
| Raw depth | None |
| Scale-aligned depth | Multiply every predicted depth in the clip by the median depth scale |
| Rotation RPE | None beyond using consecutive relative rotations; global gauge cancels |
| Translation RPE | Multiply predicted relative translations by `s_depth` |
| Motion-following metrics and GIF | Match the first pose and apply `s_depth`; no full-path fitting |
| Start-aligned exact center/orientation errors | Same first-pose and `s_depth` adjustment as the GIF |
| Sim(3)-aligned ATE | Fit one scale, rotation, and translation over the full trajectory |
| Depth-scale-aligned ATE | Fix scale to `s_depth`, then fit one global rotation and translation |
| Gauge-aligned orientation error | Fit one global rotation to the complete orientation sequence |
| Intrinsics/FoV metrics | None |

Thus, the exact-difference numbers remain available, but every one states the
alignment that makes the comparison well-defined.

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

#### Static-camera depth

![Static-camera RGB, ground-truth depth, aligned prediction, and error](docs/assets/static_depth_montage.png)

#### Wrist-camera depth

![Wrist-camera RGB, ground-truth depth, aligned prediction, and error](docs/assets/wrist_depth_montage.png)

### Wrist trajectory motion agreement

These are the primary trajectory-following measurements. They compare motion
direction, timing, and traveled path rather than exact pose coincidence.

| Motion measure | Wrist camera |
|---|---:|
| Mean step-direction difference ↓ | 47.3° |
| Median step-direction difference ↓ | 31.2° |
| Steps within 30° of GT ↑ | 48.4% |
| Steps within 60° of GT ↑ | 71.9% |
| Predicted / GT path-length ratio → 1 | 0.889 |
| Step-speed correlation ↑ | 0.485 |
| Normalized path-progress RMSE ↓ | 0.093 |
| Net-displacement direction difference ↓ | 33.6° |

VGGT-Omega broadly follows the wrist trajectory: it travels a similar total
distance and its progress through the motion is temporally similar. Local
frame-to-frame direction agreement is moderate, with several portions visibly
diverging from the ground-truth curve.

### Exact camera-pose differences

These metrics quantify exact disagreement after the adjustment named in the
metric or in the protocol table above.

| Metric | Static camera | Gripper camera |
|---|---:|---:|
| RPE rotation mean (deg) ↓ | 0.0117 | 0.3526 |
| RPE rotation median (deg) ↓ | 0.0109 | 0.3032 |
| RPE translation mean (m) ↓ | 0.00012 | 0.00450 |
| RPE translation median (m) ↓ | 0.00012 | 0.00378 |
| RPE translation / GT step, mean ↓ | n/a | 0.762 |
| GT mean motion per frame (m) | 0.00000 | 0.00629 |
| First-pose/depth-scale center RMSE (m) ↓ | 0.00025 | 0.0627 |
| First-pose/depth-scale center mean (m) ↓ | 0.00023 | 0.0463 |
| First-pose/depth-scale endpoint error (m) ↓ | 0.00024 | 0.1612 |
| First-pose-aligned orientation mean (deg) ↓ | 0.0686 | 1.5390 |
| Gauge-aligned orientation mean (deg) ↓ | 0.0187 | 1.2946 |
| Predicted center jitter, depth-scaled (m) ↓ | 0.00022 | 0.08967 |
| Predicted rotation jitter mean (deg) ↓ | 0.0686 | 4.0801 |
| Sim(3)-aligned ATE RMSE (m) ↓ | n/a | 0.0368 |
| Depth-scale-aligned ATE RMSE (m) ↓ | n/a | 0.0380 |

The fixed-camera output is stable: its predicted center varies by roughly
0.22 mm after depth scaling. For the moving gripper camera, consecutive
rotations are fairly accurate, while translation is substantially noisier
relative to the small 6.3 mm average inter-frame motion.

#### Static-camera exact trajectory

The static-camera plot uses the depth scale plus one global rigid alignment.
The small residual curve is prediction jitter around a physically fixed camera.

![Static-camera exact aligned trajectory](docs/assets/static_camera_trajectory.png)

#### Wrist-camera exact trajectory

This PNG uses the depth scale plus one best global rigid alignment and therefore
visualizes exact center discrepancy after that adjustment. Unlike the GIF
below, it is an error-oriented visualization rather than a no-path-fit motion
diagnostic.

![Wrist-camera exact aligned trajectory](docs/assets/wrist_camera_trajectory_exact.png)

### Dynamic wrist-camera motion

![CALVIN ground-truth and VGGT-Omega predicted wrist-camera motion](docs/assets/wrist_camera_motion.gif)

The animation shows the synchronized wrist RGB input and both camera
trajectories. Cyan is the CALVIN ground-truth optical camera pose; orange is the
VGGT-Omega pose after anchoring the first pose and applying the independently
estimated wrist-depth scale (`s_depth = 0.5787`). No full-trajectory fitting is
used. The moving pyramids are camera frusta, so the animation visualizes both
camera-center translation and orientation. The faint curves show the complete
trajectories, while the bright curves show motion accumulated up to the
displayed frame. The status line reports instantaneous direction agreement and
normalized progress along each path, not centimeter-level pose difference.

For compact GitHub rendering, the GIF displays every fourth source timestep
plus the final frame. Alignment and metrics still use all 65 consecutive
frames.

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
- `camera_motion.gif`: animated first-pose-anchored, depth-scale-aligned wrist motion;
- `depth_montage.png`: beginning, middle, and final comparison frames;
- `trajectory.png`: ground-truth and aligned camera paths;
- `pointcloud_gt.ply`: colored CALVIN depth point cloud;
- `pointcloud_pred_aligned.ply`: colored VGGT-Omega point cloud;
- `metrics.json`: clip-level quantitative results.

All PNG/GIF report assets from this smoke evaluation are embedded above and
committed under `docs/assets`. Larger MP4, PLY, prediction, and per-clip data
artifacts remain excluded from Git and can be reproduced with the commands in
[README.md](README.md).

## Combined analysis

### 1. Depth structure is much better than raw metric scale

Raw depth is badly scaled for both cameras: static AbsRel is `0.787`, and wrist
AbsRel is `0.842`. After one clip-level scale correction, static AbsRel falls to
`0.029` and wrist AbsRel to `0.119`. The montages support the numerical result:
VGGT-Omega recovers the broad scene layout and object boundaries, particularly
from the static camera, but does not directly recover CALVIN's metric scale.

The wrist result is weaker because its 84×84 source images combine a wide
75-degree FoV, close-range geometry, occlusion, and rapid viewpoint change.
Even so, the aligned wrist depth RMSE is `3.63 cm`, which is useful for scene
shape estimation on this clip.

### 2. Wrist motion broadly follows GT, but translation drifts

The trajectory travels `88.9%` of the GT path length and has low normalized
progress error (`0.093`), so the predicted motion has approximately the right
overall extent and timing. Its final displacement points within `33.6°` of GT,
and `71.9%` of local moves fall within `60°`.

That broad agreement coexists with meaningful exact error. With only the first
pose anchored and the independent depth scale applied, center RMSE is `6.27 cm`
and endpoint error reaches `16.1 cm`. A full Sim(3) fit lowers ATE RMSE to
`3.68 cm`, showing that part of the discrepancy can be absorbed by a global
trajectory alignment, but not all of it. The no-full-fit GIF is therefore the
more honest visualization for the question “does the motion go along?”

### 3. Wrist rotation is substantially better than wrist translation

Mean wrist rotation RPE is only `0.353°`, and first-pose-aligned orientation
error averages `1.54°`. In contrast, mean translation RPE is `4.50 mm` against
only `6.29 mm` of average GT movement per frame. VGGT-Omega follows camera
orientation changes convincingly, while small translational errors accumulate
into visible trajectory drift.

### 4. The fixed static camera is reconstructed consistently

The static camera has approximately `0.25 mm` start-aligned center RMSE and
`0.069°` mean orientation error. Its tiny predicted trajectory is essentially
jitter, not false large-scale motion. This is a useful sanity check that the
pose head can recognize a fixed viewpoint across a changing robot scene.

### 5. Intrinsics are the clearest weakness

The static vertical FoV is predicted as `15.76°` instead of `10°`; the wrist FoV
is predicted as `56.00°` instead of `75°`. These errors can affect both depth
unprojection and pose interpretation. Any downstream use of metric CALVIN
geometry should prefer known CALVIN intrinsics or explicitly calibrate the
predicted focal lengths.

### Overall conclusion

For this single 65-frame clip, VGGT-Omega is promising as a source of
scale-ambiguous scene geometry and qualitative wrist motion. It captures static
depth especially well after scale correction, keeps the fixed camera stable,
and follows the overall wrist path and orientation. It is not yet metrically
reliable: wrist translation accumulates centimeters of drift, raw depth scale
is inconsistent between cameras, and camera FoV estimates are inaccurate.

## Limitations

- One clip cannot characterize task-level or dataset-level performance.
- CALVIN validation clips overlap because different language annotations may
  refer to overlapping frame ranges. Full reporting should therefore include
  both annotation-weighted and unique-frame-aware summaries.
- Full-trajectory alignment can make paths appear closer; this is why the report
  separately provides first-pose/no-full-fit motion metrics and visualization.
- The wrist ground truth is recovered from CALVIN robot state and URDF
  calibration rather than stored directly in each `.npz`.

## Next evaluation

The next run should process all 1,087 validation annotations and report:

- macro averages over clips;
- per-task averages over the 34 CALVIN tasks;
- static versus gripper camera performance;
- confidence-filtered depth metrics;
- bootstrap confidence intervals;
- optional deduplication or stratified sampling for overlapping annotations.
