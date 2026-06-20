# VGGT-Omega on CALVIN ABC_D

This workspace evaluates the pretrained `VGGT-Omega-1B-512` checkpoint on
continuous RGB clips reconstructed from the CALVIN `task_ABC_D` dataset.
It reports depth and camera-pose metrics for the static and gripper cameras and
creates input videos, depth-comparison videos, trajectory plots, and aligned
point clouds.

Preliminary smoke-test numbers are in
[EVALUATION_RESULTS.md](EVALUATION_RESULTS.md).

## Dataset interpretation

CALVIN files named `episode_XXXXXXX.npz` contain **one timestep each**. This
pipeline uses the ranges in
`validation/lang_annotations/auto_lang_ann.npy["info"]["indx"]` as video clips.
The ABC_D validation split contains 1,087 language-annotated clips, usually 65
consecutive frames. Training data comes from scenes A/B/C; validation data is
scene D.

The static and gripper cameras are evaluated as separate video streams by
default. They have very different fields of view and resolutions:

| Camera | Native resolution | Vertical FoV |
|---|---:|---:|
| static | 200 x 200 | 10 degrees |
| gripper | 84 x 84 | 75 degrees |

## Metrics

Depth results include raw and per-clip scale-aligned AbsRel, SqRel, RMSE,
RMSE-log, SILog, and delta accuracy. Scale-aligned values are the primary
numbers because multiview reconstruction has a global scale ambiguity.

Pose results include:

- consecutive-frame relative rotation and translation error;
- Sim(3)-aligned absolute trajectory error (ATE) for the moving gripper camera;
- aligned camera orientation error;
- static-camera position and rotation jitter;
- predicted intrinsics/FoV error.

VGGT-Omega predicts its own world frame, so directly comparing its absolute
extrinsic matrix with CALVIN's world-frame matrix would be invalid. The pose
metrics remove this gauge freedom.

## Paths

Defaults:

```text
checkpoint: /scratch/haoming6/ckpt/vggt_omega_1b_512.pt
dataset:    /scratch/haoming6/calvin/dataset/task_ABC_D
VGGT code:  ./vggt-omega
```

The Slurm examples default to `/3d-wam`. Set `PROJECT_ROOT` when the repository
is checked out elsewhere.

## Environment

The existing `ldp` environment already has compatible PyTorch 2.3 and
torchvision 0.18. Install this evaluator and VGGT-Omega without changing that
environment's dependency solver:

```bash
conda activate ldp
cd /3d-wam
bash scripts/setup.sh
```

## 1. Construct CALVIN videos

Small inspection set:

```bash
python -m calvin_vggt_eval.build_videos \
  --dataset-root /scratch/haoming6/calvin/dataset/task_ABC_D \
  --output-root prepared/abc_d_validation \
  --split validation \
  --num-clips 3
```

Full validation set:

```bash
python -m calvin_vggt_eval.build_videos \
  --dataset-root /scratch/haoming6/calvin/dataset/task_ABC_D \
  --output-root prepared/abc_d_validation \
  --split validation \
  --num-clips -1
```

Each clip contains lossless PNG frames used by the model, a per-camera MP4, a
dual-camera MP4, and metadata. This mirrors the official VGGT-Omega demo, which
decodes a video into an ordered image sequence before inference.

## 2. Evaluate

One-clip smoke test:

```bash
python -m calvin_vggt_eval.evaluate \
  --manifest prepared/abc_d_validation/manifest.jsonl \
  --output-root outputs/smoke \
  --num-clips 1 \
  --visualize-every 1
```

Full validation:

```bash
python -m calvin_vggt_eval.evaluate \
  --manifest prepared/abc_d_validation/manifest.jsonl \
  --output-root outputs/abc_d_validation \
  --num-clips -1 \
  --visualize-every 25 \
  --resume
```

Outputs:

```text
metrics.jsonl                 one record per clip and camera
summary.json                  aggregate quantitative results
clips/<clip>/<camera>/
  metrics.json
  comparison.mp4
  camera_motion.gif
  depth_montage.png
  trajectory.png
  pointcloud_gt.ply
  pointcloud_pred_aligned.ply
```

## Slurm

Use `scripts/smoke.slurm` first. If it completes, submit
`scripts/full_validation.slurm`. Override paths and resource values with
environment variables or edit the `#SBATCH` lines for the local cluster.

```bash
sbatch scripts/smoke.slurm
sbatch scripts/full_validation.slurm
```

The published VGGT-Omega memory table reports about 9.66 GB for 50 frames and
13.37 GB for 100 frames at comparable input shape. A 24 GB GPU is therefore a
comfortable target for the default 65-frame clips.

## Regenerate the report animation

After a smoke run with `--save-predictions`, regenerate the dynamic wrist-camera
visualization with:

```bash
python tools/render_wrist_camera_animation.py \
  --manifest prepared/abc_d_validation_smoke/manifest.jsonl \
  --predictions outputs/abc_d_validation_smoke/clips/validation_ann_000000/gripper/predictions.npz \
  --metrics outputs/abc_d_validation_smoke/clips/validation_ann_000000/gripper/metrics.json \
  --output docs/assets/wrist_camera_motion.gif
```

The GIF anchors the first predicted pose to GT and applies the independently
estimated depth scale. It does not fit the complete trajectory, so the visual
comparison reveals whether the predicted wrist motion actually follows the GT
path.
