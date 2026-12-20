# ImiTac

We're testing whether tactile feedback helps a robot learn a contact-rich task from human demonstrations. We'll train ACT and Diffusion Policy (DP) with and without touch, then compare task success rates under the same conditions.

## Task demo

The left Diana7 arm with a PaXini DexH13 hand grasps one of two visually identical boxes, lifts it, and holds it briefly. The **normal (lightweight)** box is set back down on the table, while the **heavier** box is placed into the white carton. Click a preview to open the full 30 FPS MP4.

| Normal / lightweight box (set back down) | Heavier box (placed into carton) |
| --- | --- |
| [![Lightweight box demo](docs/videos/lightweight.gif)](docs/videos/lightweight.mp4) | [![Heavier box demo](docs/videos/heavy.gif)](docs/videos/heavy.mp4) |

## Team assignments

| Person | Policy | Tactile input |
| --- | --- | --- |
| Andreas | ACT | No |
| Joesaku | ACT | Yes |
| Jonathan | DP | No |
| Mario | DP | Yes |

## Run a quick training check

Set up your environment with the [LeRobot installation guide](https://huggingface.co/docs/lerobot/en/installation), then run `pip install 'lerobot[training,diffusion]'`. This example trains for 100 steps on the public PushT dataset to check that data loads and a checkpoint is saved. It uses CUDA.

```bash
policy=act  # Use diffusion for DP.
lerobot-train \
  --dataset.repo_id=lerobot/pusht \
  --policy.type="$policy" \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --batch_size=4 \
  --steps=100 \
  --output_dir="outputs/${policy}-smoke-test"
```

Record each demonstration as one LeRobotDataset v3.0 episode, with tactile readings, robot state, and actions aligned in time. Set `--dataset.repo_id` to our dataset ID and use a fresh output directory. For a local dataset, also set `--dataset.root` to its folder.

Use the same demonstration episodes for all four runs. For the tactile runs, RGB tactile frames can go in `observation.images.tactile`. If the sensor outputs a small vector, append it to `observation.state` and keep the channel order the same during training and on the robot.

## What to read

- [LeRobotDataset v3.0](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) covers how to store and load episodes.
- [ACT training guide](https://huggingface.co/docs/lerobot/en/act) and [Diffusion Policy on PushT](https://huggingface.co/lerobot/diffusion_pusht) show how to get started with each policy.
- [TACT](https://mmurooka.github.io/projects/tactile-imitation-2025/index.html) is an example of adding touch to ACT and testing its effect.
