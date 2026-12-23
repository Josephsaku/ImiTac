# What do the models without touch really learn?

- **Topic:** image and pose shortcuts in the ACT and Diffusion Policy models without tactile input
- **Responsible:** Andreas
- **Date:** 23 Dec 2026, offline evaluation only

## Main findings

1. **Both models without touch are at chance level on unseen sessions.** ACT 38 / 78 (49%), Diffusion Policy 34 / 78 (44%).
   Always answering "normal" would give 41 / 78 (53%).
2. **They mainly follow the image background, not the box.** If only the image border is replaced by the border from a training
   session, the decision mostly follows that session. Each session contains only one box type, so recognising
   the session is enough during training. See [background_test.md](background_test.md).
3. **Covering the image does not repair this.** With a covered border the model still recognises the session from the
   image centre. Without any image it uses the arm posture, which already differs before the lift. The scores are 53% and 59%, inside
   the range of normal `act_N` runs in the group (49% to 60%), so this is not an improvement.
   See [covered_image.md](covered_image.md).
4. **We found no other method that we expect to fix this with the current recordings.** See [literature.md](literature.md) for
   16 sources and the ideas we checked.

## What this means for the models with touch

- A higher score with touch does not prove that touch was used, because these models get the same images and joint angles.
- Lau's results (branch `Lau`) fit this: `act_T` reaches 51 / 78 (65%), but swapping in the touch values of the other box type changes
  only 3 of 78 decisions. Of its 51 correct decisions at the branch frame, 48 were already fixed before the lift, when the weight
  cannot be felt yet.
- Mario's touch-only estimator (branch `tactile-cond`) reaches 73 / 78 (94%), so the touch data seems to contain useful information.
- **Suggested next test:** ACT with and without touch, both without image, plus the swap test on the touch values.
- **For new recordings:** mix heavy and normal boxes in random order within each session.

## Folder

| Path | Content |
|---|---|
| `data/` | Printed output and numbers of every check |
| `results/` | Evaluation reports of the four runs with a covered image (`all` = no image, `border` = border hidden) |
| `figures/` | Example images |
| `scripts/` | All scripts, run from the repository root |

## Run it again

The scripts need the dataset in `processed/`. Checks that load a model also need its checkpoint in `outputs/train/<run>` or
`outputs/cover/train/<run>`. Checkpoints are not in the repository because of their size.

```bash
# Train and evaluate ACT without image (use "border" to hide only the border)
python analysis/no_tactile/scripts/cover_image.py train --cover all --config configs/act_N_foldA.json \
  --local-data --device cuda --output-dir outputs/cover/train/act_N_foldA_cover_all
python analysis/no_tactile/scripts/cover_image.py eval --cover all --config configs/act_N_foldA.json \
  --checkpoint outputs/cover/train/act_N_foldA_cover_all/checkpoints/last/pretrained_model \
  --out-dir analysis/no_tactile/results/act_N_foldA_cover_all --local-data --device cuda

# Compare with the full image, then test which input the model uses
python analysis/no_tactile/scripts/compare_cover.py
python analysis/no_tactile/scripts/check_cover.py all foldA
python analysis/no_tactile/scripts/swap_background.py act_N foldA
```
