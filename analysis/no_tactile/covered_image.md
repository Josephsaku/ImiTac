# Trying to fix the image shortcut without new recordings (22 Dec 2026)

**Problem.** Our ACT model without touch decides from the image background instead of the box
(see `background_test.md`). Every recording session contains only one box type, so recognising the session
is enough to be 100% correct in training.

**Question.** Can we remove this shortcut with the recordings we already have?

**Short answer.** Not completely. Covering the background is not enough. Removing the whole image removes the
image shortcut, but the arm posture is a second hint, and accuracy is not reliably better than guessing.

## What we tried

Four new ACT trainings (two variants, two folds). Only the image input was changed. Data, seed (1000),
50,000 steps and batch size 8 are the same as before.

1. **Border covered:** top 22%, left 10% and right 10% hidden (37% of the pixels: chairs, feet, monitor).
2. **No image:** the whole image hidden. The model only gets the 11 joint angles.

We checked first that hidden pixels have exactly zero effect on the output.

## Results (benchmark metric, just before the movements separate)

| | Fold A heavy | Fold A normal | Fold B heavy | Fold B normal | Total |
|---|---|---|---|---|---|
| Full image (before) | 5 / 17 | 13 / 20 | 0 / 20 | 20 / 21 | 38 / 78 (49%) |
| Border covered | 6 / 17 | 14 / 20 | 0 / 20 | 21 / 21 | 41 / 78 (53%) |
| No image | 10 / 17 | 17 / 20 | 2 / 20 | 17 / 21 | 46 / 78 (59%) |

- At the branch frame: 40, 45 and 49 of 78.
- Always answering "normal" would give 41 / 78 (53%).
- No image vs. full image: 15 recordings newly correct, 7 newly wrong (exact McNemar test, p = 0.13).
  This can be chance. The test also treats recordings as independent, although there are only 4 sessions.
- The gain comes only from fold A (18 to 27 of 37). In fold B it went from 20 to 19 of 41.
  Fold A alone (73%) must not be reported as the result.

### Comparison with the other act_N runs in the group (23 Dec)

Mario trained the same act_N (full image) with three seeds (branch `tactile-cond`, `analysis/REPORT_COND.md`, same data, split
and ACT metric): 56%, 60% and 58%, mean 58%. Our run with the same seed as his first one gave 49% on different
hardware. Lau's run (branch `Lau`) gave 53% (41 / 78). So single runs differ by up to about 10 points, and our 59% without image is **not better** than his models with
the full image. The step from 49% to 59% must not be presented as an improvement.

## Why covering the border did not work

The rest of the image still shows which session it is. We gave the test recordings the visible image centre of a
training session and kept their own robot state:

| Image centre taken from | Fold A: says "heavy" | Fold B: says "heavy" |
|---|---|---|
| Heavy training session | 97-100% | 100% |
| Normal training session | 0% | 0% |

The model still follows the session, now through the centre. A simple classifier (`probe_regions.py`) agrees: with
only hand and box visible, also in grey with equal brightness, it separates the two training sessions with 95-100%.
So we did not train further crops or a grey version: the hint is still in these images.

## What the model without image uses

It uses the arm posture. Arm and hand were already placed slightly differently **before the lift**, in both session
pairs (for example arm joint 4: 127-129 degrees for heavy, 125 degrees for normal, last frame before the lift).
The box is still on the table then, so this is not a measurement of the weight during lifting.
This difference was already documented by the team in `AGENTS.md`. New is the test that the model uses it.

We replaced single joint angles by those of the other box type (test recordings):

| Replaced | Fold A: heavy / normal boxes called "heavy" | Fold B: heavy / normal boxes called "heavy" |
|---|---|---|
| Nothing | 59% / 15% | 10% / 19% |
| Arm joint 4 | 53% / 46% | 12% / 29% |
| Arm joint 6 | 44% / 47% | 66% / 6% |
| Finger joint 5 | 59% / 15% | 10% / 19% |
| All three | 35% / 62% | 51% / 10% |

- Arm joints 4 and 6 change the decision, the finger joint does not.
- In fold B joint 6 works in the wrong direction. The posture rule learned there does not carry over to new sessions.
- In fold A, 21 of the 24 recordings that are correct at the branch were already decided before the lift. In fold B 9 of 25.

Mario's pose-only check (branch `tactile-cond`, `scripts/pose_baseline.py`) points the same way: the arm and hand pose at the
start of the grasp already gives the right class in 67 of 78 recordings (86%).

Without the image, fold B is still at 19 / 41. So the image shortcut alone does not explain why fold B fails. The cause is
still open.

We do not know why the posture differs. Possible reasons: the box was grasped differently because its weight was
known, or the setup was slightly different that day.

## What this means for the project

- The image shortcut comes from how the data was recorded. We found no way to repair it by editing images alone.
- The models with touch get the same images and joint angles. A good score there does not prove that touch was used.
  A fairer comparison is **touch vs. no touch, both without image**, plus the same replacement test on the touch values.
- For new recordings: mix heavy and normal boxes in random order within each session, and if possible do not tell
  the operator which box it is.

## Limits

- One training run per variant and fold. Another seed could change the numbers.
- Only ACT was trained with a covered image, not Diffusion Policy.
- Without an image the model cannot see where the box is. Offline test only, no robot.
- Replaced inputs are slightly unnatural combinations.

Files: `scripts/` (start with `cover_image.py`), numbers in `data/`, evaluation reports in `results/`.
The benchmark code and the original results were not changed.
