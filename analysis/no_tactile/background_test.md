# Do the models without touch use the image background? (22 Dec 2026)

Settings: Mario's configs unchanged (50,000 steps, batch 8, seed 1000), trained on an RTX 3070.
ACT: about 1.5 h per fold. DP: 117 and 138 min training, plus about 82 min evaluation per fold.

## Decision accuracy (benchmark metric, just before the movements separate)

| | Heavy correct | Normal correct | Fold A | Fold B | Total |
|---|---|---|---|---|---|
| ACT (act_N) | 5 / 37 (14%) | 33 / 41 (80%) | 18 / 37 | 20 / 41 | **38 / 78 (49%)** |
| DP (dp_N) | 3 / 37 (8%) | 31 / 41 (76%) | 17 / 37 | 17 / 41 | **34 / 78 (44%)** |

At the branch frame: ACT 40 / 78 (51%), DP 38 / 78 (49%).

- Both are at chance level (always answering "normal" gives 41 / 78, 53%). The difference of 4 recordings is too small to call one model better.
- Both say "normal" too often. In fold B neither model recognises any heavy box (0 / 20).

## Border test: do the models use the background?

Robot state and image middle stay the same, only the image border (37% of the pixels) comes from another
recording. Share of "heavy" decisions, range over the four sessions the rest came from:

| Border taken from | ACT fold A | ACT fold B | DP fold A | DP fold B |
|---|---|---|---|---|
| Heavy training session | 94-100% | 100% | 84-99% | 100% |
| Normal training session | 0% | 0% | 0-14% | 0% |

Both models mainly follow the background. In DP fold A the rest of the input has a little more influence than in ACT.

![Border swap example](figures/border_swap_example.png)

*Left and middle: two recordings. Right: state and image centre of one recording with the border of another one.*

## Difference between ACT and DP

- Fold A, heavy boxes: average distance of the score from 0 ("undecided") is 0.08 for ACT and 0.29 for DP.
  This fits the theory that ACT averages and DP commits to one movement. In fold B there is no such
  difference (0.61 ACT, 0.57 DP), so this is only a hint. ACT is scored over 100 steps and DP over 63.
- DP predicts the next arm and hand position more precisely (mean error of the first step, lift to branch:
  0.012 vs. 0.022 rad in fold A, 0.013 vs. 0.024 rad in fold B). Precise movement is not the same as the right decision.

## Checks

- DP uses random noise. A second run with new noise gave the same decision for 37 / 37 (fold A) and 40 / 41 (fold B).
- The border test script reproduces the official ACT scores (max. difference 0.001).

## Limits

- One training run per fold. Offline test only, no robot.
- Edited images are slightly unnatural. We do not know which object in the border matters most.
- We did not run this border test on the models with touch (act_T, dp_T). They get the same images.

Files: `results/act_N_rtx3070/`, `results/dp_N_rtx3070/`, `data/swap_background_*`, `scripts/swap_background.py`.
The benchmark code was not changed.
