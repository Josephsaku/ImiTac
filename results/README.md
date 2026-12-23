# ACT with and without tactile feedback

Across 78 held-out demonstrations, ACT with tactile input chose the correct placement direction in **51/78 cases (65.4%)**, compared with **41/78 (52.6%)** for ACT without touch. Nine of the ten additional correct decisions came from heavy boxes in Fold A. In Fold B, ACT with touch predicted a return to the table for all 41 boxes.

| Run | Heavy → carton | Light → table | Overall | Decision curve |
|---|---:|---:|---:|---|
| [Fold A · no touch](act_N_foldA/eval_results.md) | 8/17 | 13/20 | 21/37 (56.8%) | [A comparison](act_N_foldA/decision_accuracy_vs_liftoff.png) |
| [Fold A · touch](act_T_foldA/eval_results.md) | 17/17 | 13/20 | 30/37 (81.1%) | [A with touch](act_T_foldA/decision_accuracy_vs_liftoff.png) |
| [Fold B · no touch](act_N_foldB/eval_results.md) | 0/20 | 20/21 | 20/41 (48.8%) | [B comparison](act_N_foldB/decision_accuracy_vs_liftoff.png) |
| [Fold B · touch](act_T_foldB/eval_results.md) | 0/20 | 21/21 | 21/41 (51.2%) | [B with touch](act_T_foldB/decision_accuracy_vs_liftoff.png) |

## How to read the results

The [offline evaluator](../scripts/eval_offline.py) compares predicted relative arm displacement with the heavy and light reference trajectories learned from training episodes. The primary metric scores the frame before the training trajectories diverge, capped at the annotated branch frame. This measures placement intent. Real-robot execution remains untested.

Swapping in tactile readings from the opposite weight class changed only 3 of 78 decisions. Each recording session contains a single weight class, so session-specific cues may also influence the predictions. The improvement across folds was uneven.

All four runs used the [session splits](../splits.json) and [ACT configurations](../configs/) at commit `f9c3a28`, with seed 1000, batch size 8 and 50,000 training steps. Each fold used its own training episodes for state and action normalization. The constant thumb-tip saturation feature in Fold B used a scale of 1. Image normalization used ImageNet statistics. The owner fields reflect the original configuration assignments.

[All metrics](summary.md) · [CSV](summary.csv) · [Paired outcomes and tactile interventions (中文)](paired.md)

Each run folder contains a Markdown report, JSON metrics with per-episode decisions, and a decision curve. Checkpoint paths identify the evaluated training step. This branch update contains evaluation results only.
