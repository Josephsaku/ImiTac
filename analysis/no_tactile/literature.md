# Can the no-touch result be improved further? Literature and checks (23 Dec 2026)

**Short answer.** We found no further method that we expect to improve the no-touch result honestly with the current
recordings. The two boxes look the same, so removing false hints can make the test fairer, but it cannot add the
missing information about the weight. A no-touch model near 50% is the expected baseline.

## 1. Sources for what we already did

| Our step | Source | What the source shows |
|---|---|---|
| Naming the problem "shortcut learning" | [1] Geirhos et al. 2020 | Shortcuts are rules that work on the usual test but fail under new conditions |
| The model recognises the session, not the box | [2] Zech et al. 2018 | X-ray networks recognised the hospital in more than 99.9% of images; when hospitals had different pneumonia rates, good internal results did not carry over |
| The same problem in robot learning | [3] Xing et al. 2025 | Little variety inside each sub-dataset and big differences between them cause shortcuts in robot policies |
| Testing image background separately | [4] Xiao et al. 2020 | Image models reach clearly useful accuracy from the background alone |
| Taking inputs away can help | [5] de Haan et al. 2019 | In imitation learning, more input information can give worse performance |
| The model relies on the arm posture | [6] Zhao J. et al. 2025 | Policies rely too much on the robot state. They removed the state, we removed the image. Their setup differs (wrist cameras, relative actions) |
| Testing on unseen sessions | [7] Soneson et al. 2014 | If groups and recording batches are mixed up, normal cross-validation is strongly biased |
| Reporting uncertainty | [8] Kress-Gazit et al. 2024 | Robot learning papers should add statistics and failure descriptions, not only a success rate |

Models: ACT [9], Diffusion Policy [10].

**Why editing the data cannot fully repair it.** Soneson et al. [7] describe our case: when batch and group are identical,
correction cannot keep the group information separate from the batch effect. In each of our folds the two training
sessions are exactly the two classes, so "session" and "box type" are the same thing for the model.

## 2. Further ideas we checked (no new policy training)

| Idea | Source | Our check | Result |
|---|---|---|---|
| Random or swapped backgrounds in training | [11] GreenAug, [12] RoboEngine, [3] | `probe_regions.py` | Works in these papers for new scenes. In our data hand + box alone still separate the training sessions with 95-100%. Even a perfect version only removes a false hint |
| Train on 3 sessions instead of 2 | [3], [13] (more variety) | `probe_leave_one_out.py` | No gain for a simple classifier: full image 71% to 67%, joint angles 76% to 71% |
| Weight from the arm's position error (command minus measured) | [14] Lao et al. 2021 | `probe_tracking*.py`, `check_delay.py` | Not usable across our sessions, see below |
| Give the model past movement (speed) | [15] Wen et al. 2020 | `probe_tracking.py` | 98% in fold B, but only at +15 to +28 frames. This is probably the operator already moving differently, so the model would copy the person and not sense the weight |
| Noise on the joint angles | [6] | not trained | Would weaken the posture hint. We expect a fairer result, not a higher one |

A simple linear classifier on the joint angles reaches 76% balanced accuracy on unseen sessions. So the number could
probably be pushed up, but through the arm posture before the lift, not through the weight.

### The position error idea in detail

This is the only idea with a physical reason to work without touch: a heavier load pulls the arm further away from its
commanded position. Lao et al. [14] estimate mass this way, but with a standing arm and many measured poses.

- **New finding:** the arm follows its command after about 3 frames (0.10 s) on 18 Dec, but after about 8 frames (0.27 s)
  in all three sessions of 19 Dec. Mario's report (branch `tactile-cond`)
  says that heavy_dec18 was recorded with an older recorder, which may explain it.
- Because of this, a classifier trained on one fold fails on the other (43-58% in fold B with the speed part removed), and
  in fold A it is already 85-98% correct before the lift, when the weight cannot act yet.
- Only within 19 Dec, delay removed: arm joint 4 deviates about 0.2 to 0.6 degrees more with the heavy box after the lift
  than with the normal box. This fits the theory, but it is one heavy session, so it could also be a session difference.

**Conclusion:** interesting for a new dataset, not provable with this one.

## 3. Why the arm posture may differ before the lift

Johansson and Westling [16] showed that people prepare their grip for the weight they expect from the previous lift. If the
operator knew which box came next, a different grasp would be plausible. This is only a possible explanation. The study is
about finger forces in humans, not about teleoperated robots.

## 4. What we recommend

1. Keep the no-touch models as an honest baseline.
2. Compare touch and no touch **both without image**, plus the replacement test on the touch values.
3. New recordings, if ever possible: random order of both boxes within each session, same robot settings every day,
   operator does not know the box. Xing et al. [3] report that extra data connecting two separate sub-datasets removed the
   shortcut in their robot experiment.

## Sources

1. Geirhos et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence* 2, 665-673. https://doi.org/10.1038/s42256-020-00257-z
2. Zech et al. (2018). Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs. *PLOS Medicine* 15, e1002683. https://doi.org/10.1371/journal.pmed.1002683
3. Xing et al. (2025). Shortcut Learning in Generalist Robot Policies: The Role of Dataset Diversity and Fragmentation. CoRL 2025. https://arxiv.org/abs/2508.06426
4. Xiao et al. (2020). Noise or Signal: The Role of Image Backgrounds in Object Recognition. ICLR 2021. https://arxiv.org/abs/2006.09994
5. de Haan, Jayaraman, Levine (2019). Causal Confusion in Imitation Learning. NeurIPS 2019. https://arxiv.org/abs/1905.11979
6. Zhao J. et al. (2025). Do You Need Proprioceptive States in Visuomotor Policies? Preprint. https://arxiv.org/abs/2509.18644
7. Soneson, Gerster, Delorenzi (2014). Batch Effect Confounding Leads to Strong Bias in Performance Estimates Obtained by Cross-Validation. *PLOS ONE* 9, e100335. https://doi.org/10.1371/journal.pone.0100335
8. Kress-Gazit et al. (2024). Robot Learning as an Empirical Science: Best Practices for Policy Evaluation. Preprint. https://arxiv.org/abs/2409.09491
9. Zhao T. Z. et al. (2023). Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT). https://arxiv.org/abs/2304.13705
10. Chi et al. (2023). Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. RSS 2023. https://arxiv.org/abs/2303.04137
11. Teoh et al. (2024). Green Screen Augmentation Enables Scene Generalisation in Robotic Manipulation. Preprint. https://arxiv.org/abs/2407.07868
12. Yuan et al. (2025). RoboEngine: Plug-and-Play Robot Data Augmentation. Preprint. https://arxiv.org/abs/2503.18738
13. Gao et al. (2024). Efficient Data Collection for Robotic Manipulation via Compositional Generalization. RSS 2024. https://arxiv.org/abs/2403.05110
14. Lao et al. (2021). A Learning-Based Approach for Estimating Inertial Properties of Unknown Objects from Encoder Discrepancies. Preprint. https://arxiv.org/abs/2104.09858
15. Wen et al. (2020). Fighting Copycat Agents in Behavioral Cloning from Observation Histories. NeurIPS 2020. https://arxiv.org/abs/2010.14876
16. Johansson, Westling (1988). Coordinated isometric muscle commands adequately and erroneously programmed for the weight during lifting task with precision grip. *Experimental Brain Research* 71. https://doi.org/10.1007/BF00247522

Checked on 23 Dec 2026: title and authors on the original page or in the journal database for all sources. Content read
as abstract, for [3], [6], [7], [8] and [14] also parts of the text. For [16] we only checked the reference and
read how later papers describe it. Read a source yourself before quoting it in the report.
