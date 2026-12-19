# ImiTac Gruppenexperimente: Gemeinsame Trainings- und Evaluierungsbasis

Alle 4 Experimente laufen mit **`lerobot==0.7.1`** auf identischen Episoden, Frames, Videos (`320×180`, 30 FPS) und Actions (`11-dim`) sowie identischem Session-Split (`splits.json`). Innerhalb jeder Modellfamilie sind alle Hyperparameter zwischen `T` (mit Tactile) und `N` (ohne Tactile) identisch — nur der Datensatz unterscheidet sich.

> **Wichtiger Hinweis zur Vergleichbarkeit:**
> **Entscheidungszeitpunkt (`decision_time_rel_liftoff`) nur innerhalb derselben Modellfamilie vergleichen** (`act_T` vs. `act_N`, `dp_T` vs. `dp_N`)! ACT (`chunk_size=100`, `n_obs_steps=1`) und Diffusion Policy (`horizon=64`, `n_action_steps=32`, `n_obs_steps=2`) haben unterschiedliche Vorhersagehorizonte und Beobachtungsfenster.

---

## Übersicht: Datensätze, Splits & Version

- **Branch:** `policy-tactile-common`
- **LeRobot-Version:** `lerobot==0.7.1` (für Training: Extra `lerobot[dataset,diffusion,training]==0.7.1`)
- **Ohne Tactile (`state: 11-dim`, `action: 11-dim`):** `Mario12355/dexh13_box_weight_notactile` (lokal: `processed/box_notactile`)
- **Mit Tactile (`state: 34-dim = 11 + 23`, `action: 11-dim`):** `Mario12355/dexh13_box_weight_tactile` (lokal: `processed/box_tactile_modules25`)
- **Session-Split (`splits.json`, 78 Episoden):**
  - **`foldA`:** Train = `heavy_dec19` + `normal_dec19_b` (41 Eps) · Test = `heavy_dec18` + `normal_dec19_a` (37 Eps)
  - **`foldB`:** Train = `heavy_dec18` + `normal_dec19_a` (37 Eps) · Test = `heavy_dec19` + `normal_dec19_b` (41 Eps)
- **Gemeinsame Trainingsparameter:** `seed=1000`, `steps=50000`, `batch_size=8`, `save_freq=25000`, `log_freq=200`. Bei Diffusion Policy ist `crop_shape=[160, 288]` (~89 % × 90 % von `180×320`).
- **Metadaten für Eval:** `processed/episodes.csv` (falls lokal nicht vorhanden, aus `extras/episodes.csv` im HF-Repo laden und per `--episodes-csv` übergeben).

### Smoke-Test (lokal auf CPU) & grobe L20-GPU-Schätzung

Gemessen lokal auf CPU (Intel i7-1260P, keine GPU, `steps=1..2`, `batch_size=2`):

| Familie | Parameter | Gemessen CPU (`bs=2`) | Peak RSS (CPU) | Geschätzte Zeit pro Run auf NVIDIA L20 (`50.000` Steps, `bs=8`) |
|---|---:|---:|---:|---|
| **ACT** (`act_T_foldA`) | 52M | `1,12 s/Step` (reiner Update-Step; `29,95 s` inkl. Start für 2 Steps) | `~1,7 GB` | **ca. 1–2 h** *(grobe Schätzung; nicht auf L20 gemessen)* |
| **Diffusion Policy** (`dp_T_foldA`) | 265M | `15,15 s/Step` (reiner Update-Step; `26,98 s` inkl. Start für 2 Steps) | `~4,9 GB` | **ca. 4–8 h** *(grobe Schätzung; nicht auf L20 gemessen)* |

Alle 8 Runs lassen sich als Slurm-Array starten:
```bash
sbatch scripts/run_all_slurm.sh                 # alle 8 Runs (0-7)
sbatch --array=0,1 scripts/run_all_slurm.sh     # z. B. nur act_T (Fold A/B)
USE_LOCAL_DATA=1 sbatch scripts/run_all_slurm.sh
```

---

## Gemeinsame `uv`-Präfixe (auf GPU-Server)

```bash
TRAIN_RUN='uv run --no-project --with lerobot[dataset,diffusion,training]==0.7.1 --with av>=14.0 --with datasets==5.2.0 python -u'
EVAL_RUN='uv run --no-project --with lerobot[dataset,diffusion,training]==0.7.1 --with av>=14.0 --with datasets==5.2.0 --with matplotlib python -u'
```

*(Mit `--local-data` werden stattdessen `processed/box_notactile` bzw. `processed/box_tactile_modules25` verwendet.)*

---

## 1. Andreas — ACT ohne Tactile (`act_N`)

**Datensatz laden (HF):**
```bash
python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; LeRobotDataset('Mario12355/dexh13_box_weight_notactile', revision='v3.0')"
```

**Training Fold A & Fold B:**
```bash
$TRAIN_RUN scripts/train_from_config.py --config configs/act_N_foldA.json --device cuda
$TRAIN_RUN scripts/train_from_config.py --config configs/act_N_foldB.json --device cuda
```

**Offline-Evaluation Fold A & Fold B:**
```bash
$EVAL_RUN scripts/eval_offline.py --config configs/act_N_foldA.json \
  --checkpoint outputs/train/act_N_foldA/checkpoints/last/pretrained_model \
  --out-dir results/act_N_foldA --device cuda

$EVAL_RUN scripts/eval_offline.py --config configs/act_N_foldB.json \
  --checkpoint outputs/train/act_N_foldB/checkpoints/last/pretrained_model \
  --out-dir results/act_N_foldB --device cuda
```

**Ergebnis-Ordner:** `results/act_N_foldA/` und `results/act_N_foldB/` (`eval_results.json`, `eval_results.md`, `decision_accuracy_vs_liftoff.png`).

---

## 2. Joesaku — ACT mit Tactile (`act_T`)

**Datensatz laden (HF):**
```bash
python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; LeRobotDataset('Mario12355/dexh13_box_weight_tactile', revision='v3.0')"
```

**Training Fold A & Fold B:**
```bash
$TRAIN_RUN scripts/train_from_config.py --config configs/act_T_foldA.json --device cuda
$TRAIN_RUN scripts/train_from_config.py --config configs/act_T_foldB.json --device cuda
```

**Offline-Evaluation Fold A & Fold B (inkl. Tausch-Tests & T-vs-N-Plot):**
```bash
$EVAL_RUN scripts/eval_offline.py --config configs/act_T_foldA.json \
  --checkpoint outputs/train/act_T_foldA/checkpoints/last/pretrained_model \
  --out-dir results/act_T_foldA --device cuda \
  --compare-json results/act_N_foldA/eval_results.json

$EVAL_RUN scripts/eval_offline.py --config configs/act_T_foldB.json \
  --checkpoint outputs/train/act_T_foldB/checkpoints/last/pretrained_model \
  --out-dir results/act_T_foldB --device cuda \
  --compare-json results/act_N_foldB/eval_results.json
```

**Ergebnis-Ordner:** `results/act_T_foldA/` und `results/act_T_foldB/`.

---

## 3. Jonathan — Diffusion Policy ohne Tactile (`dp_N`)

**Datensatz laden (HF):**
```bash
python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; LeRobotDataset('Mario12355/dexh13_box_weight_notactile', revision='v3.0')"
```

**Training Fold A & Fold B:**
```bash
$TRAIN_RUN scripts/train_from_config.py --config configs/dp_N_foldA.json --device cuda
$TRAIN_RUN scripts/train_from_config.py --config configs/dp_N_foldB.json --device cuda
```

**Offline-Evaluation Fold A & Fold B:**
```bash
$EVAL_RUN scripts/eval_offline.py --config configs/dp_N_foldA.json \
  --checkpoint outputs/train/dp_N_foldA/checkpoints/last/pretrained_model \
  --out-dir results/dp_N_foldA --device cuda

$EVAL_RUN scripts/eval_offline.py --config configs/dp_N_foldB.json \
  --checkpoint outputs/train/dp_N_foldB/checkpoints/last/pretrained_model \
  --out-dir results/dp_N_foldB --device cuda
```

**Ergebnis-Ordner:** `results/dp_N_foldA/` und `results/dp_N_foldB/`.

---

## 4. Mario — Diffusion Policy mit Tactile (`dp_T`)

**Datensatz laden (HF):**
```bash
python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; LeRobotDataset('Mario12355/dexh13_box_weight_tactile', revision='v3.0')"
```

**Training Fold A & Fold B:**
```bash
$TRAIN_RUN scripts/train_from_config.py --config configs/dp_T_foldA.json --device cuda
$TRAIN_RUN scripts/train_from_config.py --config configs/dp_T_foldB.json --device cuda
```

**Offline-Evaluation Fold A & Fold B (inkl. Tausch-Tests & T-vs-N-Plot):**
```bash
$EVAL_RUN scripts/eval_offline.py --config configs/dp_T_foldA.json \
  --checkpoint outputs/train/dp_T_foldA/checkpoints/last/pretrained_model \
  --out-dir results/dp_T_foldA --device cuda \
  --compare-json results/dp_N_foldA/eval_results.json

$EVAL_RUN scripts/eval_offline.py --config configs/dp_T_foldB.json \
  --checkpoint outputs/train/dp_T_foldB/checkpoints/last/pretrained_model \
  --out-dir results/dp_T_foldB --device cuda \
  --compare-json results/dp_N_foldB/eval_results.json
```

**Ergebnis-Ordner:** `results/dp_T_foldA/` und `results/dp_T_foldB/`.

---

## Ergebnisse zusammenführen

Sobald alle `results/*/eval_results.json` vorliegen:
```bash
python3 scripts/merge_results.py --results-dir results --out-md results/summary.md --out-csv results/summary.csv
```
Erzeugt eine einheitliche Vergleichstabelle (`results/summary.md` und `results/summary.csv`).
