# Dataset Caveats & Raw Data Notes

## Tactile Data Caveats

- **Validity masks:** In the raw recordings, `sample_valid` and `taxel_valid_mask` are always `0` because no verified mask/calibration file was supplied. Dataset building uses `packet_valid` instead and forward-fills rare invalid packets.
- **Units & clipping:** Tactile values are uncalibrated signed SDK integer counts (`x, y` clipped to `int8 [-128, 127]`; `z` clipped to `uint8 [0, 255]`). SDK headers mention `0.1 N/count`, which is not physically calibrated.
- **Module ordering:** The finger order `Index, Middle, Ring, Thumb` comes from `libdexhand_control_cpp` (`getFingerTactile` / `getFingerTactileDetail`) and matches the exact `3×300 + 240` structure in the data. Within-finger ordering (`bottom, middle, tip`) and thumb segment order (`bottom` before `tip`) follow SDK convention and have not been verified by a physical single-module touch test.
- **Active vs. dropped modules:** Only `index_tip`, `middle_tip`, `ring_tip`, `thumb_bottom`, and `thumb_tip` are active; all 6 `bottom`/`middle` modules of Index/Middle/Ring are always `0` and dropped. In `box_tactile_modules25`, `middle_tip_n_sat` and `ring_tip_n_sat` are also always `0` and removed (23 active tactile features remain).

## Raw Data Quirks

- **Folder spelling:** In the raw archive, the heavier-box directory is spelled `heavyier_box` (both `datasets_box/` and renamed local `data/` copies use this spelling).
- **Local rename:** The local raw folder was renamed from `datasets_box/` to `data/` after initial dataset building; pass `--data-root data` if re-running older local build/analysis scripts.
- **Truncated extracted MP4s:** In the originally extracted `heavyier_box/lerobot_20261219T062009_047e64b5/` folder, 6 MP4 files (`file-002, 014, 015, 016, 017, 022.mp4`) were truncated (`moov atom not found`, SHA256 mismatch). The raw archive `datasets_box.tar.gz` (and the private HF repo `Mario12355/dexh13_box_weight_raw`) is intact; the 5 needed videos were SHA256-verified and recovered from the archive when building `processed/`.
- **Excluded raw episodes:** `heavy_dec18` ep 17 (2 frames, `recording_error`), `heavy_dec19` eps 20–23 (per raw `README.txt`, not the heavier box), and `normal_dec19_b` ep 17 (per raw `README.txt`).
