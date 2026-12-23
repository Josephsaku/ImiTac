"""Start scripts/train_from_config.py on Windows.

LeRobot marks the newest checkpoint with a symlink, which Windows refuses without
administrator rights, so training would crash at the first save. This launcher uses
a directory junction instead. Model, data, settings and seed are not touched.

Run from the repository root; all arguments are passed on to the original script:
    python analysis/no_tactile/scripts/train_windows.py --config configs\\act_N_foldA.json --local-data --device cuda
"""
import importlib.util
import os
import sys
from pathlib import Path


def link_last_checkpoint(checkpoint_dir: Path) -> None:
    import _winapi

    checkpoint_dir = Path(checkpoint_dir).resolve()
    last = checkpoint_dir.parent / "last"
    if os.path.isjunction(last):
        os.rmdir(last)  # removes only the link, not the checkpoint it points to
    _winapi.CreateJunction(str(checkpoint_dir), str(last))


def main() -> None:
    from lerobot.scripts import lerobot_train

    if not hasattr(lerobot_train, "update_last_checkpoint"):
        raise RuntimeError("LeRobot version differs from 0.7.1: update_last_checkpoint not found")
    if sys.platform == "win32":  # other systems keep the normal symlink
        lerobot_train.update_last_checkpoint = link_last_checkpoint

    spec = importlib.util.spec_from_file_location("train_from_config", Path("scripts/train_from_config.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()


if __name__ == "__main__":
    main()
