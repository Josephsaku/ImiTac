"""Extra experiment (benchmark code unchanged): hide parts of the camera image from the model.

--cover border : top 22 %, left 10 % and right 10 % (floor, chairs, equipment)
--cover all    : the whole image, so the model has only the robot state

The covered pixels are set to 0 AFTER normalisation (= average colour), directly before the network, in
training and in evaluation. Everything else (data, seed, steps, model) stays as in the group configs.

    python analysis/no_tactile/scripts/cover_image.py train --cover border --config configs/act_N_foldA.json --output-dir ... [...]
    python analysis/no_tactile/scripts/cover_image.py eval  --cover border --config ... --checkpoint ... --out-dir ... [...]
Run from the repository root.
"""
import functools, json, sys
from pathlib import Path

KEY = "observation.images.scene"


def visible_mask(h, w, mode):
    import torch
    m = torch.zeros(h, w, dtype=torch.bool)
    if mode == "border":
        m[int(h * .22):, int(w * .10):int(w * .90)] = True
    elif mode != "all":
        raise ValueError(mode)
    return m


def install(mode):
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

    def wrap(fn):
        @functools.wraps(fn)
        def inner(self, batch, *args, **kw):
            batch = dict(batch)
            x = batch[KEY]
            assert tuple(x.shape[-2:]) == (180, 320), x.shape
            batch[KEY] = x * visible_mask(*x.shape[-2:], mode).to(x.device)
            return fn(self, batch, *args, **kw)
        return inner

    for cls in (ACTPolicy, DiffusionPolicy):
        for name in ("forward", "predict_action_chunk"):
            setattr(cls, name, wrap(getattr(cls, name)))
    print(f"IMAGE COVER ACTIVE: {mode}", flush=True)


def main():
    what = sys.argv.pop(1)
    i = sys.argv.index("--cover"); mode = sys.argv[i + 1]; del sys.argv[i:i + 2]
    install(mode)
    here = Path(__file__).resolve().parent
    if what == "train":
        sys.path.insert(0, str(here))
        import train_windows
        train_windows.main()
        out = Path(sys.argv[sys.argv.index("--output-dir") + 1])
        (out / "cover.json").write_text(json.dumps({"cover": mode}))
    elif what == "eval":
        sys.path.insert(0, "scripts")
        import eval_offline
        eval_offline.main()
    else:
        raise ValueError(what)


if __name__ == "__main__":
    main()
