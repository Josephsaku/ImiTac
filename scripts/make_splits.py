#!/usr/bin/env python3
"""Generate explicit session-based cross-validation splits (Fold A / Fold B)
from processed/episodes.csv.

Fold A:
  train: heavy_dec19 + normal_dec19_b
  test:  heavy_dec18 + normal_dec19_a

Fold B:
  train: heavy_dec18 + normal_dec19_a
  test:  heavy_dec19 + normal_dec19_b
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def resolve_episodes_csv(path: Path, repo_id: str = "Mario12355/dexh13_box_weight_tactile") -> Path:
    if path.exists():
        return path
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=repo_id, filename="extras/episodes.csv", repo_type="dataset"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Create splits.json for ImiTac group experiments.")
    parser.add_argument("--episodes-csv", type=Path, default=Path("data/episodes.csv"))
    parser.add_argument("--out", type=Path, default=Path("splits.json"))
    args = parser.parse_args()

    ep_csv = resolve_episodes_csv(args.episodes_csv)
    with open(ep_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_session: dict[str, list[int]] = {}
    for r in rows:
        sid = r["session_id"]
        by_session.setdefault(sid, []).append(int(r["episode_index"]))
    for sid in by_session:
        by_session[sid].sort()

    fold_a_train_sessions = ["heavy_dec19", "normal_dec19_b"]
    fold_a_test_sessions = ["heavy_dec18", "normal_dec19_a"]

    def collect(sids: list[str]) -> list[int]:
        out: list[int] = []
        for s in sids:
            out.extend(by_session[s])
        return sorted(out)

    fold_a = {
        "train_sessions": fold_a_train_sessions,
        "test_sessions": fold_a_test_sessions,
        "train_episodes": collect(fold_a_train_sessions),
        "test_episodes": collect(fold_a_test_sessions),
    }
    fold_b = {
        "train_sessions": fold_a_test_sessions,
        "test_sessions": fold_a_train_sessions,
        "train_episodes": collect(fold_a_test_sessions),
        "test_episodes": collect(fold_a_train_sessions),
    }

    # Verify disjointness and completeness
    all_eps = sorted(int(r["episode_index"]) for r in rows)
    for name, fobj in (("foldA", fold_a), ("foldB", fold_b)):
        assert not (set(fobj["train_episodes"]) & set(fobj["test_episodes"])), f"Leak in {name}"
        assert sorted(fobj["train_episodes"] + fobj["test_episodes"]) == all_eps, f"Incomplete {name}"

    payload = {
        "datasets": {
            "notactile": {
                "hf_repo_id": "Mario12355/dexh13_box_weight_notactile",
                "local_path": "processed/box_notactile",
                "state_dim": 11,
                "action_dim": 11,
            },
            "tactile": {
                "hf_repo_id": "Mario12355/dexh13_box_weight_tactile",
                "local_path": "processed/box_tactile_modules25",
                "state_dim": 34,
                "action_dim": 11,
            },
        },
        "total_episodes": len(all_eps),
        "sessions": {
            sid: {
                "episode_indices": eps,
                "count": len(eps),
                "label": next(r["label_name"] for r in rows if r["session_id"] == sid),
            }
            for sid, eps in sorted(by_session.items())
        },
        "folds": {
            "foldA": fold_a,
            "foldB": fold_b,
        },
    }

    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}: total={len(all_eps)} eps")
    print(f"  foldA: train={len(fold_a['train_episodes'])} ({fold_a_train_sessions}), test={len(fold_a['test_episodes'])} ({fold_a_test_sessions})")
    print(f"  foldB: train={len(fold_b['train_episodes'])} ({fold_a_test_sessions}), test={len(fold_b['test_episodes'])} ({fold_a_train_sessions})")


if __name__ == "__main__":
    main()
