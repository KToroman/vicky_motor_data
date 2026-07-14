import argparse
import copy
import json
import re
from pathlib import Path


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _family_key(experiment_name: str) -> str | None:
    if experiment_name.startswith("Classic_Raw"):
        return "classic_raw"
    if experiment_name.startswith("Classic_MeanStd"):
        return "classic_mean_std"
    if experiment_name.startswith("KMeans_Raw"):
        return "kmeans_raw"
    if experiment_name.startswith("Kmeans_STD_MEAN"):
        return "kmeans_mean_std"
    if experiment_name.startswith("Kmeans_CDF"):
        return "kmeans_cdf"
    if experiment_name.startswith("Trivial_Raw"):
        return "trivial_raw"
    return None


def _build_templates(experiments_dir: Path) -> dict[str, dict]:
    templates: dict[str, dict] = {}
    for p in sorted(experiments_dir.glob("*.json")):
        data = _load_json(p)
        name = data.get("name")
        if not isinstance(name, str):
            continue
        key = _family_key(name)
        if key is None:
            continue
        templates.setdefault(key, data)
    return templates


def _slugify_name(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_]+", "_", name).lower()
    return f"{safe}.json"


def _infer_threshold_from_name(name: str) -> float | None:
    m = re.search(r"_MaskEval_T(\d+)", name)
    if m is None:
        return None
    # Convention in this repo has been T001 -> 0.01, T004 -> 0.04.
    return int(m.group(1)) / 100.0


def _apply_name_overrides(cfg: dict, run_name: str) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg["name"] = run_name

    vq = cfg.setdefault("vqvae_options", {})
    tr = cfg.setdefault("transformer_options", {})

    m_k = re.search(r"_K(\d+)", run_name)
    if m_k:
        k = int(m_k.group(1))
        vq["vocabulary_size"] = k

    m_w = re.search(r"_W(\d+)", run_name)
    if m_w:
        vq["window_size"] = int(m_w.group(1))

    m_he = re.search(r"_H(\d+)_E(\d+)", run_name)
    if m_he:
        vq["hidden_dims"] = int(m_he.group(1))
        vq["embedding_dims"] = int(m_he.group(2))

    thr = _infer_threshold_from_name(run_name)
    if thr is not None:
        vq["threshold_for_masking_token"] = thr

    vocab = int(vq.get("vocabulary_size", tr.get("vocab_sz", 64)))
    if (
        "threshold_for_masking_token" in vq
        and vq["threshold_for_masking_token"] is not None
    ):
        tr["vocab_sz"] = max(int(tr.get("vocab_sz", vocab)), vocab + 1)
    else:
        tr["vocab_sz"] = max(int(tr.get("vocab_sz", vocab)), vocab)

    return cfg


def recover_experiments(
    data_dir: Path,
    experiments_dir: Path,
    out_dir: Path,
    dry_run: bool,
):
    templates = _build_templates(experiments_dir)

    known_names = set()
    for p in experiments_dir.glob("*.json"):
        try:
            d = _load_json(p)
            n = d.get("name")
            if isinstance(n, str):
                known_names.add(n)
        except Exception:
            continue

    candidates = [
        p.name
        for p in sorted(data_dir.iterdir())
        if p.is_dir() and p.name != "k_means" and p.name not in known_names
    ]

    print(f"missing_experiment_definitions={len(candidates)}")
    if not candidates:
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    for name in candidates:
        key = _family_key(name)
        if key is None or key not in templates:
            print(f"skip(no-template): {name}")
            continue

        recovered = _apply_name_overrides(templates[key], name)
        out_path = out_dir / _slugify_name(name)

        if dry_run:
            print(f"would_write: {out_path.name} <- {name}")
            continue

        out_path.write_text(json.dumps(recovered, indent=4) + "\n")
        print(f"wrote: {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Recover missing experiment JSONs from data directory names."
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
    )
    p.add_argument(
        "--experiments-dir",
        type=Path,
        default=Path("experiments"),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/recovered"),
    )
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    recover_experiments(
        data_dir=args.data_dir,
        experiments_dir=args.experiments_dir,
        out_dir=args.out_dir,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
