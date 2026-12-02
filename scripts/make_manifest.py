"""Write results/manifest.csv, which links every result in the paper to its run and its files.

One row per run, that is per cell of the mIoU and macro F1 tables (180 runs). Each row gives the test metrics, the
MLflow run, the seed, the configuration entries, and where the checkpoint and the TensorBoard log can be downloaded:
on Hugging Face (tag v2.0.0, with the SHA-256 and size of the checkpoint) and on Zenodo (version v2.0.0, the zip and
the path inside it). The SHA-256 values are the ones Hugging Face stores for the files.

Usage, from the root of the repository (needs internet access to read the Hugging Face file list):
    python scripts/make_manifest.py --runs results/runs.csv --out results/manifest.csv
"""
import argparse
import json
import urllib.request

import pandas as pd

from results_common import DATASETS, MODELS, load_runs

HF_REPO = "bvlabs/FAIR-EO-CD-benchmark"
HF_REVISION = "v2.0.0"
ZENODO_DOI = "10.5281/zenodo.24714058"
INIT = {"scratch": "scratch", "pretrained": "pretrained_imagenet1K"}


def hf_files(top):
    """Files under a folder of the Hugging Face repo at HF_REVISION, as {path: entry}."""
    url = f"https://huggingface.co/api/models/{HF_REPO}/tree/{HF_REVISION}/{top}?recursive=true"
    files = {}
    while url:
        with urllib.request.urlopen(url, timeout=120) as r:
            files.update({x["path"]: x for x in json.load(r) if x["type"] == "file"})
            link = r.headers.get("Link", "")
        nxt = [p.split(";")[0].strip(" <>") for p in link.split(",") if 'rel="next"' in p]
        url = nxt[0] if nxt else None
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="results/runs.csv")
    parser.add_argument("--out", default="results/manifest.csv")
    args = parser.parse_args()

    df = load_runs(args.runs)
    remote = {**hf_files("checkpoints"), **hf_files("runs")}
    base = f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}"
    rows = []
    for r in df.itertuples(index=False):
        init = INIT[r.regime]
        stem = f"{r.dataset.replace('levir_cd+', 'levir_cdplus')}_{init}_{r.model}"
        ckpt = f"checkpoints/{r.model}/{init}/best_checkpoint_{stem}.pth.tar"
        log = f"runs/{r.model}/{init}/{stem}/tensorboard_{stem}.tfevents.0"
        missing = [p for p in (ckpt, log) if p not in remote]
        if missing:
            raise SystemExit(f"not on Hugging Face at {HF_REVISION}: {missing}")
        lfs = remote[ckpt].get("lfs") or {}
        rows.append({
            "dataset": r.dataset, "dataset_name": DATASETS[r.dataset],
            "model": r.model, "model_name": MODELS[r.model], "regime": r.regime,
            "test_miou": r.iou_mean, "test_f1_macro": r.f1_score_macro,
            "run_id": r.run_id, "run_name": r.run_name, "seed": 1234, "best_epoch": r.best_epoch,
            "benchmark_commit": r.git_commit,
            "config_parameters": "configs/parameters.json",
            "config_dataset": f"configs/datasets.json:{r.dataset}",
            "config_model": f"configs/models.json:{r.model}",
            "checkpoint_url": f"{base}/{ckpt}", "checkpoint_sha256": lfs.get("oid"),
            "checkpoint_bytes": lfs.get("size", remote[ckpt].get("size")),
            "log_url": f"{base}/{log}",
            "zenodo_doi": ZENODO_DOI, "zenodo_checkpoint_zip": f"checkpoints_{r.model}.zip",
            "zenodo_checkpoint_path": ckpt, "zenodo_log_zip": "runs.zip", "zenodo_log_path": log,
        })
    out = pd.DataFrame(rows)
    assert len(out) == 180 and out["run_id"].is_unique and out["checkpoint_sha256"].notna().all()
    out.to_csv(args.out, index=False, lineterminator="\n")
    print(f"Wrote {args.out}: {len(out)} runs, {out['model'].nunique()} models, {out['dataset'].nunique()} datasets")


if __name__ == "__main__":
    main()
