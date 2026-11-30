"""Run the ten GraphSAGE conditions using the report's final experiment numbers."""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from types import ModuleType

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

from src.engine import GTETextEncoder

from .inputs import CHECKPOINT, REFERENCE, ROOT, build_inputs, recipe_texts
from .model import model_for, verify

CATALOGS = ("3244", "298")
EXPERIMENTS = ("1", "2A", "2B", "3A", "3B")
SEEDS = tuple(range(42, 47))
NOTEBOOK = ROOT / "stage2_graph_experiments.ipynb"


def notebook_functions():
    module = ModuleType("taxonomy_stage2_notebook")
    sys.modules[module.__name__] = module
    cells = json.loads(NOTEBOOK.read_text(encoding="utf8"))["cells"]
    # Load the tracked notebook definition cell shared with the original experiment.
    exec(compile("".join(cells[1]["source"]), str(NOTEBOOK), "exec"), vars(module))  # noqa: S102
    return vars(module)


def edge_features(encoder, groups, variant):
    vocab = {}
    positions = [
        [vocab.setdefault(slot.text(variant), len(vocab)) for slot in group]
        for group in groups
    ]
    vectors = encoder.encode_texts(list(vocab), batch_size=32).detach().cpu()
    # Each slot gets equal weight, including when multiple slots map to the same ingredient ID.
    return torch.stack([vectors[idx].mean(0) for idx in positions])


def stage1_checkpoint(recipe_file, output, seed):
    subprocess.run(
        [
            sys.executable,
            "-u",
            "-m",
            "training.stage1",
            "train",
            "--data",
            str(recipe_file),
            "--out",
            str(output),
            "--seed",
            str(seed),
        ],
        cwd=ROOT,
        check=True,
    )
    return output / "model.pt"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf8")


def run(args):
    torch.set_num_threads(1)
    template = torch.load(REFERENCE, weights_only=True, map_location="cpu")
    ids = list(map(str, template["recipe_ids"]))
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="run-", dir=args.out)).resolve()
    print(f"Results: {out}", flush=True)
    encoder = GTETextEncoder()
    summary = {}
    for catalog in args.catalog:
        run_catalog(args, catalog, ids, template, out, encoder, summary)


def run_catalog(args, catalog, ids, template, out, encoder, summary):
    graph, keys, groups, slots, suffixes = build_inputs(ids, args.v5, catalog)
    split_digest = hashlib.sha256(json.dumps(graph["splits"]).encode()).hexdigest()
    if (
        split_digest
        != "243a5a0947c0d53f07976c2c2463cffaa4a0c797880d2e63d63ef72becd328bd"
    ):
        raise ValueError(
            "Graph splits or V5 targets differ from the reported experiment"
        )
    graph_path = out / "graph.pt"
    if not graph_path.exists():
        torch.save(graph, graph_path)
    nb = notebook_functions()
    base = nb["ExperimentIngredientLinkEncoder"]
    verify(base)
    ref = nb["load_stage2"](0.15, REFERENCE, CHECKPOINT, graph_path)
    all_pairs = torch.cat([ref[part][0] for part in ("train", "val", "test")], dim=1)
    width = len(graph["ingredient_names"])
    assert torch.equal(keys, (all_pairs[0] * width + all_pairs[1]).sort().values)
    assert [len(ref[part][1]) for part in ("train", "val", "test")] == [
        19544,
        3449,
        4058,
    ]
    cases = defaultdict(list)
    for experiment in args.experiment:
        variant = "raw" if experiment == "1" else experiment[-1]
        cases[variant].append(experiment)
    device = nb["DEVICE"]
    for variant, experiments in cases.items():
        features = edge_features(encoder, groups, variant)
        assert features.shape == (len(keys), 768) and torch.isfinite(features).all()
        nb["ExperimentIngredientLinkEncoder"] = model_for(
            base, keys.to(device), features.to(device), width
        )
        for experiment in experiments:
            folder = out / experiment / catalog
            folder.mkdir(parents=True)
            recipe_file = folder / "recipes.pt"
            if experiment.startswith("3"):
                texts = recipe_texts(slots, suffixes, variant)
                embedded = encoder.encode_texts(texts, batch_size=12).detach().cpu()
                assert (
                    embedded.shape == template["recipe_features"].shape
                    and torch.isfinite(embedded).all()
                )
                torch.save(
                    dict(
                        template,
                        recipe_features=embedded,
                        view=f"masked-{variant}-{catalog}",
                    ),
                    recipe_file,
                )
            reports = []
            for seed in args.seed:
                seed_dir = folder / f"seed{seed}"
                seed_dir.mkdir()
                data = ref
                if experiment.startswith("3"):
                    ckpt = stage1_checkpoint(recipe_file, seed_dir / "stage1", seed)
                    data = nb["load_stage2"](0.15, recipe_file, ckpt, graph_path)
                    for part in ("train", "val", "test", "test_graph"):
                        assert all(
                            torch.equal(a, b)
                            for a, b in zip(data[part], ref[part], strict=True)
                        )
                nb["dataset"] = lambda ratio, dataset=data: dataset
                config = nb["Config"](
                    aggregator="gru",
                    gru_order="fixed",
                    num_layers=2,
                    lr=0.001,
                    epochs=100,
                    folds=5,
                    val_ratio=0.15,
                    seed=seed,
                )
                print(
                    f"Experiment {experiment}, catalog {catalog}, seed {seed}, {device}",
                    flush=True,
                )
                report = nb["train_once"](config, verbose=True)
                history = report.pop("history")
                assert len(history) == 100 and all(
                    math.isfinite(report[p][m])
                    for p in ("val", "test")
                    for m in ("rmse", "mae")
                )
                write_json(seed_dir / "history.json", history)
                write_json(seed_dir / "metrics.json", report)
                reports.append(report)
            summary[f"{experiment}/{catalog}"] = {
                f"{part}_{metric}": statistics.mean(r[part][metric] for r in reports)
                for part in ("val", "test")
                for metric in ("rmse", "mae")
            }
            write_json(out / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--v5", required=True, type=Path, help="labeled_pairs_jihee_masked_v5.csv"
    )
    parser.add_argument(
        "--experiment", nargs="+", choices=EXPERIMENTS, default=EXPERIMENTS
    )
    parser.add_argument("--catalog", nargs="+", choices=CATALOGS, default=CATALOGS)
    parser.add_argument("--seed", nargs="+", choices=SEEDS, type=int, default=SEEDS)
    parser.add_argument("--out", type=Path, default=ROOT / "tmp/taxonomy_runs")
    args = parser.parse_args()
    if not args.v5.is_file():
        parser.error(f"V5 CSV not found: {args.v5}")
    for option in ("experiment", "catalog", "seed"):
        if len(set(getattr(args, option))) != len(getattr(args, option)):
            parser.error(f"duplicate --{option} selection")
    run(args)


if __name__ == "__main__":
    main()
