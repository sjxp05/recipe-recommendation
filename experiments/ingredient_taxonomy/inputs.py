"""Build the shared ID graph and the raw/slot-specific inputs for each catalog."""

import ast
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch

from training.data import ingredient_text, split_contributions

from .masking import MARK, ROLES, aliases, replace_mentions, title_aliases

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
TABLE = DATA / "ingredient_taxonomy"
REFERENCE = DATA / "stage1_rebuild_raw_gte.pt"
CHECKPOINT = ROOT / "checkpoints/stage1_rebuild_raw_gte_h64.pt"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


@dataclass(frozen=True)
class Slot:
    name: str
    ingredient_id: int
    slot: str
    fine: str
    coarse: str
    role: str
    contribution: float

    def text(self, variant, catalog):
        category = self.fine if catalog == "3244" else self.coarse
        if variant == "raw":
            return ingredient_text(self.name, category)
        if variant == "A":
            return f"[MASK:{self.slot}|{category}|{self.role}]"
        return f"[MASK:{self.slot}|{category}]"


def build_inputs(recipe_ids, v5):
    csv.field_size_limit(100_000_000)
    recipes = {r["id"]: r for r in rows(DATA / "recipes_raw_v3.csv")}
    norm = {
        r["original_ingredient"].strip().lower(): r["normalized_ingredient"]
        .strip()
        .lower()
        for r in rows(DATA / "ingredient_name_mapping.csv")
    }
    ids = {
        (r["ingredient_name"].strip().casefold(), r["recipe_id"].strip()): int(
            r["ingredient_id"]
        )
        for r in rows(TABLE / "ingredients.csv")
    }
    bits = {
        int(r["ingredient_id"]): "".join(list(r.values())[2:])
        for r in rows(TABLE / "ingredient_features.csv")
    }
    fine = {
        r["feature_bits"]: r["category_name"]
        for r in rows(TABLE / "ingredient_categories.csv")
    }
    coarse = {
        r["feature_bits"]: r["representative_category"]
        for r in rows(TABLE / "category_clusters.csv")
    }
    assert (
        len(fine) == 3244
        and len(set(coarse.values())) == 298
        and fine.keys() == coarse.keys()
    )
    tags = {}
    for row in rows(v5):
        for side in ("a_", "b_"):
            rid = row[side + "id"]
            annotation = tuple(
                row[side + field]
                for field in ("masking_results", "masked_title", "masked_steps")
            )
            assert tags.setdefault(rid, annotation) == annotation
    slots = {}
    suffixes = {}
    groups = defaultdict(list)
    for rid in recipe_ids:
        row = recipes[rid]
        names = ast.literal_eval(row["ingredients"])
        slot_tags, tagged_title, tagged_steps = tags[rid]
        recipe_slots = []
        for i, (name, tag) in enumerate(zip(names, json.loads(slot_tags), strict=True)):
            key = name.strip().casefold()
            iid = ids[key, rid] if (key, rid) in ids else ids[key, ""]
            code = bits[iid]
            value = float(tag["contribution"])
            assert tag["slot"] == f"I{i}" and 0 <= value <= 1
            slot = Slot(
                name,
                iid,
                tag["slot"],
                fine[code],
                coarse[code],
                ROLES[tag["role"]],
                value,
            )
            recipe_slots.append(slot)
            groups[rid, iid].append(slot)
        slots[rid] = recipe_slots
        phrases = aliases(names, norm)
        title = replace_mentions(
            row["name"],
            phrases,
            set(MARK.findall(tagged_title)),
            title_aliases(row["name"], tagged_title),
        )
        steps = []
        for step, tag in zip(
            ast.literal_eval(row["steps"]), json.loads(tagged_steps), strict=True
        ):
            hints = set(MARK.findall(json.dumps(tag, ensure_ascii=False))) - {"AMBIG"}
            steps.append(replace_mentions(step, phrases, hints))
        suffixes[rid] = "\nName: " + title + "\nSteps: " + " ".join(steps)

    # Shuffle the exact same initial order as the original graph, independent of the embedding row order.
    targets = [
        (rid, str(iid), math.fsum(s.contribution for s in groups[rid, iid]))
        for rid, iid in sorted(groups, key=lambda pair: (int(pair[0]), pair[1]))
    ]
    nodes = sorted({iid for _, iid in groups})
    splits = split_contributions(targets, seed=42, test_ratio=0.15)
    graph = {
        "ingredient_names": list(map(str, nodes)),
        "ingredient_features": torch.zeros(len(nodes), 768),
        "splits": splits,
        "seed": 42,
    }
    ri = {rid: i for i, rid in enumerate(recipe_ids)}
    ii = {iid: i for i, iid in enumerate(nodes)}
    ordered = sorted(groups, key=lambda pair: (ri[pair[0]], ii[pair[1]]))
    keys = torch.tensor([ri[rid] * len(nodes) + ii[iid] for rid, iid in ordered])
    assert (len(recipe_ids), len(nodes), len(keys), sum(map(len, groups.values()))) == (
        2914,
        2318,
        27051,
        27124,
    )
    return graph, keys, [groups[p] for p in ordered], slots, suffixes


def recipe_texts(slots, suffixes, variant, catalog):
    return [
        "Ingredients: "
        + ", ".join(s.text(variant, catalog) for s in recipe)
        + suffixes[rid]
        for rid, recipe in slots.items()
    ]
