from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from src.engine import (
    CONTRIBUTION,
    REV_CONTRIBUTION,
    SIMILAR,
    SUBSTITUTE_CSV,
    IngredientLinkEncoder,
    GRUSAGEConv,
    RecipePairGraphSAGE,
    Substitute,
    WeightedSAGEConv,
    find_recipes_by_ingredient,
    load_ingredient_model,
    load_recipe_model,
    read_taxonomy,
    sha256,
    base_ingredient_members,
)
from training.data import build_graph
from training.stage2 import train

TOY_RECIPE_FEATURES = [[1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1]]
TOY_INGREDIENT_FEATURES = [
    [1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]
]
# 1단계 분할 형식 (레시피 a, 레시피 b, 0~4점)
TOY_SIMILAR = [(0, 1, 4), (3, 4, 3)]
TOY_CONTRIBUTIONS = [
    (0, 0, 0.9), (1, 1, 0.85), (3, 2, 0.95), (4, 3, 0.8),
    (0, 4, 0.4), (1, 5, 0.35), (3, 4, 0.3), (4, 5, 0.45),
]
TOY_TARGETS = {
    "train": [(2, 0, 0.9), (5, 2, 0.9), (2, 2, 0.0), (5, 0, 0.0), (2, 4, 0.4), (5, 5, 0.4)],
    "test": [(2, 1, 0.85), (5, 3, 0.8), (2, 3, 0.0), (5, 1, 0.0), (2, 5, 0.35), (5, 4, 0.3)],
}

# 대체 재료 분류 CSV 행 (food_group, category, base_ingredient, ingredient)
TOY_TAXONOMY = [
    ("fat", "solid_fat", "butter", "butter"),
    ("vegetable", "aromatic", "onion", "onion"),
    ("vegetable", "aromatic", "onion", "red onion"),
    ("vegetable", "aromatic", "onion", "sweet onion"),
    ("vegetable", "aromatic", "garlic", "garlic"),
    ("vegetable", "aromatic", "garlic powder", "garlic powder"),
    ("vegetable", "aromatic", "ginger", "ginger"),
    ("vegetable", "root_vegetable", "carrot", "carrot"),
    ("vegetable", "root_vegetable", "potato", "potato"),
    ("misc", "misc", "ice", "ice"),
    ("misc", "misc", "meat tenderizer", "meat tenderizer"),
]
# 장난감 그래프 재료 노드 0~5의 이름 (대소문자는 정규화해서 비교)
TOY_NAMES = ["butter", "Onion", "red onion", "ginger", "garlic", "carrot"]


def write_taxonomy(directory, rows):
    path = Path(directory) / "taxonomy.csv"
    lines = ["food_group,category,base_ingredient,ingredient,note"]
    lines += [",".join(row) + "," for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _index_rows(rows):
    pairs = torch.tensor([row[:2] for row in rows], dtype=torch.long).t().contiguous()
    return pairs, torch.tensor([row[2] for row in rows], dtype=torch.float)


def toy_dataset():
    # 엔진 검증용 작은 그래프: 레시피 r0~r5, 재료 i0~i5
    data = build_graph(
        [f"r{index}" for index in range(6)],
        torch.tensor(TOY_RECIPE_FEATURES, dtype=torch.float),
        TOY_SIMILAR,
        [f"i{index}" for index in range(6)],
        torch.tensor(TOY_INGREDIENT_FEATURES, dtype=torch.float),
        *_index_rows(TOY_CONTRIBUTIONS),
    )
    targets = {
        split: {"ingredient": _index_rows(rows)} for split, rows in TOY_TARGETS.items()
    }
    return data, targets


def add_predicted_contribution(data, recipe_id, ingredient_id, weight):
    store = data[CONTRIBUTION]
    flags = (
        store.is_predicted
        if "is_predicted" in store
        else torch.zeros(store.edge_index.shape[1], dtype=torch.bool)
    )
    store.edge_index = torch.cat(
        (store.edge_index, torch.tensor([[recipe_id], [ingredient_id]])), dim=1
    )
    store.edge_weight = torch.cat((store.edge_weight, torch.tensor([weight])))
    store.is_predicted = torch.cat((flags, torch.tensor([True])))
    reverse = data[REV_CONTRIBUTION]
    reverse.edge_index = store.edge_index.flip(0)
    reverse.edge_weight = store.edge_weight.clone()
    reverse.is_predicted = store.is_predicted.clone()


def train_toy_recipe_encoder(data):
    # 엔진 테스트용 작은 그래프. 실제 1단계 학습은 CSV 워크플로에서 수행한다.
    model = RecipePairGraphSAGE(2, 8, 0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    pairs = torch.tensor([[1, 4, 0, 2], [2, 5, 3, 5]])
    labels = torch.tensor([0.75, 0.5, 0.0, 0.25])
    for _ in range(35):
        optimizer.zero_grad()
        # score()는 이미 0~1 유사도를 반환 (sigmoid 불필요)
        loss = F.mse_loss(model.score(model(data), pairs), labels)
        loss.backward()
        optimizer.step()
    return model


class EngineTests(unittest.TestCase):
    def test_ordered_recipe_encoder_distinguishes_reversed_windows(self):
        from training.stage1_backup import _graph

        windows = torch.tensor([[[1.0, 0.0], [0.0, 1.0]],
                                [[0.0, 1.0], [1.0, 0.0]]])
        data = _graph(windows.mean(1), [], windows, torch.tensor([2, 2]))
        torch.manual_seed(7)
        model = RecipePairGraphSAGE(2, 8, 0.0, ordered_windows=True).eval()
        with torch.no_grad():
            embeddings = model(data)
        self.assertFalse(torch.allclose(embeddings[0], embeddings[1]))

    def test_recipe_model_forward_reads_similar_graph(self):
        torch.manual_seed(3)
        data, _ = toy_dataset()
        model = RecipePairGraphSAGE(2, 8, 0.0).eval()
        with torch.no_grad():
            from_graph = model(data)
            direct = model.encode(
                data["Recipe"].x, data[SIMILAR].edge_index, data[SIMILAR].edge_weight
            )
            no_edges = model.encode(
                data["Recipe"].x, torch.empty((2, 0), dtype=torch.long), torch.empty(0)
            )
            scores = model.score(from_graph, torch.tensor([[0, 3], [1, 4]]))
        self.assertTrue(torch.equal(from_graph, direct))
        self.assertFalse(torch.allclose(from_graph, no_edges))
        self.assertTrue(((scores >= 0) & (scores <= 1)).all().item())

    def test_load_recipe_model_restores_rebuild_checkpoint(self):
        torch.manual_seed(5)
        data, _ = toy_dataset()
        model = RecipePairGraphSAGE(2, 8, 0.1, raw_cosine_stats=(0.5, 0.2)).eval()
        with TemporaryDirectory() as directory:
            artifact = Path(directory) / "stage1.pt"
            artifact.write_bytes(b"stage1 data")
            checkpoint = Path(directory) / "model.pt"
            # stage1_rebuild.run()이 저장하는 형식
            torch.save({
                "model": model.state_dict(), "hidden": 8, "dropout": 0.1,
                "raw_cosine_feature": True, "raw_cosine_stats": (0.5, 0.2),
                "no_graph": False, "ordered_windows": False,
                "artifact_sha256": sha256(artifact),
            }, checkpoint)
            loaded = load_recipe_model(checkpoint, data, artifact)
            self.assertFalse(loaded.training)
            pairs = torch.tensor([[0, 2], [1, 5]])
            with torch.no_grad():
                expected = model.score(model(data), pairs, data["Recipe"].x)
                actual = loaded.score(loaded(data), pairs, data["Recipe"].x)
            self.assertTrue(torch.allclose(expected, actual))

            artifact.write_bytes(b"other data")
            with self.assertRaisesRegex(ValueError, "different data file"):
                load_recipe_model(checkpoint, data, artifact)

    def test_stage2_ranks_unseen_links_and_freezes_recipe_encoder(self):
        torch.manual_seed(7)
        data, targets = toy_dataset()
        recipes = train_toy_recipe_encoder(data)
        ingredients, _ = train(data, targets, recipes, epochs=35, lr=0.01)  # 장난감 그래프용 학습률

        self.assertTrue(
            all(not parameter.requires_grad for parameter in recipes.parameters())
        )

        recipes.eval()
        ingredients.eval()

        with torch.no_grad():
            recipe_embeddings = recipes(data)
            pairs, labels = targets["test"]["ingredient"]
            weights = ingredients.edge_weights(data, recipe_embeddings, pairs)
            self.assertTrue(torch.isfinite(weights).all().item())
            self.assertGreater(
                weights[labels >= 0.8].mean().item(), weights[labels == 0].mean().item()
            )

    def test_isolated_ingredient_has_finite_contribution(self):
        data, _ = toy_dataset()
        data["Ingredient"].x = torch.cat(
            (data["Ingredient"].x, torch.tensor([[0.2, 0.4, 0.4]]))
        )

        recipes = RecipePairGraphSAGE(2, 8, 0.0)
        ingredients = IngredientLinkEncoder(3, 8)
        pair = torch.tensor([[0], [6]])

        weight = ingredients.edge_weights(data, recipes(data), pair)
        self.assertEqual(weight.shape, (1,))
        self.assertTrue(torch.isfinite(weight).all().item())
        self.assertGreaterEqual(weight.item(), 0)
        self.assertLessEqual(weight.item(), 1)

    def test_unconnected_ingredient_with_similar_features_gets_high_weight(self):
        torch.manual_seed(7)
        data, targets = toy_dataset()

        recipes = train_toy_recipe_encoder(data)
        ingredients, _ = train(data, targets, recipes, epochs=35, lr=0.01)  # 장난감 그래프용 학습률
        data["Ingredient"].x = torch.cat(
            (data["Ingredient"].x, data["Ingredient"].x[0:1])
        )

        with torch.no_grad():
            recipe_embeddings = recipes(data)
            pairs = torch.tensor([[2, 5], [6, 6]])
            weights = ingredients.edge_weights(data, recipe_embeddings, pairs)
        self.assertGreater(weights[0].item(), weights[1].item())

    def test_similar_edge_weights(self):
        data, _ = toy_dataset()
        edge_weights = {
            tuple(pair): weight
            for pair, weight in zip(
                data[SIMILAR].edge_index.t().tolist(),
                data[SIMILAR].edge_weight.tolist(),
            )
        }
        self.assertEqual(
            edge_weights,
            {(0, 1): 1.0, (1, 0): 1.0, (3, 4): 0.75, (4, 3): 0.75},
        )

    # ---- 대체 재료(base_ingredient) 추천 ------------------------------------------------
    # 장난감 그래프의 재료 노드 0~5 이름. 레시피 0에는 butter(0), garlic(4)이 들어 있다.
    #   레시피 3에는 red onion(2), garlic(4)이 들어 있다.

    def _taxonomy_data(self, directory):
        data, _ = toy_dataset()
        data["Ingredient"].ingredient_name = list(TOY_NAMES)
        return data, write_taxonomy(directory, TOY_TAXONOMY)

    def test_substitutes_fill_category_first_then_food_group_by_base(self):
        ingredients = IngredientLinkEncoder(3, 8)
        with TemporaryDirectory() as directory:
            data, path = self._taxonomy_data(directory)
            before = data.clone()
            # 후보 노드 1(onion), 2(red onion), 3(ginger), 5(carrot) 순으로 예측 기여도 반환
            with patch.object(
                ingredients, "edge_weights",
                return_value=torch.tensor([0.9, 0.42, 0.1, 0.39]),
            ) as predict:
                result = ingredients.recommend_substitutes(
                    data, torch.zeros((6, 8)), 0, 4, top_k=10, category_path=path
                )
        # garlic 대체: 같은 base_ingredient, 레시피에 있는 butter, 그래프에 없는 garlic powder 제외
        self.assertEqual(predict.call_args.args[2].tolist(), [[0, 0, 0, 0], [1, 2, 3, 5]])
        # 기준 기여도 0.4와의 차이: red onion 0.02, ginger 0.3, onion 0.5 / carrot 0.01
        #   carrot이 가장 가깝지만 다른 category(2단계)라 같은 category 뒤에 온다.
        #   onion은 더 가까운 red onion 노드로 한 번만 나온다.
        self.assertEqual(
            result,
            [
                Substitute("onion", "aromatic", 1, 2, result[0].weight),
                Substitute("ginger", "aromatic", 1, 3, result[1].weight),
                Substitute("carrot", "root_vegetable", 2, 5, result[2].weight),
            ],
        )
        self.assertEqual(
            [round(item.weight, 4) for item in result], [0.42, 0.1, 0.39]
        )
        for edge_type in (CONTRIBUTION, REV_CONTRIBUTION):
            self.assertTrue(
                torch.equal(data[edge_type].edge_index, before[edge_type].edge_index)
            )

    def test_substitutes_skip_group_when_category_fills_top_k(self):
        ingredients = IngredientLinkEncoder(3, 8)
        with TemporaryDirectory() as directory:
            data, path = self._taxonomy_data(directory)
            with patch.object(
                ingredients, "edge_weights",
                return_value=torch.tensor([0.9, 0.42, 0.1, 0.39]),
            ):
                result = ingredients.recommend_substitutes(
                    data, torch.zeros((6, 8)), 0, 4, top_k=2, category_path=path
                )
                explicit = ingredients.recommend_substitutes(
                    data, torch.zeros((6, 8)), 0, 4, top_k=10,
                    original_contribution=0.9, category_path=path,
                )
        self.assertEqual([item.base_ingredient for item in result], ["onion", "ginger"])
        # 기준 0.9: onion 노드(0.9)가 가장 가까움
        self.assertEqual([item.base_ingredient for item in explicit], ["onion", "ginger", "carrot"])
        self.assertEqual(explicit[0].ingredient_id, 1)

    def test_substitutes_exclude_types_already_in_recipe(self):
        ingredients = IngredientLinkEncoder(3, 8)
        with TemporaryDirectory() as directory:
            data, path = self._taxonomy_data(directory)
            # 레시피 3에는 red onion이 있으므로 base_ingredient onion(onion, red onion) 전체를 제외
            with patch.object(
                ingredients, "edge_weights", return_value=torch.tensor([0.2, 0.3])
            ) as predict:
                result = ingredients.recommend_substitutes(
                    data, torch.zeros((6, 8)), 3, 4, category_path=path
                )
        self.assertEqual(predict.call_args.args[2].tolist(), [[3, 3], [3, 5]])
        self.assertEqual([item.base_ingredient for item in result], ["ginger", "carrot"])

    def test_substitutes_predict_missing_or_previously_predicted_reference(self):
        for predicted_edge in (False, True):
            with self.subTest(predicted_edge=predicted_edge):
                ingredients = IngredientLinkEncoder(3, 8)
                with TemporaryDirectory() as directory:
                    data, path = self._taxonomy_data(directory)
                    if predicted_edge:
                        add_predicted_contribution(data, 0, 1, 0.99)
                    with patch.object(
                        ingredients, "edge_weights",
                        side_effect=[torch.tensor([0.4]), torch.tensor([0.1, 0.39])],
                    ) as predict:
                        result = ingredients.recommend_substitutes(
                            data, torch.zeros((6, 8)), 0, 1, category_path=path
                        )
                # onion(1)은 레시피 0에 실제로 연결되지 않았으므로 기준 기여도를 예측
                self.assertEqual(predict.call_args_list[0].args[2].tolist(), [[0], [1]])
                self.assertEqual([item.base_ingredient for item in result], ["ginger", "carrot"])

    def test_substitutes_return_nothing_for_misc_or_empty_candidates(self):
        ingredients = IngredientLinkEncoder(3, 8)
        with TemporaryDirectory() as directory:
            data, path = self._taxonomy_data(directory)
            data["Ingredient"].ingredient_name[4] = "ice"
            with patch.object(ingredients, "edge_weights") as predict:
                self.assertEqual(
                    ingredients.recommend_substitutes(
                        data, torch.zeros((6, 8)), 0, 4, category_path=path
                    ),
                    [],
                )
                # butter의 food_group(fat)에는 다른 재료가 없다
                self.assertEqual(
                    ingredients.recommend_substitutes(
                        data, torch.zeros((6, 8)), 0, 0, category_path=path
                    ),
                    [],
                )
            predict.assert_not_called()

    def test_substitutes_validate_inputs(self):
        ingredients = IngredientLinkEncoder(3, 8)
        embeddings = torch.zeros((6, 8))
        with TemporaryDirectory() as directory:
            data, path = self._taxonomy_data(directory)
            for kwargs in (
                {"recipe_id": -1}, {"recipe_id": 6},
                {"ingredient_id": -1}, {"ingredient_id": 6}, {"top_k": 0},
                {"original_contribution": -0.1}, {"original_contribution": 1.1},
                {"original_contribution": float("nan")},
                {"original_contribution": float("inf")},
            ):
                with self.subTest(kwargs=kwargs):
                    arguments = {"recipe_id": 0, "ingredient_id": 4, **kwargs}
                    with self.assertRaises(ValueError):
                        ingredients.recommend_substitutes(
                            data, embeddings, **arguments, category_path=path
                        )

            names = data["Ingredient"].ingredient_name
            del data["Ingredient"].ingredient_name
            with self.assertRaises(ValueError):
                ingredients.recommend_substitutes(
                    data, embeddings, 0, 4, category_path=path
                )
            data["Ingredient"].ingredient_name = names[:1]
            with self.assertRaises(ValueError):
                ingredients.recommend_substitutes(
                    data, embeddings, 0, 4, category_path=path
                )
            data["Ingredient"].ingredient_name = [f"x{index}" for index in range(6)]
            with self.assertRaisesRegex(ValueError, "category CSV"):
                ingredients.recommend_substitutes(
                    data, embeddings, 0, 4, category_path=path
                )

    def test_taxonomy_rejects_type_in_two_categories(self):
        with TemporaryDirectory() as directory:
            path = write_taxonomy(
                directory,
                [("vegetable", "aromatic", "onion", "onion"),
                 ("vegetable", "vegetable", "onion", "pearl onion")],
            )
            with self.assertRaisesRegex(ValueError, "two categories"):
                read_taxonomy(path)

    def test_real_taxonomy_has_two_types_per_category(self):
        if not SUBSTITUTE_CSV.exists():
            self.skipTest("대체 재료 분류 CSV 없음")
        types = defaultdict(set)
        for entry in read_taxonomy().values():
            types[entry.category].add(entry.base_ingredient)
        self.assertEqual([c for c, found in types.items() if len(found) < 2], [])
        self.assertIn("garlic powder", base_ingredient_members("garlic powder"))

    def _write_contribution_csv(self, directory, rows):
        path = Path(directory) / "contribution.csv"
        lines = ["ingredient,recipe_id,contribution,notes"]
        lines += [f"{name},{recipe},{weight}," for name, recipe, weight in rows]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_recipe_recommendations_cover_every_member_of_base_ingredient(self):
        data, _ = toy_dataset()
        ingredients = IngredientLinkEncoder(3, 8)
        data["Recipe"].raw_id = ["100", "101", "102", "103", "104", "105"]
        embeddings = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.9, 0.1], [0.5, 0.5], [-1.0, 0.0], [0.7, 0.3]]
        )
        before = data.clone()
        with TemporaryDirectory() as directory:
            taxonomy = write_taxonomy(directory, TOY_TAXONOMY)
            # base_ingredient onion: onion, red onion, sweet onion(그래프 재료 노드에 없어도 CSV 연결로 찾음)
            # 999는 그래프에 없는 레시피, 103은 다른 base_ingredient 재료에만 연결
            path = self._write_contribution_csv(
                directory,
                [
                    ("onion", 100, 0.4), ("red onion", 101, 0.2),
                    ("sweet onion", 102, 0.3), ("onion", 104, 0.1),
                    ("Red Onion", 105, 0.5), ("onion", 999, 0.5),
                    ("ginger", 103, 0.1),
                ],
            )
            options = {"contribution_path": path, "category_path": taxonomy}
            with patch.object(ingredients, "edge_weights") as predict:
                ids, similarities = ingredients.recommend_recipes(
                    data, embeddings, recipe_id=0, base_ingredient="onion", **options
                )
                predict.assert_not_called()
            self.assertEqual(ids.tolist(), [2, 5, 1, 4])
            normalized = F.normalize(embeddings, dim=-1)
            self.assertTrue(
                torch.allclose(similarities, normalized[ids] @ normalized[0])
            )

            top, _ = ingredients.recommend_recipes(
                data, embeddings, 0, "onion", top_k=2, **options
            )
            self.assertEqual(top.tolist(), [2, 5])

            # 빼려는 재료가 들어가는 레시피는 제외한다 (이름 대소문자 무시, 없는 재료는 무시)
            filtered, _ = ingredients.recommend_recipes(
                data, embeddings, 0, "onion",
                exclude_ingredients=["Ginger", "red onion", "unknown"], **options
            )
            self.assertEqual(filtered.tolist(), [2, 4])

            # 1단계 모델을 주면 코사인 대신 학습된 쌍 유사도로 순위를 매긴다
            model = RecipePairGraphSAGE(2, 2, 0.0, raw_cosine_stats=(0.5, 0.2))
            learned = torch.tensor([0.2, 0.9, 0.6, 0.1])  # 후보 101, 102, 104, 105 순
            with patch.object(model, "score", return_value=learned) as score:
                ids, similarities = ingredients.recommend_recipes(
                    data, embeddings, 0, "onion", recipe_model=model, **options
                )
            self.assertEqual(score.call_args.args[1].tolist(), [[0, 0, 0, 0], [1, 2, 4, 5]])
            self.assertTrue(torch.equal(score.call_args.args[2], data["Recipe"].x))
            self.assertEqual(ids.tolist(), [2, 4, 1, 5])
            self.assertTrue(torch.allclose(similarities, torch.tensor([0.9, 0.6, 0.2, 0.1])))

            # 기준 레시피 자신만 연결된 base_ingredient는 후보가 없다
            empty, values = ingredients.recommend_recipes(
                data, embeddings, 3, "ginger", **options
            )
            self.assertEqual(empty.numel(), 0)
            self.assertEqual(values.numel(), 0)
            with self.assertRaisesRegex(ValueError, "unknown base ingredient"):
                ingredients.recommend_recipes(data, embeddings, 0, "leek", **options)
        for edge_type in (CONTRIBUTION, REV_CONTRIBUTION):
            self.assertTrue(
                torch.equal(data[edge_type].edge_index, before[edge_type].edge_index)
            )

    def test_recipe_recommendations_validate_inputs(self):
        data, _ = toy_dataset()
        ingredients = IngredientLinkEncoder(3, 8)
        embeddings = torch.zeros((6, 8))
        with TemporaryDirectory() as directory:
            taxonomy = write_taxonomy(directory, TOY_TAXONOMY)
            base = {"recipe_id": 0, "base_ingredient": "onion", "category_path": taxonomy}

            broken = data.clone()
            delattr(broken["Recipe"], "raw_id")
            with self.assertRaises(ValueError):
                ingredients.recommend_recipes(broken, embeddings, **base)

            for kwargs in ({"recipe_id": -1}, {"recipe_id": 6}, {"top_k": 0}):
                with self.subTest(kwargs=kwargs):
                    with self.assertRaises(ValueError):
                        ingredients.recommend_recipes(data, embeddings, **{**base, **kwargs})

            broken = data.clone()
            broken["Recipe"].raw_id = ["0"]
            with self.assertRaises(ValueError):
                ingredients.recommend_recipes(broken, embeddings, **base)

    def test_contribution_weights_and_reverse_edges(self):
        data, targets = toy_dataset()
        self.assertAlmostEqual(data[CONTRIBUTION].edge_weight.tolist()[0], 0.9)
        self.assertTrue(
            torch.equal(
                data[REV_CONTRIBUTION].edge_index, data[CONTRIBUTION].edge_index.flip(0)
            )
        )
        self.assertTrue(
            torch.equal(
                data[REV_CONTRIBUTION].edge_weight, data[CONTRIBUTION].edge_weight
            )
        )
        self.assertTrue(
            torch.allclose(
                targets["train"]["ingredient"][1],
                torch.tensor([0.9, 0.9, 0.0, 0.0, 0.4, 0.4]),
            )
        )
        self.assertEqual(find_recipes_by_ingredient(data, 4).tolist(), [0, 3])

    def test_predicted_edges_do_not_change_scores(self):
        data, _ = toy_dataset()
        recipes = RecipePairGraphSAGE(2, 8, 0.0)
        ingredients = IngredientLinkEncoder(3, 8)
        embeddings = recipes(data)
        pair = torch.tensor([[2], [1]])
        before = ingredients.edge_weights(data, embeddings, pair)
        add_predicted_contribution(data, 2, 1, 0.9)
        self.assertTrue(
            torch.equal(before, ingredients.edge_weights(data, embeddings, pair))
        )
        self.assertNotIn(2, find_recipes_by_ingredient(data, 1).tolist())
        self.assertIn(
            2,
            find_recipes_by_ingredient(
                data, 1, include_predicted=True
            ).tolist(),
        )

    def test_neighbor_message_scales_with_edge_weight(self):
        conv = WeightedSAGEConv(2)
        with torch.no_grad():
            conv.source.weight.copy_(torch.eye(2))
            conv.target.weight.zero_()
            conv.target.bias.zero_()
        source = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        target = torch.zeros((1, 2))
        edges = torch.tensor([[0, 1], [0, 0]])
        actual = conv(source, target, edges, torch.tensor([0.25, 1.0]))
        self.assertTrue(torch.allclose(actual, torch.tensor([[1.625, 2.25]])))
        single_edge = edges[:, :1]
        low = conv(source, target, single_edge, torch.tensor([0.25]))
        high = conv(source, target, single_edge, torch.tensor([1.0]))
        self.assertTrue(torch.allclose(high, low * 4))
        zero = conv(source, target, edges, torch.zeros(2))
        self.assertTrue(torch.equal(zero, target))

    def test_gru_conv_reads_neighbors_in_edge_order(self):
        torch.manual_seed(0)
        conv = GRUSAGEConv(2)
        source = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        target = torch.tensor([[0.5, -0.5], [1.0, 1.0]])
        edges = torch.tensor([[0, 1], [0, 0]])  # 0번 노드의 이웃 2개, 1번 노드는 이웃 없음
        weights = torch.tensor([0.25, 1.0])
        with torch.no_grad():
            actual = conv(source, target, edges, weights)
            _, state = conv.gru(torch.cat((source, weights[:, None]), dim=1)[None])
            expected = conv.target(target[:1]) + conv.source(state[-1])
            self.assertTrue(torch.allclose(actual[:1], expected, atol=1e-6))
            self.assertTrue(torch.allclose(actual[1:], conv.target(target[1:])))
            # 이웃 순서와 엣지 가중치가 메시지에 반영됨
            flipped = conv(source, target, edges.flip(1), weights.flip(0))
            self.assertFalse(torch.allclose(flipped[:1], actual[:1]))
            self.assertFalse(torch.allclose(conv(source, target, edges, torch.zeros(2)), actual))
            empty = conv(source, target, torch.empty((2, 0), dtype=torch.long), torch.empty(0))
            self.assertTrue(torch.allclose(empty, conv.target(target)))

    def test_ingredient_model_checkpoint_round_trip(self):
        torch.manual_seed(0)
        model = IngredientLinkEncoder(3, 8, num_layers=2)
        self.assertEqual(model.num_layers, 2)
        checkpoint = {
            "model": model.state_dict(), "hidden": 8, "num_layers": 2, "ingredient_features": 3,
        }
        loaded = load_ingredient_model(checkpoint)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, loaded.state_dict()[name]))
        old = {key: value for key, value in checkpoint.items() if key != "num_layers"}
        with self.assertRaisesRegex(ValueError, "다시 학습"):
            load_ingredient_model(old)
        with self.assertRaises(ValueError):
            IngredientLinkEncoder(3, 8, num_layers=0)

if __name__ == "__main__":
    unittest.main()
