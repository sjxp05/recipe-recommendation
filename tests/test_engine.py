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
    IngredientLinkEncoder,
    GRUSAGEConv,
    RecipePairGraphSAGE,
    WeightedSAGEConv,
    find_recipes_by_ingredient,
    load_ingredient_model,
    load_recipe_model,
    read_categories,
    sha256,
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

# 카테고리 CSV 행 (ingredient_name, recipe_id, category_name)
#   - recipe_id 빈칸: 기본 카테고리, recipe_id 있음: 그 레시피에서만 적용 (장난감 그래프의 원본 레시피 ID는 r0~r5)
#   - yogurt는 CSV에 없고, salt and pepper는 category_name이 비어 있어 카테고리 없음
TOY_CATEGORIES = [
    ("butter", "", "dairy"),
    ("milk", "", "dairy"),
    ("onion", "", "vegetables"),
    ("onion", "r1", "dairy"),  # 레시피 r1에서만 onion은 dairy
    ("Cream", "", "dairy"),
    ("cream", "r3", "vegetables"),  # 레시피 r3에서만 cream은 vegetables
    ("cheese", "", "dairy"),
    ("salt and pepper", "", ""),
]
# 장난감 그래프 재료 노드 0~5의 이름 (대소문자는 정규화해서 비교)
TOY_NAMES = ["Butter", "yogurt", "milk", "onion", "cream", "cheese"]


def write_categories(directory, rows, name="categories.csv"):
    path = Path(directory) / name
    lines = ["ingredient_name,recipe_id,category_name"] + [",".join(row) for row in rows]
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

            # 해시 검사는 꺼 둠: 데이터 파일이 바뀌어도 이전 체크포인트를 그대로 읽음
            artifact.write_bytes(b"other data")
            reused = load_recipe_model(checkpoint, data, artifact)
            with torch.no_grad():
                self.assertTrue(
                    torch.allclose(expected, reused.score(reused(data), pairs, data["Recipe"].x))
                )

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

    # ---- 대체 재료 추천 ----------------------------------------------------------------
    # 장난감 그래프의 재료 노드 0~5 이름은 TOY_NAMES. 레시피 0에는 butter(0, 0.9), cream(4, 0.4)이 들어 있다.

    def _category_data(self, directory):
        data, _ = toy_dataset()
        data["Ingredient"].ingredient_name = list(TOY_NAMES)
        return data, write_categories(directory, TOY_CATEGORIES)

    def test_substitutes_only_consider_same_category(self):
        ingredients = IngredientLinkEncoder(3, 8)
        with TemporaryDirectory() as directory:
            data, path = self._category_data(directory)
            before = data.clone()
            with patch.object(
                ingredients, "edge_weights", return_value=torch.tensor([0.5, 0.39])
            ) as predict:
                ids, weights = ingredients.recommend_substitutes(
                    data, torch.zeros((6, 8)), 0, 4, top_k=10, category_path=path
                )
        # cream(dairy)의 같은 카테고리: butter(0), milk(2), cheese(5)
        #   butter는 레시피 0에 이미 있어 제외, onion(vegetables)·yogurt(CSV에 없음)도 제외
        self.assertEqual(predict.call_args.args[2].tolist(), [[0, 0], [2, 5]])
        # 기준 기여도 0.4(실제 연결)와 가까운 순: cheese 0.39, milk 0.5
        self.assertEqual(ids.tolist(), [5, 2])
        self.assertTrue(torch.allclose(weights, torch.tensor([0.39, 0.5])))
        for edge_type in (CONTRIBUTION, REV_CONTRIBUTION):
            self.assertTrue(
                torch.equal(data[edge_type].edge_index, before[edge_type].edge_index)
            )
            self.assertTrue(
                torch.equal(data[edge_type].edge_weight, before[edge_type].edge_weight)
            )

    def test_substitutes_return_model_predictions(self):
        data, _ = toy_dataset()
        data["Ingredient"].ingredient_name = list(TOY_NAMES)
        recipes = RecipePairGraphSAGE(2, 8, 0.0)
        ingredients = IngredientLinkEncoder(3, 8)
        embeddings = recipes(data)
        with TemporaryDirectory() as directory:
            path = write_categories(directory, TOY_CATEGORIES)
            ids, weights = ingredients.recommend_substitutes(
                data, embeddings, recipe_id=0, ingredient_id=4, category_path=path
            )
        self.assertEqual(set(ids.tolist()), {2, 5})
        pairs = torch.stack((torch.zeros_like(ids), ids))
        self.assertTrue(
            torch.allclose(weights, ingredients.edge_weights(data, embeddings, pairs))
        )
        differences = (weights - 0.4).abs()
        self.assertTrue((differences[:-1] <= differences[1:]).all().item())

    def test_substitutes_accept_explicit_reference_and_limit_results(self):
        ingredients = IngredientLinkEncoder(3, 8)
        with TemporaryDirectory() as directory:
            data, path = self._category_data(directory)
            with patch.object(
                ingredients, "edge_weights", return_value=torch.tensor([0.5, 0.39])
            ):
                ids, weights = ingredients.recommend_substitutes(
                    data, torch.zeros((6, 8)), 0, 4, top_k=1,
                    original_contribution=0.5, category_path=path,
                )
        self.assertEqual(ids.tolist(), [2])
        self.assertTrue(torch.allclose(weights, torch.tensor([0.5])))

    def test_substitutes_predict_missing_or_previously_predicted_reference(self):
        for predicted_edge in (False, True):
            with self.subTest(predicted_edge=predicted_edge):
                ingredients = IngredientLinkEncoder(3, 8)
                with TemporaryDirectory() as directory:
                    data, path = self._category_data(directory)
                    if predicted_edge:
                        add_predicted_contribution(data, 0, 2, 0.99)
                    with patch.object(
                        ingredients, "edge_weights",
                        side_effect=[torch.tensor([0.4]), torch.tensor([0.3])],
                    ) as predict:
                        ids, _ = ingredients.recommend_substitutes(
                            data, torch.zeros((6, 8)), 0, 2, category_path=path
                        )
                # milk(2)는 레시피 0에 실제로 연결되지 않았으므로 기준 기여도를 예측
                self.assertEqual(predict.call_args_list[0].args[2].tolist(), [[0], [2]])
                # 후보: cheese(5) (butter·cream은 레시피 0에 있음)
                self.assertEqual(ids.tolist(), [5])

    def test_substitutes_return_nothing_without_same_category(self):
        ingredients = IngredientLinkEncoder(3, 8)
        with TemporaryDirectory() as directory:
            data, path = self._category_data(directory)
            with patch.object(ingredients, "edge_weights") as predict:
                # onion(vegetables)과 같은 카테고리의 다른 재료가 없다
                ids, weights = ingredients.recommend_substitutes(
                    data, torch.zeros((6, 8)), 0, 3, category_path=path
                )
            predict.assert_not_called()
        self.assertEqual(ids.numel(), 0)
        self.assertEqual(weights.numel(), 0)

    def test_substitutes_validate_inputs(self):
        ingredients = IngredientLinkEncoder(3, 8)
        embeddings = torch.zeros((6, 8))
        with TemporaryDirectory() as directory:
            data, path = self._category_data(directory)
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

            # 카테고리 CSV에 없는 재료(yogurt)는 대체 후보를 찾을 수 없음
            with self.assertRaisesRegex(ValueError, "category CSV"):
                ingredients.recommend_substitutes(
                    data, embeddings, 0, 1, category_path=path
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

    def test_substitutes_use_recipe_specific_category(self):
        ingredients = IngredientLinkEncoder(3, 8)
        with TemporaryDirectory() as directory:
            data, path = self._category_data(directory)
            # 레시피 1(재료 yogurt, cheese)에서 onion은 dairy → cream(dairy)의 후보
            #   cheese(5)는 레시피 1에 이미 있어 제외
            with patch.object(
                ingredients, "edge_weights", return_value=torch.tensor([0.1, 0.2, 0.3])
            ) as predict:
                ingredients.recommend_substitutes(
                    data, torch.zeros((6, 8)), 1, 4, category_path=path
                )
            self.assertEqual(predict.call_args_list[-1].args[2].tolist(), [[1, 1, 1], [0, 2, 3]])
            # 레시피 3에서 cream은 vegetables → 기본 카테고리가 vegetables인 onion이 후보
            with patch.object(
                ingredients, "edge_weights", return_value=torch.tensor([0.2])
            ) as predict:
                ids, _ = ingredients.recommend_substitutes(
                    data, torch.zeros((6, 8)), 3, 4, category_path=path
                )
            self.assertEqual(predict.call_args.args[2].tolist(), [[3], [3]])
            self.assertEqual(ids.tolist(), [3])
            # 원본 레시피 ID가 없으면 기본 카테고리만 사용 (레시피 3에서도 cream은 dairy)
            del data["Recipe"].raw_id
            with patch.object(
                ingredients, "edge_weights", return_value=torch.tensor([0.2, 0.3])
            ) as predict:
                ingredients.recommend_substitutes(
                    data, torch.zeros((6, 8)), 3, 4, category_path=path
                )
            self.assertEqual(predict.call_args.args[2].tolist(), [[3, 3], [0, 5]])

    def test_read_categories_prefers_recipe_specific_row(self):
        with TemporaryDirectory() as directory:
            table = read_categories(write_categories(directory, TOY_CATEGORIES))
        # 이름은 소문자로 정규화, category_name이 빈 salt and pepper는 카테고리 없음
        self.assertEqual(
            table.default,
            {"butter": "dairy", "milk": "dairy", "onion": "vegetables",
             "cream": "dairy", "cheese": "dairy"},
        )
        self.assertEqual(table.by_recipe, {("r1", "onion"): "dairy", ("r3", "cream"): "vegetables"})
        self.assertEqual(table.classify("Onion", "r1"), "dairy")
        self.assertEqual(table.classify("onion", "r2"), "vegetables")  # 전용 행이 없는 레시피
        self.assertEqual(table.classify("onion"), "vegetables")
        self.assertIsNone(table.classify("salt and pepper", "r1"))

    def test_read_categories_rejects_bad_rows(self):
        with TemporaryDirectory() as directory:
            for name, rows, message in (
                ("conflict.csv", [("milk", "", "dairy"), ("Milk", "", "drinks")], "two categories"),
                ("conflict_recipe.csv", [("milk", "r1", "dairy"), ("milk", "r1", "drinks")], "two categories"),
                ("empty_name.csv", [(" ", "", "dairy")], "empty ingredient"),
            ):
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ValueError, message):
                        read_categories(write_categories(directory, rows, name=name))
            old = Path(directory) / "old.csv"
            old.write_text("ingredient,category_name\nmilk,dairy\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "needs columns"):
                read_categories(old)

    def _write_contribution_csv(self, directory, rows):
        path = Path(directory) / "contribution.csv"
        lines = ["ingredient,recipe_id,contribution,notes"]
        lines += [f"{name},{recipe},{weight}," for name, recipe, weight in rows]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_recipe_recommendations_use_csv_links_ranked_by_similarity(self):
        data, _ = toy_dataset()
        ingredients = IngredientLinkEncoder(3, 8)
        data["Recipe"].raw_id = ["100", "101", "102", "103", "104", "105"]
        data["Ingredient"].ingredient_name = [
            "salt", "egg", "milk", "flour", "Garlic", "sugar"
        ]
        embeddings = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.9, 0.1], [0.5, 0.5], [-1.0, 0.0], [0.7, 0.3]]
        )
        before = data.clone()
        with TemporaryDirectory() as directory:
            # 999는 그래프에 없는 레시피, 103은 다른 재료에만 연결
            path = self._write_contribution_csv(
                directory,
                [
                    ("garlic", 100, 0.4), ("garlic", 101, 0.2),
                    ("garlic", 102, 0.3), ("garlic", 104, 0.1),
                    ("garlic", 105, 0.5), ("garlic", 999, 0.5),
                    ("salt", 103, 0.1), ("sugar", 105, 0.2),
                ],
            )
            options = {"contribution_path": path}
            with patch.object(ingredients, "edge_weights") as predict:
                ids, similarities = ingredients.recommend_recipes(
                    data, embeddings, ingredient_id=4, recipe_id=0, **options
                )
                predict.assert_not_called()
            self.assertEqual(ids.tolist(), [2, 5, 1, 4])
            normalized = F.normalize(embeddings, dim=-1)
            self.assertTrue(
                torch.allclose(similarities, normalized[ids] @ normalized[0])
            )

            top, _ = ingredients.recommend_recipes(
                data, embeddings, ingredient_id=4, recipe_id=0, top_k=2, **options
            )
            self.assertEqual(top.tolist(), [2, 5])

            # 빼려는 재료가 들어가는 레시피는 제외한다 (이름 대소문자 무시, 없는 재료는 무시)
            filtered, _ = ingredients.recommend_recipes(
                data, embeddings, ingredient_id=4, recipe_id=0,
                exclude_ingredients=["Sugar", "unknown"], **options
            )
            self.assertEqual(filtered.tolist(), [2, 1, 4])

            # 1단계 모델을 주면 코사인 대신 학습된 쌍 유사도로 순위를 매긴다
            model = RecipePairGraphSAGE(2, 2, 0.0, raw_cosine_stats=(0.5, 0.2))
            learned = torch.tensor([0.2, 0.9, 0.6, 0.1])  # 후보 101, 102, 104, 105 순
            with patch.object(model, "score", return_value=learned) as score:
                ids, similarities = ingredients.recommend_recipes(
                    data, embeddings, ingredient_id=4, recipe_id=0,
                    recipe_model=model, **options
                )
            self.assertEqual(score.call_args.args[1].tolist(), [[0, 0, 0, 0], [1, 2, 4, 5]])
            self.assertTrue(torch.equal(score.call_args.args[2], data["Recipe"].x))
            self.assertEqual(ids.tolist(), [2, 4, 1, 5])
            self.assertTrue(torch.allclose(similarities, torch.tensor([0.9, 0.6, 0.2, 0.1])))

            # 기준 레시피 자신만 연결된 재료는 후보가 없다
            empty, values = ingredients.recommend_recipes(
                data, embeddings, ingredient_id=0, recipe_id=3, **options
            )
            self.assertEqual(empty.numel(), 0)
            self.assertEqual(values.numel(), 0)
        for edge_type in (CONTRIBUTION, REV_CONTRIBUTION):
            self.assertTrue(
                torch.equal(data[edge_type].edge_index, before[edge_type].edge_index)
            )

    def test_recipe_recommendations_validate_inputs(self):
        data, _ = toy_dataset()
        ingredients = IngredientLinkEncoder(3, 8)
        embeddings = torch.zeros((6, 8))
        base = {"recipe_id": 0, "ingredient_id": 4, "contribution_path": "unused.csv"}

        # 그래프에 원본 ID/재료 이름 대응이 없으면 거부
        for store, attribute in (("Recipe", "raw_id"), ("Ingredient", "ingredient_name")):
            with self.subTest(missing=attribute):
                broken = data.clone()
                delattr(broken[store], attribute)
                with self.assertRaises(ValueError):
                    ingredients.recommend_recipes(broken, embeddings, **base)

        for kwargs in (
            {"recipe_id": -1}, {"recipe_id": 6},
            {"ingredient_id": -1}, {"ingredient_id": 6}, {"top_k": 0},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ingredients.recommend_recipes(data, embeddings, **{**base, **kwargs})

        for attribute, store in (("raw_id", "Recipe"), ("ingredient_name", "Ingredient")):
            with self.subTest(short=attribute):
                broken = data.clone()
                setattr(broken[store], attribute, ["0"])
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
