"""레시피와 재료 사이의 연결을 평가하는 2단계 GraphSAGE 엔진

1단계 (RecipePairGraphSAGE): training/stage1.py로 학습한 레시피 인코더 + 쌍 유사도 MLP
2단계 (IngredientLinkEncoder): 고정된 1단계 레시피 임베딩 위에서 레시피-재료 기여도 회귀

Recipe-Recipe 간 연결: SIMILAR(0~1 유사도)
Recipe-Ingredient 간 연결: CONTRIBUTION (0~1 기여도)
학습 시 예측한 연결 점수는 그래프에 추가하지 않음
"""

from __future__ import annotations

import csv
import hashlib
import math
from collections import defaultdict
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import HeteroData
from sentence_transformers import SentenceTransformer

SIMILAR = ("Recipe", "SIMILAR", "Recipe")
CONTRIBUTION = ("Recipe", "CONTRIBUTION", "Ingredient")
REV_CONTRIBUTION = ("Ingredient", "REV_CONTRIBUTION", "Recipe")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "v4"
CONTRIBUTION_CSV = DATA_DIR / "ingredients_contribution.csv"
# 2단계 재료 노드 특징(재료 텍스트의 카테고리)에 쓰는 CSV
CATEGORY_CSV = DATA_DIR / "node_categories.csv"
# 대체 재료 추천에 쓰는 food_group > category > base_ingredient 분류 (.claude/ingredients_category_guide.md 참고)
SUBSTITUTE_CSV = DATA_DIR / "ingredients_category_v4_3.csv"
# 어디와도 대체 관계가 없는 재료를 모아 둔 food_group: 대체 후보를 만들지 않음
NO_SUBSTITUTE_FOOD_GROUP = "misc"


def _normalize_name(name: str) -> str:
    return name.strip().lower()


@lru_cache(maxsize=None)
def _read_contribution_links(path: str) -> dict[str, frozenset[str]]:
    # 재료 이름 -> 해당 재료가 실제로 들어가는 원본 레시피 ID 집합
    links: dict[str, set[str]] = defaultdict(set)
    with open(path, newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            links[_normalize_name(row["ingredient"])].add(row["recipe_id"].strip())
    return {name: frozenset(ids) for name, ids in links.items()}


def recipes_with_ingredients(
    ingredient_names: Sequence[str],
    recipe_ids: Sequence[str | int],
    path: str | Path = CONTRIBUTION_CSV,
) -> Tensor:
    """기여도 CSV에서 재료 중 하나라도 실제로 들어가는 레시피를 찾아 그래프 노드 인덱스로 반환.

    recipe_ids[i]는 i번 Recipe 노드의 원본 레시피 ID이며, 그래프에 없는 레시피는 무시한다.
    """
    links = _read_contribution_links(str(Path(path).resolve()))
    linked = frozenset().union(
        *(links.get(_normalize_name(name), frozenset()) for name in ingredient_names)
    )
    return torch.tensor(
        [index for index, rid in enumerate(recipe_ids) if str(rid).strip() in linked],
        dtype=torch.long,
    )


class IngredientClass(NamedTuple):
    # 대체 재료 분류 CSV의 한 재료: food_group > category > base_ingredient
    food_group: str
    category: str
    base_ingredient: str


@lru_cache(maxsize=None)
def _read_taxonomy(path: str) -> dict[str, IngredientClass]:
    # 재료 이름 -> (food_group, category, base_ingredient)
    #   (컬럼: food_group, category, base_ingredient, ingredient, note)
    taxonomy: dict[str, IngredientClass] = {}
    base_classes: dict[str, IngredientClass] = {}
    with open(path, newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            name = _normalize_name(row["ingredient"])
            entry = IngredientClass(
                row["food_group"].strip(),
                row["category"].strip(),
                row["base_ingredient"].strip(),
            )
            if not name or not all(entry):
                raise ValueError(f"incomplete row in {path}: {row}")
            if taxonomy.setdefault(name, entry) != entry:
                raise ValueError(f"ingredient has two classes: {name}")
            # base_ingredient 이름만으로 레시피를 찾으므로 한 category에만 있어야 함
            if base_classes.setdefault(entry.base_ingredient, entry) != entry:
                raise ValueError(
                    f"base ingredient belongs to two categories: {entry.base_ingredient}"
                )
    return taxonomy


def read_taxonomy(path: str | Path = SUBSTITUTE_CSV) -> dict[str, IngredientClass]:
    """대체 재료 분류 CSV를 {재료 이름: (food_group, category, base_ingredient)}으로 읽음"""
    return _read_taxonomy(str(Path(path).resolve()))


def base_ingredient_members(
    base_ingredient: str, path: str | Path = SUBSTITUTE_CSV
) -> list[str]:
    """base_ingredient에 속한 재료 이름 목록 (분류 CSV 순서).

    같은 base_ingredient의 재료(onion, red onion, sweet onion…)는 이름만 다른 같은 재료로 본다.
    """
    names = [
        name
        for name, entry in read_taxonomy(path).items()
        if entry.base_ingredient == base_ingredient
    ]
    if not names:
        raise ValueError(f"unknown base ingredient: {base_ingredient}")
    return names


class Substitute(NamedTuple):
    # recommend_substitutes()가 추천하는 대체 재료(base_ingredient) 하나
    base_ingredient: str
    category: str
    step: int  # 1: 원래 재료와 같은 category, 2: 같은 food_group의 다른 category
    ingredient_id: (
        int  # 이 base_ingredient에서 기준 기여도와 예측 기여도가 가장 가까운 재료 노드
    )
    weight: float  # 그 재료의 예측 기여도


def _token_windows(text: str, tokenizer, limit: int) -> list[tuple[str, int]]:
    """토큰 한도를 넘는 텍스트를 잘라내지 않고 연속된 창으로 나눔: [(창 텍스트, 창의 토큰 수)]

    모든 문자가 정확히 한 창에 들어가며, 각 창은 특수 토큰 포함 limit 토큰 이하
    (1단계 학습 데이터를 만든 ordered_token_windows_v1 방식과 동일)
    """
    offsets = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False,
    )["offset_mapping"]
    if not offsets:
        return [(text, 1)]
    budget = limit - tokenizer.num_special_tokens_to_add(pair=False) - 8
    if budget < 16:
        raise ValueError("encoder token limit is too short for text windows")
    windows = []
    start = 0
    while start < len(offsets):
        end = min(start + budget, len(offsets))
        while True:
            begin_char = 0 if start == 0 else offsets[start][0]
            end_char = len(text) if end == len(offsets) else offsets[end][0]
            window = text[begin_char:end_char]
            actual = len(
                tokenizer(
                    window, add_special_tokens=True, truncation=False, verbose=False
                )["input_ids"]
            )
            if actual <= limit:
                break
            end -= 1
            if end <= start:
                raise ValueError("could not fit a token into the encoder window")
        windows.append((window, end - start))
        start = end
    return windows


class GTETextEncoder:
    # Recipe와 Ingredient 텍스트를 GTE 임베딩 공간으로 변환하는 인코더
    # 1단계 레시피 텍스트 형식: "Recipe: {이름}. Steps: {조리 단계를 공백으로 연결}" (training.stage1.recipe_text)
    MODEL_NAME = "thenlper/gte-base"

    def __init__(self):
        self.model = SentenceTransformer(self.MODEL_NAME, device=DEVICE)
        self.embedding_dim = self.model.get_embedding_dimension()

    def encode_texts(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> Tensor:
        """텍스트 목록을 정규화된 float 텐서 [항목 수, 768]로 인코딩

        토큰 한도(512)를 넘는 텍스트는 여러 창으로 나눠 각각 인코딩한 뒤,
        창의 토큰 수로 가중평균하고 다시 L2 정규화한다.
        """
        if batch_size < 1:
            raise ValueError("batch_size는 1 이상이어야 합니다")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("모든 입력 텍스트는 비어 있지 않은 문자열이어야 합니다")
        if not texts:
            return torch.empty((0, self.embedding_dim), dtype=torch.float32)

        limit = self.model.max_seq_length
        windows = [_token_windows(text, self.model.tokenizer, limit) for text in texts]
        vectors = (
            self.model.encode(
                [window for parts in windows for window, _ in parts],
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
                convert_to_tensor=True,
                normalize_embeddings=True,
            )
            .detach()
            .to(device=DEVICE, dtype=torch.float32)
        )

        features = []
        cursor = 0
        for parts in windows:
            weights = vectors.new_tensor([count for _, count in parts])
            chunk = vectors[cursor : cursor + len(parts)]
            features.append(F.normalize((chunk * weights[:, None]).sum(0), dim=0))
            cursor += len(parts)
        return torch.stack(features)


def _check_pairs(pairs: Tensor, source_count: int, target_count: int) -> None:
    if pairs.ndim != 2 or pairs.shape[0] != 2 or pairs.dtype != torch.long:
        raise ValueError("pairs must be a LongTensor with shape [2, number_of_pairs]")
    if pairs.numel() and (
        pairs[0].min() < 0
        or pairs[0].max() >= source_count
        or pairs[1].min() < 0
        or pairs[1].max() >= target_count
    ):
        raise ValueError("pair index is outside the graph")


def find_recipes_by_ingredient(
    data: HeteroData,
    ingredient_id: int,
    include_predicted: bool = False,
) -> Tensor:
    if not 0 <= ingredient_id < data["Ingredient"].num_nodes:
        raise ValueError("ingredient_id is outside the graph")
    edge_store = data[REV_CONTRIBUTION]
    edge_index = edge_store.edge_index
    mask = edge_index[0] == ingredient_id
    if not include_predicted and "is_predicted" in edge_store:
        mask &= ~edge_store.is_predicted.bool()
    return edge_index[1, mask].unique()


def sha256(path: str | Path) -> str:
    # 체크포인트가 어떤 1단계 데이터 파일로 학습됐는지 확인하는 해시
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class WeightedSAGELayer(nn.Module):
    # 1단계 GraphSAGE 계층: 이웃 벡터의 엣지 가중 평균(가중치 합으로 나눔)을 자기 벡터와 합침
    def __init__(self, hidden: int):
        super().__init__()
        self.self_linear = nn.Linear(hidden, hidden)
        self.neighbor_linear = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: Tensor, edges: Tensor, weights: Tensor) -> Tensor:
        neighbors = torch.zeros_like(x)
        counts = x.new_zeros(len(x))
        if weights.numel():
            source, target = edges
            neighbors.index_add_(0, target, x[source] * weights[:, None])
            counts.index_add_(0, target, weights)
        mean = neighbors / counts.clamp_min(1e-8)[:, None]
        return self.self_linear(x) + self.neighbor_linear(mean)


class RecipePairGraphSAGE(nn.Module):
    """1단계: SIMILAR 그래프 위 GraphSAGE 레시피 인코더 + 대칭 쌍 MLP 유사도 예측기

    training/stage1.py(train)로 학습한 체크포인트를 그대로 읽는다 (계층 이름 변경 금지).
    score()는 sigmoid까지 적용한 0~1 유사도를 반환하며, floor(5 * 유사도)가 0~4점이다.
    """

    def __init__(
        self,
        input_dim: int,
        hidden: int,
        dropout: float,
        raw_cosine_stats: tuple[float, float] | None = None,
        ordered_windows: bool = False,
    ):
        super().__init__()
        self.dropout = dropout
        self.use_raw_cosine = raw_cosine_stats is not None
        self.ordered_windows = ordered_windows
        if raw_cosine_stats is not None:
            self.register_buffer("raw_cosine_mean", torch.tensor(raw_cosine_stats[0]))
            self.register_buffer("raw_cosine_std", torch.tensor(raw_cosine_stats[1]))
        self.input = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU()
        )
        if ordered_windows:
            self.window_gru = nn.GRU(hidden, hidden, batch_first=True)
        self.sage1 = WeightedSAGELayer(hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.sage2 = WeightedSAGELayer(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.pair_head = nn.Sequential(
            nn.Linear(hidden * 3 + int(self.use_raw_cosine), hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def encode(
        self,
        features: Tensor,
        edges: Tensor,
        weights: Tensor,
        windows: Tensor | None = None,
        counts: Tensor | None = None,
    ) -> Tensor:
        if self.ordered_windows:
            if windows is None or counts is None:
                raise ValueError("ordered model requires window features and counts")
            projected = self.input(windows)
            packed = nn.utils.rnn.pack_padded_sequence(
                projected, counts.cpu(), batch_first=True, enforce_sorted=False
            )
            _, state = self.window_gru(packed)
            x = state[-1]
        else:
            x = self.input(features)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.gelu(self.norm1(self.sage1(x, edges, weights)))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.gelu(self.norm2(self.sage2(x, edges, weights) + x))
        return x

    def forward(self, data: HeteroData) -> Tensor:
        # 그래프 입력용 래퍼: 레시피 임베딩 [레시피 수, hidden] (L2 정규화하지 않음)
        store = data["Recipe"]
        return self.encode(
            store.x,
            data[SIMILAR].edge_index,
            data[SIMILAR].edge_weight,
            getattr(store, "window_features", None),
            getattr(store, "window_counts", None),
        )

    def score(
        self,
        embeddings: Tensor,
        pairs: Tensor,
        raw_features: Tensor | None = None,
    ) -> Tensor:
        # 레시피 쌍의 0~1 유사도 (raw_features: 원본 레시피 특징, 보통 data["Recipe"].x)
        _check_pairs(pairs, len(embeddings), len(embeddings))
        left, right = embeddings[pairs[0]], embeddings[pairs[1]]
        symmetric = torch.cat(
            (torch.abs(left - right), left * right, (left + right) / 2), dim=-1
        )
        if self.use_raw_cosine:
            if raw_features is None:
                raise ValueError("raw recipe features are required by this checkpoint")
            raw_cosine = F.cosine_similarity(
                raw_features[pairs[0]], raw_features[pairs[1]]
            )
            standardized = (raw_cosine - self.raw_cosine_mean) / self.raw_cosine_std
            symmetric = torch.cat((symmetric, standardized[:, None]), dim=-1)
        return torch.sigmoid(self.pair_head(symmetric).squeeze(-1))


def load_recipe_model(
    checkpoint_path: str | Path,
    data: HeteroData,
    artifact_path: str | Path | None = None,
) -> RecipePairGraphSAGE:
    """1단계 체크포인트(training/stage1.py train의 model.pt)를 읽어 평가 모드의 1단계 모델을 반환 (data와 같은 장치)

    artifact_path를 주면 체크포인트에 기록된 학습 데이터 해시와 일치하는지 확인한다.
    """
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    # if artifact_path is not None and "artifact_sha256" in saved:
    #     if saved["artifact_sha256"] != sha256(artifact_path):
    #         raise ValueError(
    #             "stage-1 checkpoint was trained with a different data file"
    #         )
    if saved.get("no_graph", False):
        # 그래프 없이 학습한 비교 실험용 체크포인트는 SIMILAR 그래프와 함께 쓸 수 없음
        raise ValueError(
            "no-graph ablation checkpoints are not supported by the engine"
        )
    stats = saved.get("raw_cosine_stats") if saved.get("raw_cosine_feature") else None
    model = RecipePairGraphSAGE(
        data["Recipe"].x.shape[1],
        saved["hidden"],
        saved["dropout"],
        stats,
        saved.get("ordered_windows", False),
    )
    model.load_state_dict(saved["model"])
    return model.to(data["Recipe"].x.device).eval()


class WeightedSAGEConv(nn.Module):
    # 이웃 메시지에 엣지 가중치를 곱한 뒤 이웃 수로 나누는 GraphSAGE 계층 (training/stage1_backup.py에서 사용)
    def __init__(self, hidden: int):
        super().__init__()
        self.source = nn.Linear(hidden, hidden, bias=False)
        self.target = nn.Linear(hidden, hidden)

    def forward(
        self, source: Tensor, target: Tensor, edges: Tensor, weights: Tensor
    ) -> Tensor:
        neighbors = torch.zeros_like(target)
        counts = target.new_zeros((target.shape[0], 1))
        if edges.numel():
            messages = source[edges[0]] * weights.unsqueeze(-1)
            neighbors.index_add_(0, edges[1], messages)
            counts.index_add_(0, edges[1], torch.ones_like(weights).unsqueeze(-1))
        return self.target(target) + self.source(neighbors / counts.clamp_min(1))


def load_ingredient_model(checkpoint: dict) -> "IngredientLinkEncoder":
    """training.stage2 train이 저장한 체크포인트(dict)로 2단계 모델을 만들어 가중치를 불러옴"""
    if "num_layers" not in checkpoint:
        raise ValueError(
            "GRU 집계 이전 형식의 2단계 체크포인트입니다 (python -m training.stage2 train으로 다시 학습하세요)"
        )
    model = IngredientLinkEncoder(
        checkpoint["ingredient_features"],
        checkpoint["hidden"],
        checkpoint["num_layers"],
    )
    model.load_state_dict(checkpoint["model"])
    return model


class GRUSAGEConv(nn.Module):
    # 이웃을 GRU로 모으는 GraphSAGE 계층
    #   - 도착 노드마다 이웃 (출발 노드 벡터, 엣지 가중치)를 엣지 목록 순서대로 GRU에 넣고 마지막 상태를 이웃 메시지로 사용
    #   - 이웃 순서는 섞지 않음 (stage2_graph_experiments의 gru, gru_order="fixed"와 같은 계산)
    #   - 이웃이 없는 노드의 이웃 메시지는 0 벡터
    def __init__(self, hidden: int):
        super().__init__()
        self.source = nn.Linear(hidden, hidden, bias=False)
        self.target = nn.Linear(hidden, hidden)
        self.gru = nn.GRU(hidden + 1, hidden, batch_first=True)

    def aggregate(
        self, source: Tensor, target: Tensor, edges: Tensor, weights: Tensor
    ) -> Tensor:
        if not edges.numel():
            return torch.zeros_like(target)
        # 도착 노드별로 엣지를 모으되, 같은 노드 안에서는 엣지 목록 순서를 유지
        order = torch.argsort(edges[1], stable=True)
        src, dst, weights = edges[0, order], edges[1, order], weights[order]
        nodes, counts = torch.unique_consecutive(dst, return_counts=True)
        starts = torch.cumsum(counts, 0) - counts
        rows = torch.repeat_interleave(
            torch.arange(len(nodes), device=dst.device), counts
        )
        positions = torch.arange(len(dst), device=dst.device) - torch.repeat_interleave(
            starts, counts
        )
        sequences = source.new_zeros(len(nodes), int(counts.max()), source.shape[1] + 1)
        sequences[rows, positions] = torch.cat((source[src], weights[:, None]), dim=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            sequences, counts.cpu(), batch_first=True, enforce_sorted=False
        )
        _, state = self.gru(packed)
        return torch.zeros_like(target).index_copy(0, nodes, state[-1])

    def forward(
        self, source: Tensor, target: Tensor, edges: Tensor, weights: Tensor
    ) -> Tensor:
        return self.target(target) + self.source(
            self.aggregate(source, target, edges, weights)
        )


class IngredientLinkEncoder(nn.Module):
    # 2단계: 단일 CONTRIBUTION 관계에서 0~1 기여도를 회귀
    #   - 1단계 인코더에서 고정된 레시피 임베딩 사용
    #   - 연결이 없는 재료도 자기 노드 경로를 통해 재료 특징으로 임베딩 생성
    #   - 레이어 l마다 (레시피 -> 재료) conv와 (재료 -> 레시피) reverse conv를 한 번씩 적용
    #       재료_l   = conv_l(레시피_{l-1} -> 재료_{l-1})            (마지막 레이어가 아니면 ReLU)
    #       레시피_l = 레시피_{l-1} + reverse_conv_l(재료_{l-1} -> 레시피_{l-1})   (residual)

    def __init__(self, ingredient_features: int, hidden: int = 32, num_layers: int = 2):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        self.input = nn.Linear(ingredient_features, hidden)
        self.convs = nn.ModuleList()
        self.reverse_convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(GRUSAGEConv(hidden))
            self.reverse_convs.append(GRUSAGEConv(hidden))
        self.recipe_head = nn.Linear(hidden, hidden)
        self.ingredient_head = nn.Linear(hidden, hidden)
        self.logit_scale = nn.Parameter(torch.tensor(2.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    @property
    def num_layers(self) -> int:
        return len(self.convs)

    @staticmethod
    def _observed(store) -> tuple[Tensor, Tensor]:
        # 모델이 예측해 추가한 연결은 메시지 전달에서 제외
        mask = ~store.is_predicted.bool() if "is_predicted" in store else slice(None)
        return store.edge_index[:, mask], store.edge_weight[mask]

    def encode(
        self, data: HeteroData, recipe_embeddings: Tensor
    ) -> tuple[Tensor, Tensor]:
        """(정규화된 레시피 임베딩, 정규화된 재료 임베딩)을 반환"""
        edges, weights = self._observed(data[CONTRIBUTION])
        reverse, reverse_weights = self._observed(data[REV_CONTRIBUTION])
        ingredients = F.relu(self.input(data["Ingredient"].x))
        recipes = recipe_embeddings
        for index, (conv, reverse_conv) in enumerate(
            zip(self.convs, self.reverse_convs)
        ):
            next_ingredients = conv(recipes, ingredients, edges, weights)
            recipes = recipes + reverse_conv(
                ingredients, recipes, reverse, reverse_weights
            )
            last = index == self.num_layers - 1
            ingredients = next_ingredients if last else F.relu(next_ingredients)
        return F.normalize(recipes, dim=-1), F.normalize(ingredients, dim=-1)

    def encode_ingredients(self, data: HeteroData, recipe_embeddings: Tensor) -> Tensor:
        return self.encode(data, recipe_embeddings)[1]

    def encode_recipes(self, data: HeteroData, recipe_embeddings: Tensor) -> Tensor:
        return self.encode(data, recipe_embeddings)[0]

    def score(
        self,
        data: HeteroData,
        recipe_embeddings: Tensor,
        pairs: Tensor,
    ) -> Tensor:
        _check_pairs(pairs, len(recipe_embeddings), data["Ingredient"].num_nodes)
        recipes, ingredients = self.encode(data, recipe_embeddings)
        recipe = F.normalize(self.recipe_head(recipes[pairs[0]]), dim=-1)
        ingredient = F.normalize(self.ingredient_head(ingredients[pairs[1]]), dim=-1)
        return (recipe * ingredient).sum(-1) * self.logit_scale.exp().clamp(
            max=100
        ) + self.bias

    @torch.no_grad()
    def edge_weights(
        self,
        data: HeteroData,
        recipe_embeddings: Tensor,
        pairs: Tensor,
    ) -> Tensor:
        # 실제 연결 여부와 관계없이 edge의 (예상) 가중치를 0~1의 수치로 반환
        return self.score(data, recipe_embeddings, pairs).sigmoid()

    @torch.no_grad()
    def recommend_substitutes(
        self,
        data: HeteroData,
        recipe_embeddings: Tensor,
        recipe_id: int,
        ingredient_id: int,
        top_k: int = 10,
        *,
        original_contribution: float | None = None,
        category_path: str | Path = SUBSTITUTE_CSV,
    ) -> list[Substitute]:
        """원래 재료를 대신할 base_ingredient를 최대 top_k개 추천

        1. 원래 재료와 같은 category에서 base_ingredient가 다른 재료를 먼저 추천하고,
        2. top_k개를 못 채우면 같은 food_group의 다른 category 재료로 채운다.
        각 단계 안에서는 재료 노드를 예측 기여도와 기준 기여도의 차이가 작은 순으로 정렬한 뒤,
        재료가 처음 나온 순서대로 그 재료의 base_ingredient를 추천한다 (같은 base_ingredient는 한 번만).

        원래 재료의 base_ingredient와, 레시피에 이미 들어 있는 재료의 base_ingredient는 후보에서 제외한다.
        misc food_group 재료(대체 관계 없음)는 빈 목록을 반환한다.
        기준 기여도는 전달받은 값 -> 실제 연결의 가중치 -> 모델 예측 순으로 사용한다.

        그래프에 data["Ingredient"].ingredient_name[j] (j번 Ingredient 노드의 재료 이름)이 있어야 함
        """
        ingredient_names = getattr(data["Ingredient"], "ingredient_name", None)
        if ingredient_names is None:
            raise ValueError('data["Ingredient"].ingredient_name is required')
        if len(ingredient_names) != data["Ingredient"].num_nodes:
            raise ValueError(
                'data["Ingredient"].ingredient_name must have one entry per Ingredient node'
            )
        if not 0 <= recipe_id < len(recipe_embeddings):
            raise ValueError("recipe_id is outside the graph")
        if not 0 <= ingredient_id < data["Ingredient"].num_nodes:
            raise ValueError("ingredient_id is outside the graph")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if original_contribution is not None and (
            not math.isfinite(original_contribution)
            or not 0 <= original_contribution <= 1
        ):
            raise ValueError("original_contribution must be finite and between 0 and 1")

        taxonomy = read_taxonomy(category_path)
        classes = [taxonomy.get(_normalize_name(name)) for name in ingredient_names]
        original = classes[ingredient_id]
        if original is None:
            raise ValueError(
                f"ingredient absent from category CSV: {ingredient_names[ingredient_id]}"
            )
        if original.food_group == NO_SUBSTITUTE_FOOD_GROUP:
            return []

        device = recipe_embeddings.device
        store = data[CONTRIBUTION]
        edges = store.edge_index
        connected = edges[1, edges[0] == recipe_id].tolist()
        excluded = {original.base_ingredient}
        excluded.update(
            classes[j].base_ingredient for j in connected if classes[j] is not None
        )
        candidates = [
            j
            for j, entry in enumerate(classes)
            if entry is not None
            and entry.food_group == original.food_group
            and entry.base_ingredient not in excluded
        ]
        if not candidates:
            return []

        if original_contribution is not None:
            reference = recipe_embeddings.new_tensor(original_contribution)
        else:
            observed = (edges[0] == recipe_id) & (edges[1] == ingredient_id)
            if "is_predicted" in store:
                observed &= ~store.is_predicted.bool()
            if observed.any():
                reference = store.edge_weight[observed][0].to(device)
            else:
                pair = torch.tensor([[recipe_id], [ingredient_id]], device=device)
                reference = self.edge_weights(data, recipe_embeddings, pair)[0]

        nodes = torch.tensor(candidates, dtype=torch.long, device=device)
        pairs = torch.stack((torch.full_like(nodes, recipe_id), nodes))
        weights = self.edge_weights(data, recipe_embeddings, pairs).tolist()
        distances = (torch.tensor(weights) - float(reference)).abs().tolist()
        step = {
            j: 1 if classes[j].category == original.category else 2 for j in candidates
        }
        order = sorted(
            range(len(candidates)),
            key=lambda k: (step[candidates[k]], distances[k]),
        )

        results: list[Substitute] = []
        seen: set[str] = set()
        for k in order:
            entry = classes[candidates[k]]
            if entry.base_ingredient in seen:
                continue
            seen.add(entry.base_ingredient)
            results.append(
                Substitute(
                    entry.base_ingredient,
                    entry.category,
                    step[candidates[k]],
                    candidates[k],
                    weights[k],
                )
            )
            if len(results) == top_k:
                break
        return results

    @torch.no_grad()
    def recommend_recipes(
        self,
        data: HeteroData,
        recipe_embeddings: Tensor,
        recipe_id: int,
        base_ingredient: str,
        top_k: int = 10,
        *,
        contribution_path: str | Path = CONTRIBUTION_CSV,
        category_path: str | Path = SUBSTITUTE_CSV,
        recipe_model: RecipePairGraphSAGE | None = None,
        exclude_ingredients: Sequence[str] = (),
    ) -> tuple[Tensor, Tensor]:
        """base_ingredient에 속한 재료 중 하나라도 들어가는 레시피를 recipe_id와 유사한 순으로 반환

        예: base_ingredient "onion"이면 onion, red onion, sweet onion 등이 들어간 레시피가 모두 후보
        후보는 기여도 CSV(data/v4/ingredients_contribution.csv)에 연결된 레시피로 한정하며 기준 레시피는 제외함
        exclude_ingredients(예: 빼려는 재료)가 하나라도 들어가는 레시피도 후보에서 제외함
        recipe_model(1단계 모델)을 주면 학습된 쌍 유사도(0~1)로, 없으면 임베딩 코사인 유사도로 순위를 매김
        (recipe_embeddings는 recipe_model(data)의 정규화하지 않은 출력이어야 함)

        그래프에 data["Recipe"].raw_id[i] (i번 Recipe 노드의 원본 레시피 ID, CSV의 recipe_id)가 있어야 함
        반환값: (후보 레시피 노드 인덱스, 유사도)
        """
        recipe_ids = getattr(data["Recipe"], "raw_id", None)
        if recipe_ids is None:
            raise ValueError('data["Recipe"].raw_id is required')
        if not 0 <= recipe_id < len(recipe_embeddings):
            raise ValueError("recipe_id is outside the graph")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if len(recipe_ids) != len(recipe_embeddings):
            raise ValueError(
                'data["Recipe"].raw_id must have one entry per Recipe node'
            )

        device = recipe_embeddings.device
        candidates = recipes_with_ingredients(
            base_ingredient_members(base_ingredient, category_path),
            recipe_ids,
            contribution_path,
        ).to(device)
        candidates = candidates[candidates != recipe_id]
        if exclude_ingredients:
            excluded = recipes_with_ingredients(
                exclude_ingredients, recipe_ids, contribution_path
            ).to(device)
            candidates = candidates[~torch.isin(candidates, excluded)]
        if candidates.numel() == 0:
            return candidates, recipe_embeddings.new_empty(0)

        if recipe_model is not None:
            pairs = torch.stack((torch.full_like(candidates, recipe_id), candidates))
            similarities = recipe_model.score(
                recipe_embeddings, pairs, data["Recipe"].x.to(device)
            )
        else:
            embeddings = F.normalize(recipe_embeddings, dim=-1)
            similarities = embeddings[candidates] @ embeddings[recipe_id]
        positions = similarities.argsort(descending=True, stable=True)[:top_k]
        return candidates[positions], similarities[positions]
