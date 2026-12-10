# recipe-recommendation

소프트웨어응용 추천 시스템 설계 프로젝트

## GraphSAGE 2단계 추천 엔진 구조

#### 텍스트 입력 인코딩

`GTETextEncoder` (`thenlper/gte-base`): Recipe와 Ingredient 텍스트를 768차원 L2 정규화 임베딩으로 변환

- 최대 입력 길이(512토큰)를 넘는 텍스트는 잘라내지 않고 연속된 토큰 창으로 나눠 각각 인코딩 (`ordered_token_windows_v1`)
    - 창 하나는 특수 토큰 포함 512토큰 이하, 모든 문자가 정확히 한 창에 포함
    - 창별 임베딩을 창의 토큰 수로 가중평균한 뒤 다시 L2 정규화
- 1단계 레시피 텍스트: `Recipe: {이름}. Steps: {조리 단계를 공백으로 연결}`
- 2단계 재료 텍스트: `Ingredient: {이름}. Category: {카테고리}.`

#### 1단계

`RecipePairGraphSAGE`: `Recipe —SIMILAR— Recipe` 그래프 위에서 레시피 임베딩을 만들고, 레시피 쌍의 0~1 유사도를 예측

1. 입력 투영: `Linear → LayerNorm → GELU` (768 → hidden 64)
2. GraphSAGE 2층 (`WeightedSAGELayer`): 자기 벡터 + 이웃 벡터의 **엣지 가중 평균**(이웃 가중치 합으로 나눔), 각 층 뒤 `LayerNorm → GELU`, 2층은 잔차 연결
3. 대칭 쌍 MLP: 두 레시피 임베딩 `l`, `r`로 `[|l−r|, l*r, (l+r)/2]`를 만들고, 고정된 입력(GTE) 임베딩의 코사인 유사도를 학습 쌍 기준으로 표준화해 덧붙인 뒤 `Linear → GELU → Dropout → Linear → sigmoid`
4. 0~4점 변환: `floor(5 × 유사도)` (경계 0.2 / 0.4 / 0.6 / 0.8)

- 레시피 임베딩은 L2 정규화하지 않으며, 쌍 유사도는 `score()`로 계산
- 체크포인트는 `src.engine.load_recipe_model()`로 읽음. 1단계 데이터 pt 해시 검사는 꺼 둠 → 이전에 학습한 체크포인트를 재사용 가능

#### 2단계

`IngredientLinkEncoder`: 1단계 레시피 임베딩을 고정하고 `Recipe —CONTRIBUTION— Ingredient` 연결의 0~1 기여도를 학습.\
기존 연결의 기여도는 양방향 GRU 이웃 집계(`GRUSAGEConv`, 기본 2층)에서 이웃 벡터와 함께 GRU 입력으로 사용

```python
from src.engine import GTETextEncoder
from torch_geometric.data import HeteroData

encoder = GTETextEncoder()
recipe_texts = ["Recipe: tomato pasta. Steps: Boil the pasta. Heat the olive oil in a pan. Add pasta and tomato sauce into the pan and toss for a minute."]
ingredient_texts = ["Ingredient: tomato sauce.", "Ingredient: pasta.", "Ingredient: olive oil."]

data = HeteroData()
data["Recipe"].x = encoder.encode_texts(recipe_texts)
data["Ingredient"].x = encoder.encode_texts(ingredient_texts)
```

### 실행 방법

1. Python에서 `torch`, `torch-geometric`, `sentence-transformers` 설치
    - 최소 버전: `requirements.min.txt`
    - Colab 사용 시: `requirements.colab.txt` (또는 `colab_pipeline.ipynb` 사용)

```bash
pip install -r [파일명]
```

2. 프로젝트 루트에서 아래 명령어 순서대로 실행

```bash
# 1단계 (이미 학습된 기본 데이터·체크포인트를 쓸 경우 생략 가능)
python -m training.stage1 prepare   # artifacts/stage1_embeddings.pt 재사용·갱신 (없으면 GTE 인코딩)
python -m training.stage1 train --out tmp/stage1

# 2단계, 평가, 추천 (1단계를 새로 학습했다면 --stage1-checkpoint 지정)
python -m training.stage2 prepare
python -m training.stage2 train --stage1-checkpoint tmp/stage1/model.pt
python -m training.evaluate --stage1-checkpoint tmp/stage1/model.pt
python -m src.main --stage1-checkpoint tmp/stage1/model.pt
python -m ui.server --stage1-checkpoint tmp/stage1/model.pt   # 웹 UI (ui/README.md)
python -m unittest discover -s tests
```

- CUDA GPU를 사용할 수 있으면 GTE 인코딩·2단계 학습·추론을 GPU에서, 없으면 CPU에서 실행 (`src.engine.DEVICE`). CPU에서는 레시피 GTE 인코딩에 시간이 오래 걸림
- 1단계 학습(`training.stage1 train`)은 결과 재현을 위해 CPU 단일 스레드·결정론적 연산으로 실행
- 임베딩 pt와 체크포인트는 CPU 텐서로 저장하므로 GPU가 없는 환경에서도 불러올 수 있음

기본 경로: 모든 파일 경로 상수는 `training/data.py` 한곳에 모아 둠 (프로젝트 루트 기준 절대 경로, Colab 노트북은 노트북 [1] 셀에 따로 있음)

| 상수                | 경로                                      | 비고                                                       |
| ------------------- | ----------------------------------------- | ---------------------------------------------------------- |
| `RECIPES_CSV`       | `data/v4/recipes_raw_v4.csv`              | 원본 레시피 (1단계 입력, 추천 화면의 이름·조리 단계), `stage1 select` 결과 |
| `PAIRS_CSV`         | `data/v4/labeled_pairs_final_form.csv`    | 레시피 쌍 유사도 정답                                      |
| `CONTRIBUTION_CSV`  | `data/v4/ingredients_contribution.csv`    | 레시피–재료 기여도 정답                                    |
| `CATEGORY_CSV`      | `data/v4/category_2927_normalized.csv`    | 재료 카테고리                                              |
| `STAGE1_EMBEDDINGS` | `artifacts/stage1_embeddings.pt`          | 1단계 데이터 (레시피 순서·GTE 임베딩·train/val/test 분할), `stage1 prepare`가 재사용 후 덮어씀 |
| `STAGE1_CHECKPOINT` | `checkpoints/stage1.pt`                   | 1단계 체크포인트 (`stage1 train`은 `--out` 폴더의 `model.pt`로 따로 저장) |
| `STAGE2_EMBEDDINGS` | `artifacts/stage2_embeddings.pt`          | `stage2 prepare` 결과                                      |
| `STAGE2_CHECKPOINT` | `checkpoints/stage2.pt`                   | `stage2 train` 결과                                        |

- `src/engine.py`는 경로 상수를 갖지 않음 → CSV를 읽는 함수·메서드는 경로를 인자로 받음 (`category_path`, `contribution_path` 등)

- 2단계 체크포인트는 학습에 사용한 1단계 모델과 짝이 맞아야 함. 1단계를 새로 학습했다면 2단계도 같은 1단계 경로로 다시 학습

### 데이터 형식

모든 입력은 원본 데이터 CSV 및 임베딩을 담은 pt 파일 사용

| 단계  | 파일                                | 내용                                                                                               |
| ----- | ----------------------------------- | -------------------------------------------------------------------------------------------------- |
| 1단계 | `data/v4/recipes_raw_v4.csv`        | 1단계·기여도 CSV에 필요한 원문 레시피 2915개 (`id`, `name`, `steps`, `ingredients`), `stage1 select` 결과 |
| 1단계 | `data/v4/labeled_pairs_final_form.csv` | 레시피 쌍 유사도 정답 (`a_id`, `b_id`, `similarity` 0~4점 등). `stage1 prepare --pairs` 기본값 |
| 1단계 | `artifacts/stage1_embeddings.pt`    | 레시피 ID 순서(`recipe_ids`), GTE 임베딩(2914 × 768), train/val/test 쌍 분할 (현재 파일 2235/478/478) |
| 2단계·추천 | `data/v4/category_2927_normalized.csv` | 재료별 카테고리 (`ingredient_name`, `recipe_id`, `category_name`). 재료 특징 텍스트와 대체 재료 추천에 같은 `category_name` 사용 |
| 2단계 | `data/v4/ingredients_contribution.csv` | 레시피–재료 기여도 정답 (`ingredient`, `recipe_id`, `contribution` 0~1)                         |
| 2단계 | `artifacts/stage2_embeddings.pt`    | `stage2 prepare` 결과: 재료 이름 순서, 재료 GTE 임베딩, 기여도 train/test 분할                     |

2단계 그래프(`training.data.load_dataset`) 구성

- Recipe 노드: 1단계 pt의 `recipe_ids` 순서. `SIMILAR`는 1단계 학습 분할에서 1점 이상인 쌍을 `similarity / 4` 가중치로 양방향 연결
- Ingredient 노드: 카테고리 CSV와 기여도 CSV에 등장하는 재료 이름의 합집합(소문자·앞뒤 공백 정규화, 알파벳순). 카테고리 CSV에 없는 재료(예: `salt and pepper`)는 카테고리 없이 노드로 포함
- 재료 특징: `Ingredient: {이름}. Category: {카테고리}.` 텍스트의 GTE 임베딩
    - 카테고리: `category_2927_normalized.csv` 기본 행(`recipe_id` 빈칸)의 `category_name`. 재료 노드는 레시피마다 따로 만들지 않으므로 레시피 전용 행은 쓰지 않음
    - 기본 행이 없는 재료는 `Ingredient: {이름}.`만 사용
- `CONTRIBUTION`: 기여도 CSV의 학습 분할(기본 85%)만 메시지 전달 그래프에 포함하고, 테스트 분할(15%)은 평가에만 사용
- 1단계 데이터에 없는 레시피(평가 쌍에 등장하지 않는 레시피, 현재 `111303` 1개)의 기여도 행은 경고를 출력하고 건너뜀. 재료 임베딩에 없는 재료는 오류
- 노드별 원본 표기는 `data["Recipe"].raw_id`, `data["Ingredient"].ingredient_name`에 저장

#### 학습 데이터 제작 시 유의 사항

- 재료 특징(이름, 카테고리 등)과 레시피–재료 쌍별 기여도 정답 라벨(<-정빈님 마스킹 결과에 포함됨) 필요.

- 연결되지 않은 쌍의 예상 연결 점수를 계산하기 위한 목적이므로 연결이 없다고 해서 무조건적으로 negative로 라벨링하지 말 것

- 학습할 때 연결을 비운 입력도 함께 사용하여 직접 연결되지 않은 Ingredient도 자신의 feature를 통해 임베딩 생성 가능

- 테스트 정답 연결은 메시지 전달 그래프에 넣지 않는다 (`load_dataset`에서 검사). 학습 중에는 1단계와 같이 폴드를 번갈아 예측하며, 현재 예측하는 폴드의 연결은 그래프에서 제외

### 추론

1. 1단계 체크포인트는 `load_recipe_model()`, 2단계 체크포인트는 `load_ingredient_model()`로 복원하고 `recipe_embeddings = recipe_model(data)` 계산

2. `IngredientLinkEncoder.edge_weights(data, recipe_embeddings, pairs)` 호출
    - `pairs`:

        `[2, 후보 수]` 모양의 `torch.long` 텐서. 각 후보 연결의 예상 기여도(0~1)를 반환

3. 대체 재료는 `recommend_substitutes()`, 고른 대체 재료가 들어가는 유사 레시피는 `recommend_recipes()`로 찾는다. 두 함수 모두 그래프를 변경하지 않음

- 예측한 연결 점수는 다음 계산의 이웃 집계에서 제외해 자기 자신을 강화하는 문제 방지

- 학습, 추론 시 전체 그래프를 메모리에 올려 실행

#### 같은 카테고리에서 기여도가 비슷한 대체 재료 찾기

카테고리는 `data/v4/category_2927_normalized.csv`의 `category_name` (2단계 재료 특징과 같은 카테고리)

- `recipe_id` 빈칸 → 그 재료의 기본 카테고리 (전용 행이 없는 모든 레시피에 적용)
- `recipe_id` 있음 → 그 레시피에서만 적용되는 카테고리 (예: `milk`는 레시피 274717에서만 `Whole milk`)
- `read_categories()`로 읽고 `CategoryTable.classify(재료, 원본 레시피 ID)`로 조회 (레시피 전용 행 → 기본 행 순)

`recommend_substitutes()`: 원래 재료와 `category_name`이 같은 재료를 후보로, 원래 재료의 기여도 `cont_a`와 후보 재료의 예측 기여도 `cont_b` 사이의 `abs(cont_b - cont_a)`가 작은 순으로 최대 `top_k`개를 `(ingredient_ids, weights)`로 반환

```python
ingredient_ids, weights = ingredient_model.recommend_substitutes(
    data, recipe_embeddings,
    recipe_id=0,
    ingredient_id=4,  # 대체할 원래 재료의 노드 ID
    top_k=10,
    category_path=CATEGORY_CSV,  # from training.data import CATEGORY_CSV
    # original_contribution=0.4,  # cont_a를 직접 알고 있다면 지정 가능
)
# ingredient_ids: 후보 재료 노드 인덱스, weights: 원래 레시피에서의 예측 기여도
```

- 기준 기여도: `original_contribution`을 우선 사용하고, 생략하면 원래 레시피–재료의 실제 연결 가중치 사용. 실제 연결이 없으면 해당 쌍의 기여도를 모델로 예측 (`is_predicted=True`인 연결은 기준값으로 사용하지 않음)

- 원래 재료와 후보 재료 모두 `recipe_id` 레시피 기준 카테고리로 비교 (`data["Recipe"].raw_id`가 없으면 기본 행만 사용)

- 원래 재료, 해당 레시피에 이미 들어 있는 재료, 카테고리 CSV에 없거나 `category_name`이 빈 재료는 후보에서 제외. 같은 카테고리에 다른 재료가 없으면 빈 결과 반환

- 카테고리를 재료 이름으로 찾으므로 그래프에 `data["Ingredient"].ingredient_name` 저장 필요. 원래 재료가 카테고리 CSV에 없으면 `ValueError` 발생. 카테고리 파일은 `category_path`로 지정 (기본 파일: `training.data.CATEGORY_CSV`)

#### 대체 재료가 들어가는 유사 레시피 찾기

`recommend_recipes()`: `data/v4/ingredients_contribution.csv`에서 `ingredient_id` 재료가 실제로 들어가는 레시피를 모두 찾고, 그중 `recipe_id`번 레시피와 유사도가 높은 순으로 최대 `top_k`개를 `(recipe_ids, similarities)`로 반환. 모델 예측 연결은 사용하지 않음

- `recipe_model`(1단계 모델)을 넘기면 학습된 쌍 유사도(0~1, `RecipePairGraphSAGE.score`)로, 생략하면 1단계 임베딩의 코사인 유사도로 순위를 매김
- `exclude_ingredients`(예: 빼려는 재료)가 하나라도 들어가는 레시피는 제외

CSV는 원본 레시피 ID와 재료 이름으로 기록되어 있으므로 노드 번호와의 대응이 그래프에 저장되어 있어야 함 (`recommend_recipes()`는 `raw_id`와 `ingredient_name`, `recommend_substitutes()`는 `ingredient_name` 사용). `load_dataset()`으로 만든 그래프에는 자동으로 저장되며, 직접 그래프를 만들 때는 아래처럼 지정

```python
data["Recipe"].raw_id = artifact["recipe_ids"]          # i번 Recipe 노드의 원본 레시피 ID
data["Ingredient"].ingredient_name = ingredient_names   # j번 Ingredient 노드의 재료 이름
```

```python
recipe_ids, similarities = ingredient_model.recommend_recipes(
    data, recipe_embeddings,
    ingredient_id=5,             # recommend_substitutes()에서 고른 대체 재료의 노드 ID
    recipe_id=0,                 # 기준이 되는 원래 레시피의 노드 ID
    top_k=10,
    recipe_model=recipe_model,  # 1단계 쌍 유사도로 순위 (생략 시 코사인 유사도)
    exclude_ingredients=["cream"],  # 빼려는 재료가 들어간 레시피는 제외
    contribution_path=CONTRIBUTION_CSV,  # from training.data import CONTRIBUTION_CSV
)
```

- 반환되는 `recipe_ids`는 노드 인덱스

- 기준 레시피 자신과 그래프에 없는 CSV 레시피는 제외, 재료 이름은 대소문자·앞뒤 공백을 무시하고 비교

- 그래프는 변경하지 않음

---

## 1단계: 레시피 유사도 학습 (`training/stage1.py`)

- Recipe 노드: 유사도 평가 쌍에 등장하는 레시피 2914개 (순서는 `artifacts/stage1_embeddings.pt` 기준)
- 라벨: 0~4점 평가를 0~1로 변환(`점수 / 4`), 분할은 점수별 비율을 유지한 train/val/test 70/15/15 (1단계 pt의 분할과 `PAIRS_CSV`의 쌍·점수가 같으면 그대로, 다르면 `prepare`가 새로 분할)
- 입력 텍스트: 레시피 이름과 전체 조리 단계(`steps`) 원문으로 구성, 512토큰을 넘으면 창으로 나눠 인코딩 (11개 레시피가 2개 창)

`steps`는 기존 문자열 목록과 구조화된 JSON 목록 모두 지원

- 구조화된 단계는 동작·대상·장소·시간·온도·조건을 영어 조리 지시문으로 조합, `RAW` 문장과 `[MASK:...]` 표기는 유지
- JSON 키와 괄호, 빈 필드, 반복되는 주어 `you`는 입력에서 제외
- 변환 방식이 바뀌면 `prepare`부터 다시 실행해 임베딩 생성 후 재학습 필요

```bash
# 명령어 예시
python -m training.stage1 select --source ../RAW_recipes_normalized.csv
python -m training.stage1 prepare
python -m training.stage1 train --out tmp/stage1
```

- `select`: 전체 레시피 CSV에서 기준 pt의 레시피(순서 유지)와 기여도 CSV에만 있는 레시피를 골라 `id,name,steps,ingredients` CSV로 저장
    - 옵션: `--source`(required), `--reference`(기본 `artifacts/stage1_embeddings.pt`), `--contributions`, `--output`(기본 `data/v4/recipes_raw_v4.csv`)

- `prepare`: 1단계 데이터 pt(`--embeddings`)를 만들거나 갱신해 같은 경로에 저장
    - pt가 있으면 레시피 순서·GTE 임베딩을 재사용(인코딩 생략). `--pairs`의 쌍·점수가 pt의 분할과 같으면 분할 유지, 다르면 새로 분할 (현재 파일 기준 `PAIRS_CSV` 8085쌍 ≠ pt 분할 3191쌍 → 실행하면 새로 분할해 덮어씀)
    - pt가 없으면 `--recipes`의 모든 레시피를 GTE로 인코딩(처음 사용할 때 모델 다운로드)하고 `--pairs`를 새로 분할
    - `--pairs`에 pt에 없는 레시피가 있으면 오류 (pt를 옮기거나 지우고 실행하면 새로 인코딩)
    - 옵션: `--recipes`, `--embeddings`(기본 `artifacts/stage1_embeddings.pt`), `--pairs`(기본 `data/v4/labeled_pairs_final_form.csv`), `--seed`(42), `--batch-size`(32)

- `train`: `RecipePairGraphSAGE`를 학습해 `--out` 폴더(비어 있거나 없는 폴더)에 저장
    - `model.pt`: 검증 목표값이 가장 낮은 epoch의 체크포인트 (`load_recipe_model()` 형식)
    - `metrics.json`: 설정과 val/test 지표 (RMSE, MAE, 정답 비율, 1점 이내 비율, 3점 이상 positive의 Precision/Recall/F1, 균형 정확도, 혼동 행렬 등). 순위 지표는 포함하지 않음 → `training/ranking_metrics.py`로 따로 계산
    - `history.json`: epoch별 학습/검증 지표
    - `test_predictions.csv`: `a_id,b_id,actual_score,predicted_similarity,predicted_score`
    - 옵션: `--data`, `--out`(required), `--hidden`(64), `--dropout`(0.15), `--epochs`(100), `--folds`(5), `--patience`(10), `--lr`(0.003), `--weight-decay`(0.001), `--ordinal-weight`(0.2), `--temperature`(0.1), `--no-raw-cosine-feature`, `--seed`(42)

순위 평가 (`training/ranking_metrics.py`)

- 분할의 모든 쌍을 예측 유사도 순으로 줄 세워 하나의 순위로 평가, 정답 **3점 이상**인 쌍을 적절한 쌍으로 봄 (2점 이상은 test 쌍의 75%라 무작위 순서로도 Precision이 높게 나옴)
- 지표: Spearman's rho, K=10/50/100의 NDCG·Precision·Recall
    - Recall@K는 K/R을 넘을 수 없음 (test 적절한 쌍 236개 기준 K=10이면 최대 0.042)
    - 예측 점수가 같은 쌍은 동점 내 모든 순서의 기댓값으로 계산
- 예측 CSV로 따로 계산할 때는 `python training/ranking_metrics.py <예측 CSV>`
    - CSV에 `similarity`(실제 0~4점)와 `predicted_similarity` 열이 필요 (`train`이 저장하는 `test_predictions.csv`는 실제 점수 열 이름이 `actual_score`)
    - 옵션: `--k`(10 50 100), `--threshold`(3.0), `--score-column`(`predicted_similarity`), `--group-by`(`none`: 전체 쌍 하나의 순위, `recipe`: 기준 레시피별 순위의 평균)

학습 방식

- 손실: 0~1 유사도 RMSE + `0.2 × 순서형 손실`. 순서형 손실은 네 경계(0.2/0.4/0.6/0.8)마다 "점수 ≥ k" 여부를 temperature 0.1의 sigmoid로 분류하는 BCE
- 최적화: AdamW, 매 epoch 검증 목표값(RMSE + 0.2 × 순서형 손실)이 가장 낮은 모델만 저장, `--patience` epoch 동안 개선이 없으면 조기 종료

- `similarity >= 1`인 **학습 쌍**만 `SIMILAR` 메시지 전달용 연결로 사용, 양방향 엣지의 가중치는 `similarity / 4`

- 1단계 GraphSAGE 집계는 이웃 메시지의 가중합을 **이웃 가중치의 합**으로 나눈 가중 평균 (2단계는 평균 대신 GRU로 이웃을 집계하는 `GRUSAGEConv` 사용)

- 0점 쌍도 낮은 유사도를 학습하는 정답으로 사용

- 학습 중에는 5개 폴드를 번갈아 예측하며, 현재 예측하는 폴드의 연결은 그래프에서 제외. 검증·테스트 쌍은 연결로 사용하지 않음

- 기본 체크포인트: `checkpoints/stage1.pt` (hidden 64, raw cosine 특징 사용, 체크포인트에 기록된 best epoch 84·검증 RMSE 0.175)
- 이전 기준 모델(`stage1_rebuild_raw_gte_h64`, `results/stage1_rebuild_raw_gte_h64_metrics.json`): test RMSE 0.183, 정답 비율 56.1%, positive F1 0.930

- 인코더(GTE·BGE 등), 입력 텍스트 형식, hidden 크기를 비교한 실험 기록은 `STAGE1_MATRIX.md`, `STAGE1_HIDDEN_SWEEP.md` 참고
- 실험에 쓰인 이전 1단계 코드(`RecipeEncoder` 등)는 `training/stage1_backup.py`에 보관 (실험 스크립트·테스트용)

---

## 2단계: 레시피–재료 기여도

`IngredientLinkEncoder`: 1단계 레시피 임베딩을 고정하고 `Recipe —CONTRIBUTION— Ingredient` 관계의 0~1 기여도 예측

```bash
python -m training.stage2 prepare
python -m training.stage2 train
python -m training.evaluate
```

- `prepare`: 카테고리·기여도 CSV에서 재료 노드를 만들고 GTE로 인코딩, 기여도 연결을 train/test로 나누어 `artifacts/stage2_embeddings.pt`에 저장 (현재 재료 1263개, 기여도 연결 16656/2939)
    - 옵션: `--categories`, `--contributions`, `--output`, `--batch-size`, `--test-ratio`(기본 0.15), `--seed`

- `train`: 1단계 체크포인트(`load_recipe_model()`)로 레시피 임베딩을 고정한 뒤 기여도를 학습해 `checkpoints/stage2.pt`에 저장. hidden 크기는 1단계 모델과 같게 맞춤. 매 epoch 학습 연결을 `--folds`개로 나누어 번갈아 예측하며, 예측하는 폴드의 연결은 입력 그래프에서 제외. 연결을 모두 비운 그래프로도 같은 연결을 예측해 두 MSE 손실을 평균
    - 옵션: `--stage1-data`, `--data`, `--stage1-checkpoint`, `--output`, `--epochs`(기본 100), `--folds`(기본 5), `--lr`(기본 0.001), `--num-layers`(기본 2), `--seed`

- `training.evaluate`: 학습 분할 연결만 있는 그래프에서 테스트 분할 기여도를 예측해 MAE·RMSE를 출력하고, 테스트 쌍 일부(`--show`, 기본 20)를 원본 레시피 ID·재료 이름과 함께 출력
    - 옵션: `--stage1-data`, `--data`, `--stage1-checkpoint`, `--stage2-checkpoint`, `--show`

---

## 대체 재료 기반 레시피 추천 (콘솔)

1·2단계 임베딩과 체크포인트를 모두 만든 뒤 실행

```bash
python -m src.main
```

1. 레시피 ID 입력
2. 기여도 CSV에 있는 해당 레시피의 재료(기여도 높은 순) 중 제외할 재료를 번호나 이름으로 선택
3. 제외할 재료와 같은 카테고리(`category_name`)에서 기여도가 비슷한 대체 재료 후보(`recommend_substitutes()`) 중 하나 선택
4. 대체 재료가 들어가고 제외한 재료는 들어가지 않으면서 원래 레시피와 유사한 레시피 목록(`recommend_recipes()`, 1단계 쌍 유사도 순) 출력

- 빈 입력(Enter)은 처음으로, `q`·`quit`·`exit`는 종료
- 추천용 그래프에는 기여도 CSV의 train·test 연결을 모두 포함 (레시피에 이미 들어 있는 재료가 대체 후보로 나오지 않도록)
- 카테고리 CSV(`--categories`, 기본 `data/v4/category_2927_normalized.csv`)에 없는 재료는 대체 재료를 찾을 수 없다는 안내를 출력
- 필요한 임베딩·체크포인트가 없으면 생성 명령을 안내하고 종료
- 1·2단계 hidden 크기가 다르거나 그래프 없이 학습한 1단계 체크포인트면 안내 후 종료
- 파이프(예: PowerShell)로 넣은 입력의 BOM은 자동으로 제거
- 옵션: `--stage1-data`, `--data`, `--stage1-checkpoint`, `--stage2-checkpoint`, `--recipes`, `--contributions`, `--categories`, `--top-k`(기본 10)

---

## Colab

`colab_pipeline.ipynb`: `src/`, `training/`의 코드를 한 노트북에 모은 버전. `data/` 폴더를 `/content`에 올리고 위에서부터 순서대로 실행 (1단계 prepare → train → evaluate → ranking-metrics, 2단계 prepare → train → evaluate, 대화형 추천, 일괄 테스트, 결과 zip 다운로드)

- 노트북 경로는 [1] 셀에 따로 있음 (`/content` 기준, CSV는 `data/` 바로 아래에 둠 → `data/v4/` 아님)
- 노트북의 1단계 학습은 GPU 연산 순서 차이로 로컬 실행 결과와 조금 다를 수 있음 (결정론적 연산 설정 미적용)
- 노트북의 `load_recipe_model()`은 1단계 데이터 해시 검사를 그대로 함 (로컬 `src/engine.py`는 꺼 둠)

---

## 테스트

```bash
python -m unittest discover -s tests
```
