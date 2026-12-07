# 재료 ID와 카테고리 v1

레시피의 재료명으로 재료 ID를 찾고, 그 ID에 부여된 특징으로 영어 카테고리와 군집을 조회할 수 있다. 재료 ID는 11,642개, 서로 다른 특징 비트열은 3,244개, 영어 카테고리 이름을 묶은 군집은 298개다.

## 카테고리 바로 조회하기

원하는 체계에 해당하는 CSV 하나를 연다. 재료명과 `recipe_id`가 모두 일치하는 행의 `category_name`을 사용한다. 일치하는 행이 없으면 같은 재료명에서 `recipe_id`가 빈 행을 사용한다. 두 행 모두 없으면 미매핑이다.

| 파일 | 조회 결과 |
|---|---|
| [category_3244.csv](category_3244.csv) | 3,244개 체계의 영어 카테고리 이름 `category_name` |
| [category_298.csv](category_298.csv) | 298개 체계의 영어 군집 대표 이름 `category_name`과 군집 번호 `cluster_id` |

두 파일은 같은 15,321개 조회 키를 담고 있다. 예를 들어 `soy cheese`와 레시피 `101011`을 조회하면 각각 `Vegan soy cheese`와 `Soy milk`(군집 24)가 나온다.

## 원본 매핑 파일

| 파일 | 한 행의 의미 | 조회 키 |
|---|---|---|
| [ingredients.csv](ingredients.csv) | 레시피에 쓰인 재료명을 재료 ID로 연결한다. `recipe_id`가 비어 있으면 해당 재료명의 기본 매핑이다. | `ingredient_name`, `recipe_id` |
| [ingredient_features.csv](ingredient_features.csv) | 재료 ID 하나에 144개 특징을 0 또는 1로 기록한다. | `ingredient_id` |
| [ingredient_categories.csv](ingredient_categories.csv) | 서로 다른 비트열마다 영어 카테고리 이름, 재료 ID 수, 켜진 특징과 재료명 예시를 기록한다. | `feature_bits` |
| [category_clusters.csv](category_clusters.csv) | 영어 카테고리마다 군집 번호, 군집 대표 카테고리와 코사인 실루엣 점수를 기록한다. | `feature_bits` 또는 `category_name` |

## 레시피에서 조회하는 순서

1. `ingredients.csv`에서 재료명과 현재 `recipe_id`가 모두 일치하는 행을 찾는다. 없으면 같은 재료명에서 `recipe_id`가 빈 행을 사용한다. 두 행 모두 없으면 미매핑으로 처리한다. 전체 15,321행 중 레시피가 명시된 행은 291개다.
2. 찾은 `ingredient_id`로 `ingredient_features.csv`를 조회한다. `ingredient_id`, `ingredient_name` 다음에 오는 144개 값을 **CSV 헤더 순서대로** 이어 붙인다. 첫 비트는 `동물성 단백질원`, 마지막 비트는 `비건`이다. 앞자리 0을 보존하도록 `feature_bits`를 문자열로 읽는다.
3. 같은 `feature_bits`로 `ingredient_categories.csv`의 `category_name`과 `category_clusters.csv`의 `cluster_id`를 찾는다.

예를 들어 `soy cheese`는 다음과 같이 조회된다.

| 조회 조건 | 재료 ID | 영어 카테고리 | 군집 번호 |
|---|---:|---|---:|
| 기본 매핑 | 6425 | Soy cheese | 24 |
| 레시피 `101011` | 12027 | Vegan soy cheese | 24 |
| 레시피 `54063` | 7343 | Shredded cheese substitutes | 10 |

## 군집 해석

영어 `category_name`을 `thenlper/gte-base`로 임베딩하고, 정규화한 768차원 벡터에 Ward 계층적 군집화를 적용했다. 군집마다 카테고리가 3개 이상인 분할 중 평균 코사인 실루엣 점수가 가장 높은 결과가 298개 군집이었다.

`representative_category`는 군집 구성원들과 평균 코사인 유사도가 가장 높은 카테고리 이름이다. 예를 들어 24번 군집에는 `Soy cheese`와 `Vegan soy cheese`가 모두 속하며, 대표 이름은 `Soy milk`다. 개별 재료의 비건 여부나 가공 상태는 해당 재료 ID의 특징 열에서 확인한다.
