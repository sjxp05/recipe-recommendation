# 재료 카테고리 v2

재료 ID 11,642개에 138개 특징을 적용한 버전이다. 재료명과 레시피별 ID 매핑은 v1과 동일하다. v1 비트 순번 110~115의 훈연, 로스팅, 튀김, 구움, 가열 완료, 미가열을 제거했다. 나머지 특징의 상대 순서는 그대로다. 원문 재료명은 ID 조회 키이므로 조리 상태가 들어간 이름도 그대로 사용한다.

## 직접 조회

| 입력과 출력 | 파일 |
|---|---|
| 원문 재료명 → 영어 세부 카테고리 | [category_2927.csv](category_2927.csv) |
| 원문 재료명 → 군집 대표 이름과 번호 | [category_273.csv](category_273.csv) |
| 정규화 재료명 → 영어 세부 카테고리 | [category_2927_normalized.csv](category_2927_normalized.csv) |
| 정규화 재료명 → 군집 대표 이름과 번호 | [category_273_normalized.csv](category_273_normalized.csv) |

두 입력 방식 모두 먼저 재료명과 `recipe_id`가 일치하는 행을 조회하고, 없으면 같은 이름에서 `recipe_id`가 빈 행을 사용한다. 원문 조회표는 15,321개 키(레시피별 291개), 정규화 조회표는 1,355개 키를 담고 있다. 정규화 조회표는 v1 정규화 세부 조회표에서 지정한 카테고리를 138비트로 옮긴 후 v2 군집에 연결했다.

## 분류 방법과 파일

1. [ingredients.csv](ingredients.csv)에서 재료 ID를 찾는다.
2. [ingredient_features.csv](ingredient_features.csv)에서 해당 ID의 특징 열을 헤더 순서대로 이어 붙인다. 앞자리 0을 보존하도록 비트열을 문자열로 읽는다.
3. [ingredient_categories.csv](ingredient_categories.csv)에서 같은 138비트에 속하는 재료들을 하나의 영어 이름으로 조회한다. v1의 3,244개 비트열은 v2에서 2,927개로 줄었다. 예를 들어 `Chicken`, `Cooked chicken`, `Smoked chicken`은 모두 `Chicken`에 속한다.
4. [category_clusters.csv](category_clusters.csv)에서 세부 카테고리의 군집 번호와 대표 이름을 찾는다. v2 영어 이름을 `thenlper/gte-base`로 768차원 임베딩하고 L2 정규화 후 Ward 계층적 군집화를 수행했다. 군집당 최소 3개 조건을 만족하는 분할에서 평균 코사인 실루엣이 가장 높은 273개 군집을 선택했다(점수 0.1852). 대표 이름은 해당 군집의 다른 구성원들과 평균 코사인 유사도가 가장 높은 카테고리다. 군집 번호는 v2 안에서 사용한다.
