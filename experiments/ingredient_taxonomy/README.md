# 재료 ID·카테고리 GraphSAGE 실험

두 카테고리 체계(3,244개와 298개)에 같은 다섯 가지 학습 조건을 적용한다. 실험 번호는 최종 보고서 기준이다. A는 역할을 포함하고 B는 역할을 제외한다. 슬롯 번호 `I0`, `I1` 등은 레시피 안의 위치이고, 그래프의 재료 노드는 재료 ID로 구분한다.

| 실험 | 1단계 레시피 모델 | 2단계 재료 입력 | 카테고리 수 |
|---|---|---|---|
| 1 | 기존 원문 모델 고정 | 레시피에 적힌 재료명과 카테고리 | 3,244 / 298 |
| 2A | 기존 원문 모델 고정 | `[MASK:I0\|카테고리\|역할]` | 3,244 / 298 |
| 2B | 기존 원문 모델 고정 | `[MASK:I0\|카테고리]` | 3,244 / 298 |
| 3A | 역할 포함 마스크로 재학습 | `[MASK:I0\|카테고리\|역할]` | 3,244 / 298 |
| 3B | 역할 제외 마스크로 재학습 | `[MASK:I0\|카테고리]` | 3,244 / 298 |

## 실행

저장소 루트에서 Python 3.10 이상과 `requirements.min.txt`의 라이브러리를 사용한다. 원 실험은 CUDA GPU에서 실행했으며, GTE 모델은 `thenlper/gte-base`를 사용한다. 첫 실행에는 다운로드 가능한 환경 또는 로컬 모델 캐시가 필요하다.

입력 파일 `labeled_pairs_jihee_masked_v5.csv`를 준비해 `--v5`로 지정한다. 이 파일은 별도 전처리 산출물이다. 원 실험 파일의 SHA-256은 `fd2f71f1460c6f70b3ac94fc219dd9ef19c991ae1c5b1984ebcf5b7917600057`이다. 카테고리명은 선택한 체계의 [category_3244.csv](../../data/ingredient_taxonomy/v1/category_3244.csv) 또는 [category_298.csv](../../data/ingredient_taxonomy/v1/category_298.csv)에서 바로 읽는다. 재료명과 레시피 ID가 일치하는 행을 우선하고, 없으면 같은 재료명에서 레시피 ID가 빈 행을 사용한다. 그래프의 재료 노드 ID는 기존 ingredients.csv에서 조회한다.

```shell
python -m pip install -r requirements.min.txt
python -m experiments.ingredient_taxonomy.run --v5 /path/to/labeled_pairs_jihee_masked_v5.csv
```

기본 명령은 10개 조건을 시드 42–46으로 실행한다(2단계 50회, 실험 3의 1단계 재학습 20회). 아래처럼 특정 조건과 시드만 선택할 수도 있다.

```shell
python -m experiments.ingredient_taxonomy.run --v5 /path/to/labeled_pairs_jihee_masked_v5.csv --experiment 3A --catalog 3244 --seed 42
```

실행마다 `tmp/taxonomy_runs/run-*/`에 결과를 저장한다. 경로는 `--out`으로 지정할 수 있다. 각 조건의 `<실험>/<카테고리>/seed<시드>/metrics.json`에는 검증·테스트 RMSE와 MAE가, 실행 폴더의 `summary.json`에는 선택한 시드의 평균이 기록된다.

## 실험 조건

- 1단계 원문 임베딩·체크포인트와 2단계 학습 노트북은 실험 기준 커밋 `8c52ece`와 같은 파일을 사용한다. 실험 3은 각 시드에서 마스킹된 재료 목록, 레시피명, 조리 단계를 순서대로 인코딩하고 `training.stage1 train`으로 재학습한다.
- V5 기여도는 2단계 학습·평가 정답으로 사용한다. 같은 레시피에서 여러 슬롯이 같은 재료 ID에 대응하면 기여도는 합산하고 입력 임베딩은 슬롯별 단순 평균을 사용한다.
- 2단계 그래프는 레시피 2,914개, 재료 노드 2,318개, 레시피–재료 쌍 27,051개로 구성된다. 모든 조건에서 동일한 학습 19,544쌍, 검증 3,449쌍, 테스트 4,058쌍을 사용한다.
- 2단계는 고정 순서 GRU, 2층, 학습률 0.001, 5폴드, 100에포크를 적용한다.
