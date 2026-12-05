# 대체 레시피 추천 UI

3슬롯 화면: **원본 레시피 → 대체 재료 선택 → 대체 레시피**.
화면은 HTML/CSS/JS로, API는 같은 환경에서 도는 파이썬 서버(`server.py`, 표준 라이브러리만 사용)로 되어 있습니다.

## 실행

```bash
python server.py              # → http://localhost:8000
python server.py --port 9000
```

`index.html`을 파일로 직접 열면 API를 부를 수 없습니다. 반드시 `server.py`로 띄워 주세요.

## 파일

| 파일 | 내용 |
|---|---|
| `server.py` | 정적 파일 + `/api/...` 서버. 각 경로가 `recommender.py`의 함수를 부름 |
| `recommender.py` | **모델을 붙이는 곳.** 5개 함수 (지금은 데모 데이터로 동작) |
| `index.html`, `style.css`, `app.js` | 화면 |
| `data/recipes_demo.json` | 데모 데이터 |
| `scripts/build_demo_data.py` | `recipes_raw_v3.csv` → `recipes_demo.json` 생성 스크립트 |
| `design-canvas/Main.dc.html` | Claude 디자인 캔버스용 원본. 캔버스 안에서만 동작함 |

## API

모두 GET이고 JSON으로 응답합니다.

| 화면 동작 | 경로 | `recommender.py` 함수 | 응답 |
|---|---|---|---|
| 원본 레시피 목록 | `/api/recipes` | `list_recipes()` | `[{id, name}]` |
| 원본 레시피 상세 | `/api/recipes/<id>` | `get_recipe(recipe_id)` | `{id, name, ingredients, steps}` |
| 뺄 재료 선택 | `/api/substitutes?recipe_id=&ingredient_name=<뺄 재료>` | `get_substitutes(recipe_id, ingredient_name)` | `[{ingredient_name, category, food_group}]` |
| 대체할 재료 선택 | `/api/substitute-recipes?recipe_id=&ingredient_name=<대체 재료>` | `get_substitute_recipes(recipe_id, ingredient_name)` | `[{id, name, similarity}]` (유사도 높은 순) |
| 대체 레시피 상세 | `/api/substitute-recipes/<id>` | `get_substitute_recipe(recipe_id)` | `{id, name, ingredients, steps, similarity}` |

오류 응답:

- 파라미터가 없으면 400입니다.
- 함수가 `KeyError`를 내면 404입니다.
- 그 밖의 예외는 500이고, `{"error": "..."}` 형태로 응답합니다. 화면 위쪽에 이 메시지가 표시됩니다.

## 모델 붙이기

`recommender.py`의 함수 본문만 바꾸면 됩니다. 함수 이름과 반환 형태는 그대로 두세요.

```python
def get_substitutes(recipe_id: str, ingredient_name: str) -> list[dict]:
    cands = model.stage2_substitutes(recipe_id, ingredient_name)   # 예시
    return [{"ingredient_name": c.name, "category": c.category, "food_group": c.food_group} for c in cands]
```

- `id`는 문자열로 주고받습니다. URL에서 오는 값이 문자열이기 때문입니다.
- 대체 레시피 상세 화면에서는 `ingredients` 중 고른 대체 재료와 이름이 맞는 재료가 초록색으로 강조됩니다.
- 상세 응답의 `similarity`가 `null`이면 화면은 목록에 있던 유사도를 대신 보여줍니다.

## Colab / 노트북에서 실행

서버를 같은 파이썬 프로세스의 스레드로 띄우면, 노트북에 이미 올라와 있는 모델 객체를 그대로 쓸 수 있습니다.

```python
%cd /content/substitute-recipe-ui
import threading, server, recommender

# (선택) 노트북에서 만든 함수로 교체: 요청마다 recommender.<함수>를 찾아 부르므로 바로 반영됨
# recommender.get_substitutes = my_get_substitutes

threading.Thread(target=server.run, kwargs={"host": "0.0.0.0", "port": 8000}, daemon=True).start()

from google.colab import output
output.serve_kernel_port_as_window(8000)   # 새 창으로 화면 열기
```

## 데모 데이터에 대해

- 레시피 이름, 재료, 조리 과정은 `recipes_raw_v3.csv`의 실제 데이터입니다.
- 대체 후보, `category`, `food_group`, 유사도는 모두 임시값입니다.
- "대체할 재료 선택" 요청에는 뺄 재료가 들어가지 않습니다. 그래서 데모는 같은 대체 재료가 나온 후보들의 결과를 합쳐서 보여줍니다.
