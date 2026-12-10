# 대체 레시피 추천 UI

- 3슬롯 화면: **원본 레시피 → 대체 재료 선택 → 대체 레시피**
- 화면: HTML/CSS/JS
- API: 파이썬 서버(`server.py`), 모델 불러오기와 추천은 `src/main.py`의 함수를 그대로 사용

## 실행

- 프로젝트 루트에서 실행 (모델·데이터 경로가 루트 기준)

```bash
python -m ui.server              # → http://localhost:8000 (브라우저로 화면 자동 열림)
python -m ui.server --no-browser # 브라우저 자동 열기 끄기
python -m ui.server --port 9000
python -m ui.server --top-k 5 --stage2-checkpoint <2단계 체크포인트>
```

- `--top-k`, `--stage1-checkpoint`, `--stage2-checkpoint` 등 `python -m src.main`과 같은 인자 사용
- 모델은 시작할 때 한 번만 불러오고 모든 요청에서 공유
- 모델을 다 불러온 뒤 기본 브라우저로 화면을 엶 (불러오는 동안은 열리지 않음)
- `index.html`을 파일로 직접 열면 API 호출 불가 (반드시 서버로 실행)

## 파일

| 파일                                | 내용                                                                                             |
| ----------------------------------- | ------------------------------------------------------------------------------------------------ |
| `server.py`                         | 정적 파일 + `/api/...` 서버. `src/main.py`의 `load_app`, `find_substitutes`, `find_recipes` 호출 |
| `index.html`, `style.css`, `app.js` | 화면                                                                                             |

## API

- 모두 GET, JSON 응답

| 화면 동작        | 경로                                                                               | 응답                                                  |
| ---------------- | ---------------------------------------------------------------------------------- | ----------------------------------------------------- |
| 원본 레시피 목록 | `/api/recipes`                                                                     | `[{id, name}]` (레시피 CSV 순서 상위 100개)           |
| 원본 레시피 상세 | `/api/recipes/<id>`                                                                | `{id, name, ingredients, steps}`                      |
| 뺄 재료 선택     | `/api/substitutes?recipe_id=&ingredient_name=<뺄 재료>`                            | `[{ingredient_name, category_name}]`                  |
| 대체할 재료 선택 | `/api/substitute-recipes?recipe_id=&ingredient_name=<대체 재료>&removed=<뺄 재료>` | `[{id, name, similarity}]` (유사도 높은 순)           |
| 대체 레시피 상세 | `/api/substitute-recipes/<id>?ingredient_name=<대체 재료>`                         | `{id, name, ingredients, steps, similarity, matched}` |

응답 필드

- 레시피 목록: 그래프와 기여도 CSV에 모두 있는 레시피 중 레시피 CSV 순서로 상위 100개 (`server.py`의 `RECIPE_LIST_LIMIT`)
- `ingredients`: 기여도 CSV의 재료 이름 (기여도 높은 순)
    - 모델이 쓰는 이름과 같으므로 뺄 재료를 고를 때 그대로 전송
- 대체 재료 후보: 그 레시피에서 뺄 재료와 `category_name`이 같은 재료 (기여도가 비슷한 순, 레시피 전용 카테고리 행 반영, 응답의 `category_name`은 그 카테고리 이름, 화면에서 재료 이름 아래에 표시)
- `matched`: `ingredients` 중 고른 대체 재료 (화면에서 초록색으로 강조)
- 상세 응답의 `similarity`: 항상 `null` (화면은 목록의 유사도를 대신 표시)
- 카테고리 정보가 없는 재료를 빼려고 하면 빈 목록 (화면에 "대체 후보가 없어요" 표시)

오류 응답

- 형태: `{"error": "..."}` (화면 위쪽에 메시지 표시)
- 400: 파라미터 누락 (그 밖의 `ValueError` 포함)
- 404: 없는 API 경로, 없는 레시피, 그 레시피에 없는 뺄 재료, 그래프에 없는 대체 재료
- 500: 그 밖의 예외

## Colab / 노트북에서 실행

- 서버를 같은 파이썬 프로세스의 스레드로 띄우면 노트북에서 불러온 모델을 그대로 사용

```python
%cd /content/recipe-recommendation      # 프로젝트 루트
import threading
from src.main import build_parser, load_app
from ui import server

app = load_app(build_parser().parse_args([]))   # 인자 예: ["--top-k", "5"]
threading.Thread(target=server.run, kwargs={"app": app, "host": "0.0.0.0", "port": 8000}, daemon=True).start()

from google.colab import output
output.serve_kernel_port_as_window(8000)   # 새 창으로 화면 열기
```
