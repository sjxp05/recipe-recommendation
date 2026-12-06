"""화면(index.html)과 API를 함께 띄우는 로컬 서버 (모델과 추천은 src/main.py의 함수를 그대로 사용)

실행: 프로젝트 루트에서 `python -m ui.server` (http://localhost:8000)
  - 서버가 준비되면 기본 브라우저로 화면을 엶 (끄기: --no-browser)
  - 포트 변경: `python -m ui.server --port 9000`
  - 모델·데이터 경로, --top-k 등 src/main.py와 같은 인자를 받음

API (모두 GET, JSON 응답)
  - /api/recipes                                         → 원본 레시피 목록 (CSV 순서 상위 100개)
  - /api/recipes/<id>                                    → 원본 레시피 상세
  - /api/substitutes?recipe_id=<id>&ingredient_name=<뺄 재료>
                                                         → 대체 재료 후보
  - /api/substitute-recipes?recipe_id=<id>&ingredient_name=<대체 재료>&removed=<뺄 재료>
                                                         → 대체 레시피 목록
  - /api/substitute-recipes/<id>?ingredient_name=<대체 재료>
                                                         → 대체 레시피 상세
"""
from __future__ import annotations

import json
import threading
import traceback
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from src.engine import _normalize_name, base_ingredient_members, read_taxonomy
from src.main import App, build_parser, find_recipes, find_substitutes, load_app

ROOT = Path(__file__).parent

# 원본 레시피 목록에 보여줄 레시피 수
RECIPE_LIST_LIMIT = 100

# 요청은 스레드마다 처리되므로 모델 호출은 한 번에 하나씩
_model_lock = threading.Lock()


class ApiError(Exception):
    """HTTP 상태 코드와 함께 돌려줄 API 오류"""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _require(params: dict, *names: str) -> list[str]:
    """쿼리 파라미터를 names 순서대로 꺼냄. 없거나 비어 있으면 400"""
    values = []
    for n in names:
        v = params.get(n, [""])[0]
        if not v:
            raise ApiError(400, f"'{n}' 파라미터가 필요합니다")
        values.append(v)
    return values


def _recipe_detail(app: App, recipe_id: str) -> dict:
    """레시피 상세 {id, name, ingredients, steps}

    ingredients: 기여도 CSV의 재료 이름 (기여도 높은 순, 모델의 재료 이름과 같음)
    그래프나 기여도 데이터에 없는 레시피면 KeyError → 404
    """
    if recipe_id not in app.recipe_index or recipe_id not in app.contributions:
        raise KeyError(recipe_id)
    return {
        "id": recipe_id,
        "name": app.recipe_names.get(recipe_id, ""),
        "ingredients": [name for name, _ in app.contributions[recipe_id]],
        "steps": app.recipe_steps.get(recipe_id, []),
    }


def list_recipes(app: App, limit: int = RECIPE_LIST_LIMIT) -> list[dict]:
    """원본 레시피 목록 [{id, name}]

      - 그래프와 기여도 데이터에 모두 있는 레시피 중 상위 limit개
      - 순서: 레시피 CSV에 적힌 순서
    """
    ids = [rid for rid in app.recipe_names if rid in app.contributions and rid in app.recipe_index]
    return [{"id": rid, "name": app.recipe_names[rid]} for rid in ids[:limit]]


def get_substitutes(app: App, recipe_id: str, removed: str) -> list[dict]:
    """뺄 재료(removed) 대신 쓸 base_ingredient 후보 [{ingredient_name, category, food_group}]

    분류 정보가 없는 재료면 빈 목록 (화면에 "대체 후보가 없어요" 표시)
    """
    _recipe_detail(app, recipe_id)
    contribution = dict(app.contributions[recipe_id])[removed]  # 레시피에 없는 재료면 404
    try:
        substitutes = find_substitutes(app, recipe_id, removed, contribution)
    except ValueError:
        return []
    # 후보는 모두 뺄 재료와 같은 food_group (같은 category 먼저, 모자라면 같은 food_group)
    food_group = read_taxonomy(app.taxonomy_path)[_normalize_name(removed)].food_group
    return [
        {
            "ingredient_name": item.base_ingredient,
            "category": item.category,
            "food_group": food_group,
        }
        for item in substitutes
    ]


def get_substitute_recipes(
    app: App, recipe_id: str, substitute: str, removed: str
) -> list[dict]:
    """substitute 계열 재료가 들어가고 removed 계열 재료는 없는 유사 레시피 [{id, name, similarity}]"""
    _recipe_detail(app, recipe_id)
    removed_base = read_taxonomy(app.taxonomy_path)[_normalize_name(removed)].base_ingredient
    return [
        {"id": rid, "name": app.recipe_names.get(rid, ""), "similarity": round(score, 3)}
        for rid, score in find_recipes(app, recipe_id, substitute, removed_base)
    ]


def get_substitute_recipe(app: App, recipe_id: str, substitute: str | None) -> dict:
    """대체 레시피 상세 {id, name, ingredients, steps, similarity, matched}

      - similarity: None (화면이 목록의 유사도를 대신 표시)
      - matched: ingredients 중 substitute 계열 재료 (화면에서 초록색으로 강조)
    """
    detail = _recipe_detail(app, recipe_id)
    members = set(base_ingredient_members(substitute, app.taxonomy_path)) if substitute else set()
    detail["similarity"] = None
    detail["matched"] = [name for name in detail["ingredients"] if name in members]
    return detail


def route(app: App, path: str, params: dict):
    """/api/... 경로에 맞는 함수를 불러 결과를 반환. 없는 경로면 404"""
    parts = [unquote(p) for p in path.strip("/").split("/")]  # ['api', ...]
    if parts == ["api", "recipes"]:
        return list_recipes(app)
    if len(parts) == 3 and parts[:2] == ["api", "recipes"]:
        return _recipe_detail(app, parts[2])
    if parts == ["api", "substitutes"]:
        return get_substitutes(app, *_require(params, "recipe_id", "ingredient_name"))
    if parts == ["api", "substitute-recipes"]:
        return get_substitute_recipes(
            app, *_require(params, "recipe_id", "ingredient_name", "removed")
        )
    if len(parts) == 3 and parts[:2] == ["api", "substitute-recipes"]:
        return get_substitute_recipe(
            app, parts[2], params.get("ingredient_name", [""])[0] or None
        )
    raise ApiError(404, "없는 API 경로입니다")


class Handler(SimpleHTTPRequestHandler):
    # /api/... 는 JSON으로 응답하고, 나머지 경로는 ui/ 폴더의 정적 파일로 응답
    #   - ApiError → 해당 상태 코드, KeyError → 404, ValueError → 400, 그 밖의 예외 → 500
    #   - 오류 본문: {"error": "..."}

    def do_GET(self):
        url = urlparse(self.path)
        if not url.path.startswith("/api/"):
            return super().do_GET()  # 정적 파일 (index.html, app.js, style.css)
        try:
            with _model_lock:
                body, status = route(self.server.app, url.path, parse_qs(url.query)), 200
        except ApiError as e:
            body, status = {"error": str(e)}, e.status
        except KeyError as e:
            body, status = {"error": f"찾을 수 없습니다: {e}"}, 404
        except ValueError as e:  # 분류 CSV에 없는 대체 재료 등
            body, status = {"error": f"잘못된 요청입니다: {e}"}, 400
        except Exception as e:  # 모델 쪽 오류
            traceback.print_exc()
            body, status = {"error": f"서버 오류: {e}"}, 500
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


def make_server(app: App, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """ui/ 폴더를 정적 파일 루트로 쓰는 서버 생성 (아직 시작하지 않음)"""
    httpd = ThreadingHTTPServer((host, port), partial(Handler, directory=str(ROOT)))
    httpd.app = app  # Handler가 self.server.app으로 사용
    return httpd


def run(
    app: App, host: str = "127.0.0.1", port: int = 8000, open_browser: bool = False
) -> None:
    """서버를 띄우고 Ctrl+C까지 요청 처리 (노트북에서는 스레드로 실행)

    open_browser: 서버가 포트를 연 뒤 기본 브라우저로 화면을 엶
    """
    httpd = make_server(app, host, port)
    # 0.0.0.0 등 모든 주소로 열었으면 브라우저는 이 컴퓨터 주소로 접속
    url = f"http://{'127.0.0.1' if host in ('', '0.0.0.0', '::') else host}:{port}"
    print(f"{url} 에서 실행 중 (종료: Ctrl+C)")
    if open_browser:
        # 포트는 이미 열려 있으므로 serve_forever 전에 열어도 요청은 대기했다가 처리됨
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main() -> None:
    parser = build_parser(__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--no-browser", action="store_true", help="시작할 때 브라우저를 열지 않음"
    )
    args = parser.parse_args()

    print("모델과 데이터를 불러오는 중...")
    app = load_app(args)
    print(
        f"레시피 {len(app.recipe_index)}개, 재료 정보가 있는 레시피 {len(app.contributions)}개"
    )
    run(app, args.host, args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
