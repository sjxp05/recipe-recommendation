"""화면(index.html)과 API를 함께 띄우는 로컬 서버 (표준 라이브러리만 사용)

실행: `python server.py` (http://localhost:8000), 포트 변경: `python server.py --port 9000`

API (모두 GET, JSON 응답)
  - /api/recipes                                         → 원본 레시피 목록
  - /api/recipes/<id>                                    → 원본 레시피 상세
  - /api/substitutes?recipe_id=<id>&ingredient_name=<뺄 재료>
                                                         → 대체 재료 후보
  - /api/substitute-recipes?recipe_id=<id>&ingredient_name=<대체 재료>
                                                         → 대체 레시피 목록
  - /api/substitute-recipes/<id>                         → 대체 레시피 상세

각 경로는 recommender.py의 같은 이름 함수를 그대로 호출 (모델 연결은 recommender.py에서 함)
"""
from __future__ import annotations

import argparse
import json
import traceback
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import recommender

ROOT = Path(__file__).parent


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


def route(path: str, params: dict):
    """/api/... 경로에 맞는 recommender 함수를 불러 결과를 반환. 없는 경로면 404"""
    parts = [unquote(p) for p in path.strip("/").split("/")]  # ['api', ...]
    if parts == ["api", "recipes"]:
        return recommender.list_recipes()
    if len(parts) == 3 and parts[:2] == ["api", "recipes"]:
        return recommender.get_recipe(parts[2])
    if parts == ["api", "substitutes"]:
        return recommender.get_substitutes(*_require(params, "recipe_id", "ingredient_name"))
    if parts == ["api", "substitute-recipes"]:
        return recommender.get_substitute_recipes(*_require(params, "recipe_id", "ingredient_name"))
    if len(parts) == 3 and parts[:2] == ["api", "substitute-recipes"]:
        return recommender.get_substitute_recipe(parts[2])
    raise ApiError(404, "없는 API 경로입니다")


class Handler(SimpleHTTPRequestHandler):
    # /api/... 는 JSON으로 응답하고, 나머지 경로는 ui/ 폴더의 정적 파일로 응답
    #   - ApiError → 해당 상태 코드, KeyError → 404, 그 밖의 예외 → 500
    #   - 오류 본문: {"error": "..."}

    def do_GET(self):
        url = urlparse(self.path)
        if not url.path.startswith("/api/"):
            return super().do_GET()  # 정적 파일 (index.html, app.js, style.css)
        try:
            body, status = route(url.path, parse_qs(url.query)), 200
        except ApiError as e:
            body, status = {"error": str(e)}, e.status
        except KeyError as e:
            body, status = {"error": f"찾을 수 없습니다: {e}"}, 404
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


def make_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """ui/ 폴더를 정적 파일 루트로 쓰는 서버 생성 (아직 시작하지 않음)"""
    return ThreadingHTTPServer((host, port), partial(Handler, directory=str(ROOT)))


def run(host: str = "127.0.0.1", port: int = 8000) -> None:
    """서버를 띄우고 Ctrl+C까지 요청 처리 (노트북에서는 스레드로 실행)"""
    httpd = make_server(host, port)
    print(f"http://{host}:{port} 에서 실행 중 (종료: Ctrl+C)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    run(args.host, args.port)
