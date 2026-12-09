# -*- coding: utf-8 -*-
"""Multi-View 상태 화면 (localhost). python pipeline/multiview_ui.py [포트=8800] -> http://localhost:8800
읽는 것: cache/landscape/multiview_issue.json (D116) · 옹호와 비난은 아직 값이 없어 '대기' 로 표시 (지지도는 12/07 뺌). 읽기만 함 (수집 · 쓰기 없음)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multiview_ui_data, multiview_drill
from urllib.parse import urlparse, parse_qs
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "multiview_ui.html")
class H(BaseHTTPRequestHandler):
    def do_GET(s):
        if s.path.startswith("/data"):
            b = json.dumps(multiview_ui_data.build(), ensure_ascii=False).encode("utf-8"); t = "application/json; charset=utf-8"
        elif s.path.startswith("/drill"):   # 열어보기: 이슈 · 시각 구간에 든 기사 · 댓글 원문 (읽기만)
            q = {k: v[0] for k, v in parse_qs(urlparse(s.path).query).items()}
            try: r = multiview_drill.drill(q["i"], q["a"], q["b"], q.get("kind", "art"), q.get("sort", "react"), q.get("n", 30), q.get("tg") or None, q.get("sg"))
            except Exception as e: r = {"error": "%s: %s" % (type(e).__name__, str(e)[:200])}
            b = json.dumps(r, ensure_ascii=False).encode("utf-8"); t = "application/json; charset=utf-8"
        elif s.path.startswith("/ctext"):   # ④ 갈등 지도: 점마다 댓글 원문 (160 자, 읽기만)
            q = {k: v[0] for k, v in parse_qs(urlparse(s.path).query).items()}
            try: r = json.load(open(os.path.join(ROOT, "cache", "landscape", "multiview_conflict_map_text.json"), encoding="utf-8"))[q["i"]]
            except Exception as e: r = {"error": "%s: %s" % (type(e).__name__, str(e)[:200])}
            b = json.dumps(r, ensure_ascii=False).encode("utf-8"); t = "application/json; charset=utf-8"
        elif s.path.startswith("/shape"):   # 이슈 전체 값 (주제 수 · 쌍거리) 의 근거 기사 (읽기만)
            q = {k: v[0] for k, v in parse_qs(urlparse(s.path).query).items()}
            try: r = multiview_drill.shape(q["i"], q.get("mode", "topics"))
            except Exception as e: r = {"error": "%s: %s" % (type(e).__name__, str(e)[:200])}
            b = json.dumps(r, ensure_ascii=False).encode("utf-8"); t = "application/json; charset=utf-8"
        else: b = open(HTML, "rb").read(); t = "text/html; charset=utf-8"
        s.send_response(200); s.send_header("Content-Type", t); s.send_header("Content-Length", str(len(b))); s.end_headers(); s.wfile.write(b)
    def log_message(s, *a): pass
if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8800
    print(f"Multi-View http://localhost:{port}", flush=True); ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
