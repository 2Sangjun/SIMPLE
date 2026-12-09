# -*- coding: utf-8 -*-
"""
화면 스냅숏 - 서버 없이 여는 HTML 한 장 (multiview_ui.html + 화면 자료).

    python pipeline/ui_snapshot.py [나갈 파일] [--public]     (기본 export/simple_ui_snapshot.html)
    --public = 공개 배포용: 댓글 예시 · 기사 제목 · 링크를 자료에서 뺀다 (scrub)

multiview_ui.py 가 /data 로 주는 자료 (multiview_ui_data.build) 를 파일 안에 담고, fetch("/data") 만 그 자료로 돌려준다.
기사 · 댓글 원문을 여는 /drill · /shape 는 스냅숏에 넣지 않는다 (원문을 퍼뜨리지 않게) - 화면에는 '스냅숏에서는 열 수 없음' 으로 뜬다.
GitHub Pages 같은 정적 호스팅에 그대로 올릴 수 있다. 실제 자료로 만들 때는 그 자료를 공개해도 되는지 먼저 확인할 것.
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multiview_ui_data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "multiview_ui.html")

SHIM = """<script id="snapdata" type="application/json">%s</script>
<script>
/* 스냅숏 (pipeline/ui_snapshot.py): /data 는 이 파일에 담긴 자료, /drill · /shape 는 열 수 없음 */
(function () { var D = document.getElementById("snapdata").textContent, f0 = window.fetch.bind(window);
  window.fetch = function (u, o) { var s = typeof u === "string" ? u : u.url;
    var j = function (t) { return Promise.resolve(new Response(t, { status: 200, headers: { "Content-Type": "application/json" } })); };
    if (/^\\/data/.test(s)) return j(D);
    if (/^\\/(drill|shape|ctext)/.test(s)) return j(JSON.stringify({ error: "스냅숏에서는 원문을 열 수 없음 (python pipeline/multiview_ui.py 로 열 것)" }));
    return f0(u, o); }; })();
</script>
"""


DROP = {"ex", "tt", "ti", "titles", "comments"}   # 공개용: 댓글 예시 (ex · comments) · 기사 제목 (tt · ti · titles)


def scrub(x):
    """--public: 댓글 원문 · 기사 제목 · 링크를 빼고 수치 · 지도 점 · 시계열 · 낱말 비율만 남긴다."""
    if isinstance(x, dict):
        y = {k: scrub(v) for k, v in x.items() if k not in DROP}
        if "ti" in x and "u" in x and "n" in x:   # 주제 흐름 덩어리: 제목 대신 제목 낱말 (가나다순, 겹침 없음) - 화면 '낱말 흐름' 은 낱말만 셈
            y["ti"] = " ".join(sorted({t for t in re.split(r"[^0-9A-Za-z가-힣]+", str(x["ti"])) if t}))
        return y
    if isinstance(x, list): return [scrub(v) for v in x]
    if isinstance(x, str) and x.startswith(("http://", "https://")): return None
    return x


def main():
    args = [a for a in sys.argv[1:] if a != "--public"]; pub = "--public" in sys.argv
    out = args[0] if args else os.path.join(ROOT, "export", "simple_ui_snapshot.html")
    d = multiview_ui_data.build()
    if pub: d = scrub(d)
    data = json.dumps(d, ensure_ascii=False).replace("</", "<\\/")
    h = open(HTML, encoding="utf-8").read()
    i = h.find("<script")                       # 화면 스크립트보다 먼저 덮개를 넣는다
    if i < 0: sys.exit("multiview_ui.html 에 <script> 가 없음")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    open(out, "w", encoding="utf-8").write(h[:i] + SHIM % data + h[i:])
    print(f"{out} {os.path.getsize(out):,} bytes")


if __name__ == "__main__":
    main()
