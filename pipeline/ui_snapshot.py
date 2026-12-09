# -*- coding: utf-8 -*-
"""
화면 스냅숏 - 서버 없이 여는 HTML 한 장 (multiview_ui.html + 화면 자료).

    python pipeline/ui_snapshot.py [나갈 파일]      (기본 export/simple_ui_snapshot.html)

multiview_ui.py 가 /data 로 주는 자료 (multiview_ui_data.build) 를 파일 안에 담고, fetch("/data") 만 그 자료로 돌려준다.
기사 · 댓글 원문을 여는 /drill · /shape 는 스냅숏에 넣지 않는다 (원문을 퍼뜨리지 않게) - 화면에는 '스냅숏에서는 열 수 없음' 으로 뜬다.
GitHub Pages 같은 정적 호스팅에 그대로 올릴 수 있다. 실제 자료로 만들 때는 그 자료를 공개해도 되는지 먼저 확인할 것.
"""
import json, os, sys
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


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "export", "simple_ui_snapshot.html")
    data = json.dumps(multiview_ui_data.build(), ensure_ascii=False).replace("</", "<\\/")
    h = open(HTML, encoding="utf-8").read()
    i = h.find("<script")                       # 화면 스크립트보다 먼저 덮개를 넣는다
    if i < 0: sys.exit("multiview_ui.html 에 <script> 가 없음")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    open(out, "w", encoding="utf-8").write(h[:i] + SHIM % data + h[i:])
    print(f"{out} {os.path.getsize(out):,} bytes")


if __name__ == "__main__":
    main()
