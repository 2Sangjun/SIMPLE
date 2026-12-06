# -*- coding: utf-8 -*-
"""
제출용 스냅숏 - 서버 없이 여는 HTML 한 장 (11/12 개발자 '서버랑 별개로 제출할만한 html snapshot').

    bubble_template.html + meta.json (serve.py /bubble 과 같은 자리) 에 화면이 받아 오는 자료 (data/…) 를 gzip · base64 로 담고,
    fetch("data/…") 만 그 자료로 돌려주는 덮개를 맨 앞에 넣는다. 브라우저가 DecompressionStream 으로 풀어 쓴다 (Chrome 80+ · Safari 16.4+ · Firefox 113+).
    서버가 있어야 하는 것 (+ 새 주제 · 별자리 · 예전 지도 고리) 은 숨긴다.

    python pipeline/snapshot.py [나갈 파일]        (기본 export/simple_demo_{오늘}.html, SPREAD 는 serve.py 와 같음)
"""
import base64, datetime, glob, gzip, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT = os.path.join(ROOT, os.getenv("SPREAD", "cache/spread_demo_1103"))
TEMPLATE = os.path.join(ROOT, "pipeline", "bubble_template.html")
FILES = ("artmeet", "base", "cmdots", "cmflow", "cmread", "cmrel", "cmside", "cmstream", "likes", "motion", "pace", "side")   # 화면이 fetch 하는 것 (bubble_template.html load)

SHIM = """<script>
/* 스냅숏 (pipeline/snapshot.py) - fetch("data/…") 를 이 파일에 담긴 자료로 */
(() => { const Z = JSON.parse(document.getElementById("snapz").textContent), f0 = window.fetch.bind(window);
  window.fetch = (u, o) => { const s = typeof u === "string" ? u : u.url, m = s.match(/^(?:\\.\\/)?data\\/(.+)$/); if (!m) return f0(u, o);
    const k = decodeURIComponent(m[1]); if (!(k in Z)) return Promise.resolve(new Response("{}", { status: 404 }));
    const b = Uint8Array.from(atob(Z[k]), c => c.charCodeAt(0)), st = new Blob([b]).stream().pipeThrough(new DecompressionStream("gzip"));
    return Promise.resolve(new Response(st, { status: 200, headers: { "Content-Type": "application/json" } })); }; })();
</script>
<style>#newtopic, #newtopic + .old { display: none !important; }</style>
"""


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "export", f"simple_demo_{datetime.date.today():%m%d}.html")
    meta = open(os.path.join(SPLIT, "meta.json"), encoding="utf-8").read()
    order = json.loads(meta)["order"]
    Z, raw = {}, 0
    def put(rel):
        nonlocal raw
        b = open(os.path.join(SPLIT, rel), "rb").read(); raw += len(b)
        Z[rel.replace(os.sep, "/")] = base64.b64encode(gzip.compress(b, 9)).decode("ascii")
    for f in ("compare.json", "refinfo.json"):
        if os.path.exists(os.path.join(SPLIT, f)): put(f)
    for t in order:
        for f in FILES:
            if os.path.exists(os.path.join(SPLIT, t, f + ".json")): put(os.path.join(t, f + ".json"))
        for p in sorted(glob.glob(os.path.join(SPLIT, t, "cm", "*.json"))): put(os.path.relpath(p, SPLIT))
    html = open(TEMPLATE, encoding="utf-8").read().replace("__DATA__", meta.replace("</", "<\\/"))
    data = '<script type="application/json" id="snapz">' + json.dumps(Z, separators=(",", ":")) + "</script>\n"
    i = html.index("<script>")
    html = html[:i] + data + SHIM + html[i:]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8", newline="\n").write(html)
    print(f"{out}  자료 {len(Z)} 개 · 원래 {raw / 1e6:.1f} MB → 파일 {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
