# -*- coding: utf-8 -*-
"""정서 코드북 만들기용 표본 (12/08, 제목 포함, 비용 없음, emotion_items.py 복사 · 규모만 키움).
이슈 16 개에서 댓글 12 개씩 (총 192) 고정 표본. 이슈 · 기사 종류가 고루 섞이게
기사마다 3 개까지만 뽑고, 복붙 · ㅋㅋ · 링크만 있는 댓글은 뺀다. 고르는 씨앗 고정.
화면 `/emotion` (pipeline/emotion_label_template.html) 이 이 파일을 읽고,
답은 cache/landscape/emotion_labels.json 에 쌓인다.
python pipeline/emotion_items.py  -> cache/landscape/emotion_cb_sample.json
"""
import hashlib, json, os, re, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = "cache/landscape/emotion_cb_sample.json"
K = 188         # 이슈마다 문항 수 (16 x 188 = 3008)
MAX_ART = 8     # 기사 하나에서 최대
HANGUL = re.compile(r"[가-힣]")
URL = re.compile(r"https?://|www\.")


def h(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def usable(t):
    t = " ".join(t.split())
    return len(t) >= 12 and len(HANGUL.findall(t)) >= 6 and not URL.search(t)


def main():
    import topics
    from issue_keywords import SRC_ALL, members
    from multiview_raw import rows, ok
    import multiview_issue_time as MT
    F = members("main"); items = []; per_issue = Counter()
    for ci, (name, ts, EV, d0, d1) in enumerate(SRC_ALL):
        D, row, ref = MT.combine_h(ts); per = {}
        for T in ts:
            for x in rows(f"{topics.load()[T]['d']}/full_comments.jsonl"):
                i = row.get(x.get("u", "").split("?")[0])
                if i is None or i in per: continue
                per[i] = [(c["text"], c) for c in x.get("comments", []) if (c.get("level") or 1) in (1, "1") and ok(c)]
        for ii, (iss, urls) in enumerate(F[name].items()):
            key = f"{name[:2]} · {iss}"; cand = []
            for u in urls:
                i = row.get(u)
                if i is None: continue
                ti = str(D["ti"][i])[:120]
                for t, c in per.get(i, []):
                    if usable(t): cand.append(dict(url=u, title=ti, text=" ".join(t.split()), likes=c.get("likes"), date=c.get("date")))
            cand.sort(key=lambda c: h(c["text"] + c["url"] + str(ci) + str(ii)))
            picked = []; na = Counter(); pref = set()
            for c in cand:
                p = re.sub(r"\s+", "", c["text"])[:25]
                if na[c["url"]] >= MAX_ART or p in pref: continue
                picked.append(c); na[c["url"]] += 1; pref.add(p)
                if len(picked) == K: break
            picked.sort(key=lambda c: (c["date"] or ""))
            for c in picked:
                per_issue[key] += 1
                items.append(dict(id=f"e{len(items) + 1:04d}", issue=key, title=c["title"], text=c["text"],
                                  likes=c.get("likes", 0), date=c["date"]))
            print(f"{key}: 후보 {len(cand):,} -> {len(picked)}", flush=True)
    meta = dict(built_at=__import__("time").strftime("%Y-%m-%d %H:%M"), k=K, n=len(items),
                note="정서 · 요구 사람 대조 표본 - 이슈마다 고정 12 개, 기사마다 3 개까지. 모델 판정은 화면에 안 보낸다.")
    json.dump(dict(meta=meta, items=items), open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("이슈", len(per_issue), "· 문항", len(items), "->", OUT)


if __name__ == "__main__":
    main()
