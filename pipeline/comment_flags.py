# -*- coding: utf-8 -*-
"""
광고 · 반복 댓글 표시 - 지우지 않고 구별한다 (10/25 피드백: "없앨 필요는 없지만 구별할 필요는 있다").

    10/29 선행연구 관행으로 고침 (D16):
    같은 글     정규화한 글(공백 · 기호 · 이모지 뺌, 8자 이상)이 이 주제의 **다른 기사 2개 이상**, **다른 계정 2개 이상**에 있다.
                여러 계정이 같은 댓글을 다는 것 (네이버 '가짜 합의', KAIST 2021). 한 계정의 되풀이는 '도배 작성자'로.
                같은 기사 안의 짧은 되풀이("ㅋㅋ")는 표시하지 않는다
    동시 복붙   같은 글을 **다른 계정이 60초 안에** (Keller, Schoch, Stier & Yang 2020 - 2012 국정원 트위터 여론 조작의 co-tweet:
                1분 안에 같은 글. 보통 이용자 사이에서는 거의 없다). 조직적 의심 - 가장 센 표시
    거의 같은 글 글자 3-gram MinHash (64 해시, 16 띠 × 4) 로 후보를 찾고 실제 Jaccard ≥ 0.8 (Broder 1997 · Lee et al. 2022), 15자 이상,
                다른 기사 2개 이상 · 다른 계정 2개 이상. 숫자 · 링크 · 몇 글자만 바꾼 도배
    도배 작성자 한 계정(마스킹 id)이 같은 글 · 거의 같은 글 **쌍 3개 이상** (Chen et al. 2011 '인터넷 물 군대' - 비슷한 댓글 쌍 3개,
                보통 이용자도 같은 댓글을 두 번은 단다). 마스킹 id 는 사람끼리 겹칠 수 있다 - 다른 id 는 반드시 다른 계정이지만 같은 id 는 아닐 수 있다
    광고        URL · 전화번호 · 오픈채팅 · 텔레그램 · 수익 · 부업 · 리딩방 같은 사전 말 (2개 이상이면 광고, 1개면 '광고 의심').
                규칙 문턱의 관행은 못 찾았다 (스팸 연구는 URL · 사전 말을 분류기 특징으로 쓴다) - 근거 없음, 사람 점검 필요

    LLM 없음 - 규칙과 해시만. 결과는 표시 · 통계뿐이고 측정은 그대로 둔다 (빼고 잰 값은 따로 싣는다).

    python pipeline/comment_flags.py [주제...]    -> cache/flags/{주제}.json  {comment_no: [표시...]} · 통계
"""
import json, os, re, sys, zlib
from collections import Counter, defaultdict

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
sys.path.insert(0, "pipeline")
import topics

OUT = "cache/flags"
NORM = re.compile(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ]")
URL = re.compile(r"https?://|www\.|\.(com|kr|net|ly|me)/|bit\.ly", re.I)
PHONE = re.compile(r"01[016789][-.\s]?\d{3,4}[-.\s]?\d{4}")
AD = re.compile(r"오픈\s?채팅|오픈톡|텔레그램|카톡\s?문의|카카오톡\s?친구|수익\s?인증|고수익|부업|재택\s?알바|리딩방|무료\s?상담|무료\s?체험|종목\s?추천|급등주|코인\s?추천|대출\s?문의|입금|프로필\s?참고|프로필\s?링크")
NH, BANDS = 64, 16
SEEDS = [zlib.crc32(f"mh{i}".encode()) for i in range(NH)]


def norm(t): return NORM.sub("", (t or "").lower())


def shingles(s, n=3): return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


def minhash(sh):
    hs = np.array([zlib.crc32(x.encode()) for x in sh], dtype=np.uint64)
    return np.array([int(((hs * 2654435761 + s) % 4294967311).min()) for s in SEEDS], dtype=np.uint64)


def flag(rows):
    """rows = [{no, u, text, author}] -> {no: [표시]}, 통계"""
    F = defaultdict(set)
    nt = [norm(r["text"]) for r in rows]
    # 같은 글 - 다른 기사 2+ · 다른 계정 2+
    arts, auth, byt = defaultdict(set), defaultdict(set), defaultdict(list)
    for i, (r, t) in enumerate(zip(rows, nt)):
        if len(t) >= 8: arts[t].add(r["u"]); byt[t].append(i); r.get("author") and auth[t].add(r["author"])
    for r, t in zip(rows, nt):
        if len(t) >= 8 and len(arts[t]) >= 2 and len(auth[t]) >= 2: F[r["no"]].add("same")
    # 동시 복붙 - 같은 글을 다른 계정이 60초 안에 (Keller et al. 2020 co-tweet)
    for t, ids in byt.items():
        if len(auth[t]) < 2: continue
        tm = sorted((rows[i]["ts"], i) for i in ids if rows[i].get("ts") is not None)
        for (t1, i1), (t2, i2) in zip(tm, tm[1:]):
            if t2 - t1 <= 60 and rows[i1].get("author") != rows[i2].get("author"): F[rows[i1]["no"]].add("sync"); F[rows[i2]["no"]].add("sync")
    # 거의 같은 글 - MinHash 띠로 후보 쌍, 실제 Jaccard 로 확인 (같은 글로 이미 잡힌 것끼리는 건너뛴다)
    idx = [i for i, t in enumerate(nt) if len(t) >= 15]
    SH = {i: shingles(nt[i]) for i in idx}; buckets = defaultdict(list)
    for i in idx:
        m = minhash(SH[i]); rr = NH // BANDS
        for b in range(BANDS): buckets[(b, m[b * rr:(b + 1) * rr].tobytes())].append(i)
    parent = {i: i for i in idx}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for ids in buckets.values():
        if len(ids) < 2 or len(ids) > 400: continue           # 너무 큰 통은 짧은 상투어 - 건너뛴다
        a = ids[0]
        for b in ids[1:]:
            if find(a) != find(b) and nt[a] != nt[b]:
                j = len(SH[a] & SH[b]) / len(SH[a] | SH[b])
                if j >= 0.8: parent[find(a)] = find(b)
    groups = defaultdict(list)
    for i in idx: groups[find(i)].append(i)
    for g in groups.values():
        if len(g) >= 2 and len({rows[i]["u"] for i in g}) >= 2 and len({nt[i] for i in g}) >= 2 and len({rows[i].get("author") for i in g} - {None}) >= 2:
            for i in g: F[rows[i]["no"]].add("near")
    # 도배 작성자 - 한 계정의 같은 글 · 거의 같은 글 쌍 3개+ (Chen et al. 2011). 열쇠 = 같은 글(8자+)이면 그 글, 거의 같은 글 무리면 그 무리
    key = {}
    for i, t in enumerate(nt):
        if len(t) >= 8: key[i] = ("t", t)
    for g in groups.values():
        if len(g) >= 2:
            for i in g: key[i] = ("g", find(g[0]))
    by = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        if r.get("author") and i in key: by[r["author"]][key[i]].append(i)
    spam_auth = set()
    for a, ks in by.items():
        pairs = sum(len(v) * (len(v) - 1) // 2 for v in ks.values())
        if pairs >= 3:
            spam_auth.add(a)
            for v in ks.values():
                if len(v) >= 2:
                    for i in v: F[rows[i]["no"]].add("spammer")
    # 광고
    for r in rows:
        t = r["text"] or ""; hit = bool(URL.search(t)) + bool(PHONE.search(t)) + len(set(AD.findall(t)))
        if hit >= 2: F[r["no"]].add("ad")
        elif hit == 1: F[r["no"]].add("ad?")
    st = Counter(f for fs in F.values() for f in fs)
    st = {"comments": len(rows), "flagged": sum(1 for fs in F.values() if fs), **dict(st), "spam_authors": len(spam_auth)}
    return {k: sorted(v) for k, v in F.items() if v}, st


def ts(d):
    """'2026-09-21T13:10:57+0900' -> 초 (없으면 None)"""
    from datetime import datetime
    try: return datetime.strptime(d, "%Y-%m-%dT%H:%M:%S%z").timestamp()
    except (TypeError, ValueError): return None


def load(d):
    rows, arts = [], {}
    for ln in open(f"{d}/full_comments.jsonl", encoding="utf-8"):
        r = json.loads(ln)
        if "error" not in r: arts[r["u"]] = r
    for u, r in arts.items():
        for c in r["comments"]:
            if c["text"] and not c.get("deleted", False) in (True, "True"):
                rows.append({"no": c["comment_no"], "u": u, "text": c["text"], "author": c.get("author_masked_id"), "ts": ts(c.get("date"))})
    return rows


def main(name, d=None):
    os.makedirs(OUT, exist_ok=True)
    rows = load(d or topics.load()[name]["d"]); F, st = flag(rows)
    json.dump({"flags": F, "stats": st}, open(f"{OUT}/{name}.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{name}: " + " · ".join(f"{k} {v}" for k, v in st.items()), flush=True)
    txt = {r["no"]: r["text"] for r in rows}
    for f in ("same", "sync", "near", "spammer", "ad", "ad?"):
        ex = [txt[n] for n, fs in F.items() if f in fs][:3]
        if ex: print(f"   {f:7s} 예: " + " | ".join(" ".join(t.split())[:50] for t in ex), flush=True)
    return st


if __name__ == "__main__":
    for name in sys.argv[1:] or list(topics.pool()):
        main(name)
