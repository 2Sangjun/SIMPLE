# -*- coding: utf-8 -*-
"""
Multi-View 초벌 값 (11/30, docs/multiview_design.md) - LLM 없이 재는 하위 지표를 네 주제 (+ 비교군 뉴스, 견줄 수 있는 것만) 로 한 번 잼.
-> {SPLIT}/multiview_raw.json · docs/multiview_raw_report.md   (요청 없음, LLM 없음)

**초벌**: 식 · 문턱은 정하지 않은 임시 값 (TMP). 등록 (measures.py) · 화면 · 결론에 안 씀 - 보여 주는 법을 정할 때 숫자 감 잡기용.
재료: full_comments / full_replies (가린 ID · 공감 · 비공감 · 답글) · base.json (기사 시각 · 언론사 · 쟁점 g · 쟁점 유사도 gs · 키워드 거리 R · 쟁점 sim) · 섹션 = ref_sections 중심 최근접 (sid 있으면 sid)
python pipeline/multiview_raw.py
"""
import json, os, re, sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
import topics
from social_mbti import clean
from ref_levels import REF
from ref_sections import SEC, centroids, topic_emb, unit
import baseline

SPLIT = AX.SPLIT
TMP = dict(top=0.10, mix_min=10, mix_lo=1 / 3, mix_hi=2 / 3, overlap=0.05, alive=0.25)   # 임시 값 - 정할 때 D 번호
SIDS = {"100": "정치", "101": "경제", "102": "사회", "103": "생활/문화", "104": "세계", "105": "IT/과학"}   # ref_sections.SEC 이름과 같게


def rows(p):
    if not os.path.exists(p): return
    for l in open(p, encoding="utf-8-sig"):
        try: yield json.loads(l)
        except ValueError: pass


def ok(c): return str(c.get("deleted")) != "True" and c.get("text")


def H(p):
    p = np.asarray([x for x in p if x > 0], float); p = p / p.sum() if len(p) else p
    return float(-(p * np.log(p)).sum()) if len(p) else 0.0


def _f(x, n): return "-" if x is None else f"{x:.{n}f}"      # 없는 값 (선택 필드를 뺀 자료) 은 '-'


def nent(p): return H(p) / np.log(len(p)) if len(p) > 1 else 0.0


def react(C):
    """갈등 (메타): 비공감 몫 · 반응 엇갈림 · 답글 이어짐"""
    L = np.array([int(c.get("likes") or 0) for c in C]); D = np.array([int(c.get("dislikes") or 0) for c in C]); R = np.array([int(c.get("reply_count") or 0) for c in C])
    T = L + D; m = T >= TMP["mix_min"]; f = np.where(T > 0, D / np.maximum(T, 1), np.nan)
    return dict(dislike_share=float(D.sum() / max(T.sum(), 1)), dislike_mean=float(np.nanmean(f)) if np.isfinite(f).any() else None,
                mixed=float(np.mean((f[m] >= TMP["mix_lo"]) & (f[m] <= TMP["mix_hi"]))) if m.any() else None, n_mix_base=int(m.sum()),
                replied=float(np.mean(R >= 1)) if len(R) else None)


def accounts(C, art_of, day_of):
    acc = Counter(); arts = defaultdict(set); days = defaultdict(set)
    for c in C:
        a = c.get("author_masked_id")
        if not a: continue
        acc[a] += 1; arts[a].add(art_of(c)); days[a].add(day_of(c))
    n = len(acc); v = np.sort(np.array(list(acc.values())))[::-1]; k = max(int(np.ceil(n * TMP["top"])), 1)
    return dict(accounts=n, per_account=float(v.sum() / max(n, 1)), repeat_2arts=float(np.mean([len(s) >= 2 for s in arts.values()])) if n else None,
                repeat_2days=float(np.mean([len(s) >= 2 for s in days.values()])) if n else None, top10_share=float(v[:k].sum() / max(v.sum(), 1)))


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]; CEN = centroids()[0] if baseline.has_ref() else None; POOL = []; out = dict(tmp=TMP, topic={}, note="초벌 - 식 · 문턱 미정")
    for T in order:
        v = topics.load()[T]; d = v["d"]; B = AX.J(T, "base"); A = B["articles"]; t0 = datetime.fromisoformat(B["issue"]["t0"]); span = float(B["issue"]["span_h"])
        U = {a["u"]: a for a in A}
        C = [dict(c, u=x["u"]) for x in rows(f"{d}/full_comments.jsonl") if x.get("u") in U for c in x.get("comments", []) if (c.get("level") or 1) in (1, "1") and ok(c)]
        Rp = [dict(r, u=x["u"]) for x in rows(f"{d}/full_replies.jsonl") if x.get("u") in U for r in x.get("replies", []) if ok(r)]
        day = lambda c: (datetime.fromisoformat(c["date"][:19]) - t0).days
        o = dict(n_art=len(A), n_com=len(C), n_rep=len(Rp), n_press=len({a["s"] for a in A}))
        # 참여도
        o.update(accounts(C + Rp, lambda c: c["u"], day)); o["comments_per_art"] = len(C) / max(len(A), 1)
        # 갈등 (메타)
        o.update(react(C))
        POOL += C
        # 파급력: 토픽 다양성 · 확산 범위 (언론사 · 섹션) · 내용 확산 속도
        g = np.array([int(a.get("g", -1)) for a in A]); k = int(B["issues"]["k"]); rc = np.array([float(a.get("rc") or 0) for a in A])
        sh_a = np.array([(g == i).sum() for i in range(k)], float); sh_c = np.array([rc[g == i].sum() for i in range(k)], float)
        o["topic_div_art"] = nent(sh_a); o["topic_div_com"] = nent(sh_c); o["n_issues"] = k
        pc = Counter(a["s"] for a in A); o["press_eff"] = float(np.exp(H(list(pc.values()))))
        E = topic_emb(T); sec = Counter()
        for a in A:
            m = re.search(r"sid=(\d+)", a.get("u") or "")
            if m and m.group(1) in SIDS: sec[SIDS[m.group(1)]] += 1
            elif CEN is not None and a["u"] in E: sec[SEC[int(np.argmax(CEN @ unit(np.asarray(E[a["u"]], "float32"))))]] += 1
        o["sections"] = dict(sec); o["section_div"] = nent([sec.get(s, 0) for s in SEC]); o["n_sections"] = sum(1 for s in SEC if sec.get(s))
        h = np.array([float(a["h"]) for a in A]) / 24; R = np.array([float(a["R"]) for a in A]); f = np.isfinite(R)
        o["spread_speed"] = float(np.polyfit(h[f], R[f], 1)[0]) if f.sum() > 10 else None          # 키워드 거리 하루당 기울기
        # 복잡도: 문제 중첩도 · 구조 (Rao-Stirling, 쟁점 sim)
        gs = [sorted(a["gs"], reverse=True) for a in A if a.get("gs") and len(a["gs"]) >= 2]
        o["overlap"] = float(np.mean([s[0] - s[1] < TMP["overlap"] for s in gs])) if gs else None
        S = np.array(B["issues"]["sim"], float); p = sh_a / sh_a.sum()
        o["rao_stirling"] = float(sum(p[i] * p[j] * (1 - S[i, j]) for i in range(k) for j in range(k) if i != j))
        # Tracker: 달력 위 하루 규모 (댓글 = 단 시각, 기사 = 게시 시각) · 정점 몫 · 살아 있는 날
        nd = int(np.ceil(span / 24)); da = Counter(int(x) for x in h if 0 <= x < nd); dc = Counter(day(c) for c in C if 0 <= day(c) < nd)
        ser = [dict(date=(t0 + timedelta(days=i)).strftime("%Y-%m-%d"), art=da.get(i, 0), com=dc.get(i, 0)) for i in range(nd)]
        cs = np.array([s["com"] for s in ser], float)
        o["daily"] = ser; o["peak_share"] = float(cs.max() / max(cs.sum(), 1)); o["alive_days"] = int((cs >= TMP["alive"] * cs.max()).sum()); o["days"] = nd
        out["topic"][T] = o
        print(f"{T}: 기사 {o['n_art']} · 댓글 {o['n_com']} · 계정 {o['accounts']} · 비공감 {_f(o['dislike_share'], 2)} · 엇갈림 {_f(o['mixed'], 3)} · 쟁점 {k} · 섹션 {o['n_sections']} · 중첩 {o['overlap'] if o['overlap'] is None else round(o['overlap'], 2)}")
    # 비교군 뉴스 - 댓글 한 개 단위 비율만 (계정 · 쟁점 · 시간은 무작위 표본이라 견줄 수 없음)
    # 비교군: 기준 말뭉치 댓글, 없으면 이 자료의 모든 주제 댓글 (baseline.py - 자기 자료 눈금이면 이 자료 안에서만 상대적)
    C = [c for x in rows(f"{baseline.REF}/comments.jsonl") for c in x.get("comments", []) if (c.get("level") or 1) in (1, "1") and ok(c)] if baseline.has_ref() else POOL
    out["ref"] = dict(n_com=len(C), basis=baseline.basis(), **react(C)); print("비교군", out["ref"])
    json.dump(clean(out), open(f"{SPLIT}/multiview_raw.json", "w", encoding="utf-8"), ensure_ascii=False)
    report(out, order)


def report(out, order):
    P = lambda x, f="{:.2f}": "-" if x is None else f.format(x)
    rowsdef = [("참여도", "논의량 (기사 · 댓글 · 답글)", lambda o: f"{o['n_art']:,} · {o['n_com']:,} · {o['n_rep']:,}", None),
               ("참여도", "규모 (가린 계정, 하한)", lambda o: f"{o['accounts']:,}", None),
               ("참여도", "기사당 댓글", lambda o: P(o["comments_per_art"], "{:.1f}"), None),
               ("참여도", "지속성 - 다른 기사 2 개 이상 계정", lambda o: P(o["repeat_2arts"], "{:.0%}"), None),
               ("참여도", "지속성 - 다른 날 2 일 이상 계정", lambda o: P(o["repeat_2days"], "{:.0%}"), None),
               ("참여도", "답글 이어짐 (답글 받은 댓글)", lambda o: P(o["replied"], "{:.1%}"), "replied"),
               ("참여도", "집중도 (위 10% 계정 몫)", lambda o: P(o["top10_share"], "{:.0%}"), None),
               ("갈등", "비공감 몫 (비공감 ÷ 공감 + 비공감)", lambda o: P(o["dislike_share"], "{:.1%}"), "dislike_share"),
               ("갈등", "반응 엇갈림 (반응 10 이상 중 비공감 ⅓ ~ ⅔)", lambda o: P(o["mixed"], "{:.1%}"), "mixed"),
               ("파급력", "토픽 다양성 (쟁점 기사 몫 정규화 엔트로피)", lambda o: P(o["topic_div_art"]), None),
               ("파급력", "토픽 다양성 (쟁점 댓글 몫)", lambda o: P(o["topic_div_com"]), None),
               ("파급력", "확산 범위 - 언론사 (수 · 실질 수)", lambda o: f"{o['n_press']} · {o['press_eff']:.0f}", None),
               ("파급력", "확산 범위 - 섹션 (수 · 정규화 엔트로피)", lambda o: f"{o['n_sections']} · {o['section_div']:.2f}", None),
               ("파급력", "내용 확산 속도 (키워드 거리 하루당)", lambda o: P(o["spread_speed"], "{:+.4f}"), None),
               ("Tracker", "기간 (날)", lambda o: str(o["days"]), None),
               ("Tracker", "정점 몫 (가장 큰 날 댓글 ÷ 전체)", lambda o: P(o["peak_share"], "{:.0%}"), None),
               ("Tracker", "살아 있는 날 (정점의 25% 이상)", lambda o: str(o["alive_days"]), None),
               ("복잡도", "논점 수 (쟁점 잎)", lambda o: str(o["n_issues"]), None),
               ("복잡도", "문제 중첩도 (첫 두 쟁점 유사도 차 < 0.05)", lambda o: P(o["overlap"], "{:.0%}"), None),
               ("복잡도", "구조 (Rao-Stirling, 쟁점 몫 × 쟁점 거리)", lambda o: P(o["rao_stirling"]), None)]
    L = ["# Multi-View 초벌 값 (LLM 없는 하위 지표)", "", "`python pipeline/multiview_raw.py` 가 만든다. **초벌 - 식 · 문턱 (TMP) 미정, 결론에 안 씀.** 설계 = [multiview_design.md](multiview_design.md).", "",
         f"임시 값: {out['tmp']}", "", "| 지수 | 하위 지표 | " + " | ".join(order) + " | 비교군 뉴스 |", "|---|---|" + "---|" * (len(order) + 1)]
    for ax, nm, f, rk in rowsdef:
        ref = "" if rk is None else P(out["ref"].get(rk), "{:.1%}")
        L.append(f"| {ax} | {nm} | " + " | ".join(f(out["topic"][T]) for T in order) + f" | {ref} |")
    L += ["", "섹션 구성 (기사 수):", ""] + [f"- {T}: " + " · ".join(f"{s} {n}" for s, n in sorted(out["topic"][T]["sections"].items(), key=lambda x: -x[1])) for T in order]
    L += ["", "주의: 가린 ID 는 앞 4 자 - 계정 수는 하한, 지속성 · 집중도는 합쳐짐만큼 위로 기욺 · 큰 기사는 댓글 일부만 받음 · 비교군은 무작위 기사 표본이라 계정 · 쟁점 · 시간 지표는 견주지 않음 · 기간이 주제마다 달라 Tracker · 지속성은 기간에 기댐 · **섹션은 sid 가 없는 기사를 임베딩 최근접으로 붙임 - 지방선거 sid 로 잰 정확도 0.56 (ref_sections_report), 북한 IT/과학 608 같은 값은 믿기 어려움** · 지방선거는 쟁점 유사도 (gs) 를 굽지 않아 중첩도 없음"]
    open("docs/multiview_raw_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
