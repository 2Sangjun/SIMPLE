# -*- coding: utf-8 -*-
"""정서 히트맵, LLM 판 (12/19, D164 개정안 · 승인 전): LLM 자유 서술 감정 낱말 (emotion_cb_issue.comment_rows, 댓글마다 낱말 가중 합 1) 을
KOTE 히트맵과 같은 4x4 칸 (쾌-불쾌 4: 매우 불쾌 · 불쾌 · 쾌 · 매우 쾌 × 각성 4, 중립 열 뺌) 에 손으로 놓고 이슈 감정 몫을 셈.
배치 기준 = emotion_grid.GRID 의 KOTE 라벨 자리 (예: 조롱 · 경멸 = 우쭐댐/무시함 · 불평 칸 (불쾌, 각성 3), 분노 = 화남/분노 칸 (매우 불쾌, 각성 4)).
많이 나온 낱말부터 손 배치 (가중 몫 약 97%), 나머지 · 중립 (놀람 등) 은 뺌 (빠진 몫 보고).
칸 값 = 감정 있는 댓글마다 16 칸 몫 (배치된 낱말 합 1) 의 이슈 평균. 잣대 = emotion_form_compare.py 와 같음 (반쪽 JS 거리 ÷ 무작위, 20회).
python pipeline/emotion_llm_heat.py -> cache/landscape/emotion_llm_heat.json · docs/emotion_llm_heat_report.md. LLM 호출 없음, 원문 저장 안 함."""
import os, sys, json
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
from collections import defaultdict
import numpy as np
import emotion_cb_issue as M

# (쾌-불쾌 1 = 매우 불쾌, 2 = 불쾌, 4 = 쾌, 5 = 매우 쾌; 각성 1 = 낮음 … 4 = 높음). 괄호 = 같은 칸의 KOTE 라벨
P = {
    (1, 4): "분노 적개심 분개 증오 격분 혐오 적대감 분함 격앙 분통 공포 두려움 원한 미움 극혐 격노 화남 화가 남 분개함 기겁 경악 울화통 적대 적대심 모욕감 규탄",  # 화남/분노 · 증오/혐오 · 경악 · 공포
    (1, 3): "짜증 역겨움 역겹다 역겹음 원망 반감 불쾌 불쾌함 불쾌감 스트레스 거부감 배신감 비호감 환멸 구역질 끔찍함 불호 불호감 거슬림",  # 짜증 · 역겨움
    (1, 2): "절망 억울함 좌절 암담함 비참함 암울함 애통함 통탄 부당함",  # 절망 · 서러움
    (1, 1): "슬픔 체념 무력감 자조 자책 공허함",  # 슬픔 · 패배/자기혐오
    (2, 4): "불안 걱정 우려 충격 조급함 초조 초조함 당황 위기의식 위기감 긴장 절박함 혼란 경고 경계 어질어질함",  # 당황/난처 · 불안/걱정
    (2, 3): "경멸 조롱 불신 의심 불만 냉소 비꼼 황당함 비웃음 빈정거림 어이없음 황당 무시 멸시 의아함 의구심 경시 업신여김 우쭐거림 빈정 빈정김 "
            "우습음 우습다 우습함 조소 쓴웃음 우월감 우쭐함 의기양양 도발 도발심 회의감 이해불가 기괴함 의아 반대 개무시 냉담 이상함 헷갈림",  # 불평/불만 · 의심/불신 · 어이없음 · 우쭐댐/무시함
    (2, 2): "한심함 개탄 한탄 답답함 지겨움 지긋지긋함 지긋지긋 지겹다 질림 부끄러움 창피함 수치 수치심 수치스러움 망신 후회 찜찜함 씁쓸함 식상함",  # 한심함 · 지긋지긋 · 부끄러움
    (2, 1): "실망 실망감 한숨 유감 허탈함 허탈 허탈감 무관심 아쉬움 아쉽다 안타까움 무의미함 피곤함 안쓰러움 애잔함 아깝다 아까움 애석함 막연함",  # 안타까움/실망 · 힘듦/지침 · 재미없음
    (4, 4): "기대 궁금함 희망 간절함 호기심 흥미 열의 열망 바람 평화 바람 보고 싶다 들뜸",  # 신기함/관심 · 기대감
    (4, 3): "응원 지지 자부심 호감 호의 격려 칭찬 축하 자신감 확신 다짐 동감 동의 반가움",  # 환영/호의 · 뿌듯함
    (4, 2): "애정 존경 감사 고마움 애착 그리움 뭉클함",  # 고마움 · 존경 · 아껴주는
    (4, 1): "안도 다행 신뢰",  # 안심/신뢰
    (5, 4): "통쾌함 감탄 환호 즐거움 신남 웃음 웃김 유쾌함 쾌감 장난 장난스러움 속 시원함 재미",  # 즐거움/신남 · 감동/감탄
    (5, 3): "기쁨 만족",  # 기쁨
}
MULTI = {"화가 남", "평화 바람", "보고 싶다", "속 시원함"}
COLS4 = {1: 0, 2: 1, 4: 2, 5: 3}
OUT, MD, REP = "cache/landscape/emotion_llm_heat.json", "docs/emotion_llm_heat_report.md", 20


def place():
    W = {}
    for (v, a), s in P.items():
        for m in MULTI:
            if m in s: W[m] = (a - 1) * 4 + COLS4[v]; s = s.replace(m, " ")
        for w in s.split(): W[w] = (a - 1) * 4 + COLS4[v]
    return W


def js(p, q):
    p = p / p.sum(); q = q / q.sum(); m = (p + q) / 2
    f = lambda a: np.sum(a[a > 0] * np.log2(a[a > 0] / m[a > 0]))
    return float(np.sqrt((f(p) + f(q)) / 2))


def main():
    W = place(); rows = defaultdict(list); pols = defaultdict(list); lw = defaultdict(lambda: defaultdict(float)); tot = un = 0.0; nE = defaultdict(int)
    for x, r in M.comment_rows():
        if r["none"]: continue
        nE[x["issue"]] += 1; v = np.zeros(16)
        for w, a in r["w"].items():
            tot += a
            if w in W: v[W[w]] += a; lw[x["issue"]][(W[w], w)] += a
            else: un += a
        if v.sum() == 0: continue
        rows[x["issue"]].append(v / v.sum()); pols[int(np.argmax(v)) % 4].append(r["pol"])
    ks = sorted(rows); C = {k: np.array(rows[k]) for k in ks}; allc = np.concatenate([C[k] for k in ks]); pool = allc.mean(0)
    rng = np.random.default_rng(0); res = {}
    for k in ks:
        n = len(C[k]); h = n // 2
        obs = [js(C[k][rng.permutation(n)[:h]].mean(0), pool) for _ in range(REP)]
        nul = [js(allc[rng.choice(len(allc), h, replace=False)].mean(0), pool) for _ in range(REP)]
        res[k] = (np.median(obs), np.median(nul), np.quantile(nul, .95))
    base = pool
    out = {}
    for k in ks:
        c = C[k].mean(0); lab = [[] for _ in range(16)]
        for (j, w), a in sorted(lw[k].items(), key=lambda z: -z[1]):
            if len(lab[j]) < 2: lab[j].append(w)
        out[k] = {"c": [round(float(x), 4) for x in c], "lab": lab, "n": len(C[k]), "ne": nE[k], "배수": round(float(res[k][0] / res[k][1]), 2), "갈림": bool(res[k][0] > res[k][2])}
    gl = [[] for _ in range(16)]; gw = defaultdict(float)
    for k in ks:
        for (j, w), a in lw[k].items(): gw[(j, w)] += a
    for (j, w), a in sorted(gw.items(), key=lambda z: -z[1]):
        if len(gl[j]) < 2: gl[j].append(w)
    out["_base"] = {"c": [round(float(x), 4) for x in base], "lab": gl, "빠진몫": round(un / tot, 4)}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    CN = ["매우 불쾌", "불쾌", "쾌", "매우 쾌"]
    L = ["# 정서 히트맵 LLM 판 (12/19, D164 개정안 · 승인 전)", "",
         f"`python pipeline/emotion_llm_heat.py`. LLM 감정 낱말을 KOTE 히트맵과 같은 4x4 칸에 손 배치. 배치 안 된 낱말 (중립 · 드묾) 몫 {un / tot:.1%}. 감정 댓글 {len(allc):,}개 (이슈당 {min(len(C[k]) for k in ks)}~{max(len(C[k]) for k in ks)}).", "",
         "배치 점검: 댓글의 가장 큰 칸이 놓인 열별 LLM 극성 중앙값 · 평균 = " + " · ".join(f"{CN[i]} {np.median(pols[i]):+.1f} / {np.mean(pols[i]):+.2f} ({len(pols[i])}건)" for i in range(4) if pols[i]), "",
         "잣대 = emotion_form_compare.py 와 같음 (이슈 반쪽의 JS 거리 ÷ 같은 수 무작위, 20회). **배수** = 중앙값 비, **갈림** = 무작위 95% 선 넘음.", "",
         "| 이슈 | 감정 댓글 | 배수 · 갈림 | 가장 큰 칸 | 평균보다 가장 짙은 칸 |", "|---|---|---|---|---|"]
    for k in ks:
        c = np.array(out[k]["c"]); d = c - base; j1, j2 = int(c.argmax()), int(d.argmax())
        nm = lambda j: f"{CN[j % 4]} · 각성 {j // 4 + 1}: {' · '.join(out[k]['lab'][j]) or '-'}"
        L.append(f"| {k} | {len(C[k])} | {res[k][0] / res[k][1]:.1f} · {'O' if res[k][0] > res[k][2] else '-'} | {nm(j1)} {c[j1]:.0%} | {nm(j2)} {c[j2]:.0%} (+{d[j2] * 100:.1f}%p) |")
    r = [res[k][0] / res[k][1] for k in ks]
    L += ["", f"갈리는 이슈 {sum(res[k][0] > res[k][2] for k in ks)} / {len(ks)}, 배수 중앙값 {np.median(r):.1f} (KOTE 히트맵: 16/16, 4.7 · 이슈당 댓글 최대 3000).",
          "같은 댓글 (이슈당 117~169) 로 KOTE 히트맵을 재면 5/16, 배수 1.3 (스크래치 시험 12/19) = 갈림이 적은 건 표본 크기 탓이지 LLM 배치 탓이 아님. 평균 대비 칸 차이는 LLM 판 최대 +13%p, KOTE 같은 댓글 최대 +3%p."]
    open(MD, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__": main()
