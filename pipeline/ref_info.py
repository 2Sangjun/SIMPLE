# -*- coding: utf-8 -*-
"""
아무 뉴스 (기준 말뭉치) 요약 -> {SPLIT}/refinfo.json - 화면 '아무 뉴스' 창이 읽는다 (11/12 개발자 '아무 뉴스의 규모와 수집을 투명하게 확인할 수 있도록 UI 상에서')

    무엇을 모았나 (ref_corpus.py 틀 · 얼린 날 · 해시), 몇 건이 어디서 빠졌나 (뽑음 → 본문 → 댓글), 섹션 · 달마다 몇 건,
    지수마다 기준 말뭉치의 어느 부분을 쓰나 (ref_scale.py · ref_null.py), 반 표본 흔들림. 새 값을 재지 않고 있는 파일을 센다.

    python pipeline/ref_info.py            (REF_DIR 기본 cache/ref/v2 · SPREAD 는 serve.py 와 같음)
"""
import collections, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, os.getenv("REF_DIR", "cache/ref/v2"))
SPLIT = os.path.join(ROOT, os.getenv("SPREAD", "cache/spread_demo_1103"))
J = lambda p: [json.loads(l) for l in open(os.path.join(REF, p), encoding="utf-8")]


def main():
    man = json.load(open(os.path.join(REF, "manifest.json"), encoding="utf-8"))
    sc = json.load(open(os.path.join(REF, "scale_bge.json"), encoding="utf-8"))
    nl = json.load(open(os.path.join(REF, "null.json"), encoding="utf-8"))
    A, B, C = J("articles.jsonl"), {x["u"]: x for x in J("bodies.jsonl")}, J("comments.jsonl")
    ok = [a for a in A if B.get(a["u"], {}).get("ok") and B[a["u"]].get("n_chars", 0) >= man["frame"]["min_body"]]
    sec = collections.Counter(a["sec"] for a in ok); sec0 = collections.Counter(a["sec"] for a in A)
    ym = collections.Counter(a["ym"] for a in ok)
    withc = sum(1 for c in C if c["comments"]); got = sum(len(c["comments"]) for c in C)
    pace = nl["pace"]; aro = nl["arousal"]
    out = {
        "version": os.path.relpath(REF, ROOT).replace(os.sep, "/"), "frozen": man.get("frozen"), "frame": man["frame"],
        "months": [min(ym), max(ym), len(ym), min(ym.values()), max(ym.values())],
        "funnel": [["뽑은 기사 (6 섹션 × 30 달 × 17)", len(A)], ["본문 " + str(man["frame"]["min_body"]) + "자 이상 (포토 · 한 줄 속보 뺌)", len(ok)],
                   ["댓글이 달린 기사", withc], ["모은 댓글", got], ["기준에 쓴 댓글 (기사마다 무작위 " + str(man["frame"]["cap"]) + " 까지)", sc["n"]["comments"]],
                   ["기준에 쓴 답글 (댓글마다 " + str(man["frame"]["rcap"]) + " 까지)", sc["n"]["replies"]]],
        "sections": [[s, sec0[s], sec[s]] for s in man["frame"]["sections"].values()],
        "use": [["키워드 거리", "1 = 기준 기사 " + f"{sc['n']['articles']:,}" + " 건이 그 주제 키워드 중심에서 떨어진 거리의 가운데값", "bge-m3 임베딩"],
                ["엇갈림", "1 = 기준 댓글 600 개 (씨앗 고정) 가 그 기사에서 떨어진 거리의 가운데값", "bge-m3 임베딩"],
                ["감정", "0 = 기준 댓글 " + f"{sum(len(v) for v in aro['arts'].values()):,}" + " 개 (기사 " + f"{len(aro['arts']):,}" + ") 각성의 평균, σ = 그 표준편차", "VAD 회귀"],
                ["파급", "아무 뉴스 반감 = 기준 기사 " + f"{len(pace):,}" + " 건 · 댓글 " + f"{sum(len(v) for v in pace.values()):,}" + " 개의 댓글 지연", "댓글 시각"],
                ["퍼짐 · 첨예 · 공감 몰림 · 편별 지지", "기준 말뭉치를 쓰지 않음 - 1 = 같은 기사 수 · 0 = 편을 무작위로 나눈 만큼 · 지니 정의 · 0 = 공감 몫 = 댓글 몫", "-"]],
        "wobble": {k: v for k, v in sc["wobble_half"].items()},
        "sha": {k: v[:12] for k, v in man.get("sha256", {}).items()},
    }
    p = os.path.join(SPLIT, "refinfo.json"); json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1); print(p)
    print(json.dumps(out, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
