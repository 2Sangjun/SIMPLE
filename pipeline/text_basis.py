"""기사 글 기준 (D149) - 본문이 있으면 '제목 + 본문 앞 512 토큰' (D01), 없으면 '제목만'.
제목만으로 낸 값은 본문으로 낸 값과 수준이 달라 (파급력 1.2 ~ 2.4 배 · 복잡도 0.9 ~ 1.6 배) 서로 견줄 수 없다.
결과 파일과 화면은 아래 LABEL 을 그대로 싣는다. 근거 = 원 레포 title_fallback_check (12/06, 네 주제 · 창 W 12 · 24 · 48)."""
import json, os

# 관점마다 제목 기반일 때 붙이는 표시. 숫자는 검증 결과 그대로 (고치면 D149 를 다시 올린다)
LABEL = {
    "파급력": "제목 기반 값 - 본문 기반과 시간 순위가 4 주제 중 3 주제만 맞음 (창 ρ .76 ~ .98, 특검 .47 ~ .65 로 기준 .70 미달). 본문 기반 값과 비교 불가",
    "복잡도": "제목 기반 값 - 본문 기반과 시간 순위가 4 주제 모두 맞음 (창 ρ .78 ~ 1.00, 기준 .70). 본문 기반 값과 비교 불가",
}
MIXED = "본문 있는 기사와 없는 기사가 섞임 - 한 주제 안에 두 기준이 섞여 값의 뜻이 흐려진다. 한쪽으로 맞추기를 권함"


def summarize(n_body, n_title):
    """기사 수 -> {basis: 본문 | 제목 | 섞임, n_body, n_title}"""
    basis = "본문" if n_title == 0 else "제목" if n_body == 0 else "섞임"
    return dict(basis=basis, n_body=n_body, n_title=n_title)


def of(T):
    """주제 -> 글 기준 요약 (build_base 가 topic.json 에 적은 것, 없으면 본문)"""
    import topics
    return topics.load().get(T, {}).get("text_basis") or summarize(1, 0)


def labels(T):
    """주제 -> {관점: 표시}. 본문 기준이면 빈 dict"""
    b = of(T)["basis"]
    if b == "본문": return {}
    out = dict(LABEL)
    if b == "섞임": out = {k: MIXED + " / " + v for k, v in out.items()}
    return out
