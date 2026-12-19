# -*- coding: utf-8 -*-
"""
측정 등록부 (D59, 11/19 개발자 '어떤 기준으로 사회적 측면을 보여줄지 선정하고 어떻게 정량적으로 분석할지 확실하게 하는 프로세스').
화면 · 발표에 나오는 사회적 측면은 여기 카드가 있어야만 존재한다. 검증은 pipeline/validate.py 가 카드마다 같은 묶음으로 돌리고,
결과 등급 (확정 · 견주기만 · 탐색 · 숨김) 이 화면 배지와 허용 문장을 정한다.

틀: 배경 개념 → 체계화된 개념 (정의 한 문장) → 지표 (계산식) → 점수 (Adcock & Collier 2001, APSR - 초록 확인)
검증 묶음: 신뢰도 + 내용 · 수렴 · 변별 · 예측 · 가설 · 결과 타당도 (Jacobs & Wallach 2021, FAccT - 본문 확인. 순서는 정하지 않고 정도의 문제로 따짐)
  + 우리가 더한 것: 시간 신호 (움직임 검정) · 강건성 (미리 적은 대안 값) · 사람 대조 (LLM 판정이 들어가는 측정)

카드 칸
  id · axis (사회적 축) · name · level (쟁점 · 주제 · 관계) · kind (score = 쟁점마다 값 / topic = 주제마다 값 / test = 관계 검정)
  concept: 정의 한 문장 (체계화된 개념) · not: 무엇이 아닌가 (변별)
  source: (인용, 확인 정도 = 본문 · 초록 · 기억) - '기억' 이면 탐색 등급 위로 못 감
  formula · params: 손 값과 D 번호
  llm: LLM 판정이 들어가나 · human: 사람 대조 기록 열쇠 (HUMAN) - 주제마다 대조한 쟁점과 κ
  time: 시간 따라 움직이는 화면이 있나 - 있으면 그 검정 열쇠 (axes.json time 의 p)
  robust: 미리 적은 강건성 대안 (D59 - 결과를 보기 전에 고정)
  cell: 틀 (D60) 의 칸 = (관계, 내용) · reads: 이 측정이 주는 시간 읽기 (수준 · 변화 · 선후 · 모양)
  convergent: 같은 축의 짝 측정과 기대 부호 (보고만) · same_as: 구조상 같은 양 (변별 검사에서 빼고 보고에 따로 적음 - 쟁점 의제 괴리 = 독자 인기 ÷ 주제 평균) · say: 등급마다 화면 · 발표가 할 수 있는 말
"""

MEASURES = [
    dict(id="att_media", axis="주목도", name="언론 현저성", level="쟁점", kind="score",
         concept="주제 안에서 언론이 이 쟁점에 기사를 쓴 몫", not_="사람들의 관심 (독자 인기) 과 다름",
         source=("Nagornyy & Koltsova 2017", "본문"), formula="log(쟁점 기사 수 ÷ 주제 기사 수)", params="손 값 없음",
         llm=False, human="해당 없음", time="move", robust=[], convergent=("att_public", "+"),
         say={"확정": "언론이 이 쟁점을 주제 기사의 x% 로 다룸", "견주기만": "기간 전체로 견줌"}),
    dict(id="att_public", axis="주목도", name="독자 인기", level="쟁점", kind="score",
         concept="이 쟁점 기사 하나에 사람들이 단 댓글 수", not_="언론이 얼마나 다뤘나 (현저성) 와 다름",
         source=("Nagornyy & Koltsova 2017", "본문"), formula="log(1 + 쟁점 댓글 수 ÷ 쟁점 기사 수)", params="손 값 없음",
         llm=False, human="해당 없음", time="move", robust=[], convergent=("att_media", "+"),
         say={"확정": "기사당 댓글이 주제 평균의 x 배", "견주기만": "기간 전체로 견줌"}),
    dict(id="div_issue", axis="의제 괴리", name="쟁점 의제 괴리", level="쟁점", kind="score",
         concept="사람들 관심 몫이 언론이 다룬 몫보다 크거나 작은 정도", not_="쟁점 크기가 아님",
         source=("Pinto 외 2019 (주제 층 식을 쟁점 하나의 몫 비로)", "본문"), formula="log(댓글 몫 ÷ 기사 몫)", params="평면 시간창 ±12시간 · 기사 3 (D57)",
         llm=False, human="해당 없음", time="move", robust=[{"half": 24}, {"mina": 5}], convergent=None, same_as="att_public",
         say={"확정": "지금 언론 몫의 x 배만큼 사람들이 몰림", "탐색": "독자 인기와 구조상 같은 양 - 주목도 평면의 대각선 거리로만 읽음"}),
    dict(id="div_topic", axis="의제 괴리", name="주제 의제 괴리 (JSD) · 다양성", level="주제", kind="topic",
         concept="주제 안에서 언론 의제 (쟁점별 기사 몫) 와 공중 의제 (댓글 몫) 의 거리", not_="쟁점 하나의 괴리가 아님",
         source=("Pinto 외 2019", "본문"), formula="젠슨-섀넌 거리 (밑 2) · 정규화 엔트로피", params="공중 관심 = 댓글 수 (검색 대신)",
         llm=False, human="해당 없음", time="jsd", robust=[{"half": 24}], convergent=None,
         say={"탐색": "주제끼리 견줌 (주제 4 개라 신뢰도는 못 잼)"}),
    dict(id="dur_life", axis="지속 ↔ 폭발", name="수명", level="쟁점", kind="score",
         concept="쟁점 기사가 나온 기간의 길이", not_="한 번에 얼마나 몰렸나 (정점 몫) 와 다름",
         source=("Figueras 외 2022", "본문"), formula="log(기사가 나온 12시간 칸 수)", params="칸 12시간 (D57, 원 논문 하루)",
         llm=False, human="해당 없음", time=None, robust=[{"bin": 24}], convergent=("dur_peak", "-"),
         say={"확정": "기사가 x 일에 걸쳐 나옴"}),
    dict(id="dur_peak", axis="지속 ↔ 폭발", name="정점 몫", level="쟁점", kind="score",
         concept="정점 앞뒤 창의 댓글 중 정점 한 칸의 몫 - 한순간 솟고 끝나는 정도", not_="쟁점 크기가 아님",
         source=("Lehmann 외 2012", "본문"), formula="정점 칸 댓글 ÷ 정점 ±창 칸 댓글을 칸 {12, 24 시간} × 창 {±5, ±7 칸} 네 설정으로 재서 평균 (D64 - 하나를 고르는 대신 미리 적은 설정의 평균, Simonsohn 외 2020 specification curve · Steegen 외 2016 multiverse)",
         params="설정 넷 (D64, 원 논문 = 하루 · ±7일 이 그 안에 있음) · 화면 곡선은 칸 12시간 · ±7 칸 한 설정",
         llm=False, human="해당 없음", time=None, robust=[{"bin": 6, "win": 14}, {"bin": 48, "win": 3}], convergent=("dur_life", "-"),
         say={"확정": "정점 반나절에 앞뒤 3.5일 댓글의 x% 가 몰림"}),
    dict(id="con", axis="논쟁성", name="대립", level="쟁점", kind="score",
         concept="무작위로 고른 두 댓글이 다른 편일 확률 - 의견이 두 편으로 맞서는 정도", not_="중요도 (크기) 를 곱하지 않음 - 곱은 크기를 다시 잼",
         source=("Jang 외 2017 (contention)", "초록"), formula="4p(1−p), p = 편 가 몫 (편 판정 댓글 30 이상)", params="판정 30 (D57) · 시간창 ±12시간 (D58)",
         llm=True, human="side", time="con", robust=[{"nmin": 50}, {"half": 24}], convergent=None,
         say={"탐색": "편 판정 (LLM) 을 사람과 대조하기 전 - 쟁점 사이 차이는 잡음보다 크지만 결론으로 쓰지 않음"}),
    dict(id="lead", axis="주목도", name="누가 먼저 (보도 ↔ 관심)", level="관계", kind="test",
         concept="댓글 (관심) 이 늘면 뒤이어 기사 (보도) 가 늘어나나, 그 반대인가", not_="댓글이 기사에 달리는 기계적 관계 (기사 → 댓글) 는 뜻이 약함",
         source=("Neuman 외 2014", "초록"), formula="6시간 칸 기사 수 · 댓글 수 양쪽 그레인저 F 검정, BH q < .05", params="칸 6시간 · 시차 ≤ 24시간 · 칸 16 · 기사 20 · 꼬리 하루 (D58)",
         llm=False, human="해당 없음", time=None, robust=[{"lb": 12}, {"tail": 0}, {"lmax": 2}], convergent=None,
         say={"확정": "관심이 보도를 이끈 쟁점", "탐색": "탐색 결과 - 설정을 바꾸면 쟁점이 바뀜"}),
]
MEASURES.append(dict(id="vis_skew", axis="보이는 여론", name="보이는 여론 쏠림", level="쟁점", kind="score",
    concept="공감이 많아 위에 보이는 댓글에서 다수 편이 실제 (판정 댓글 전체) 보다 얼마나 더 커 보이나", not_="다수 편이 얼마나 많나 (대립) 와 다름 - 보이는 것과 실제의 차이",
    source=("Lee, Jang & Chung 2020 (보이는 댓글이 여론 인식을 바꿈) · Zhou & Herring 2023 · Böwing & Gildersleve 2024 (위 10 개와 전체 비교)", "본문"),
    formula="기사마다 공감 위 10 개 중 다수 편 몫 − 판정 댓글 전체 중 다수 편 몫 (기사 무게)", params="위 10 개 (선행 연구의 첫 화면) · 위 판정 30 이상",
    llm=True, human="side", time=None, robust=[{"k": 5}, {"k": 20}], convergent=None,
    say={"확정": "보이는 댓글에서 다수 편이 실제보다 x%p 더 커 보임", "탐색": "편 판정 (LLM) 사람 대조 전 - 방향만 참고"}))
MEASURES.append(dict(id="talk", axis="대화", name="대화 (답글 받는 댓글)", level="쟁점", kind="score",
    concept="댓글이 혼잣말로 끝나지 않고 답글을 부르는 정도 - 표본 댓글 중 답글을 받은 몫", not_="댓글이 얼마나 많나 (독자 인기) 와 다름 - 댓글 하나가 대화를 여나",
    source=("Ziegele, Breiner & Quiring 2014 (답글을 부르는 댓글 = 상호작용성)", "초록"),
    formula="기사 무게 (실제 댓글 ÷ 표본) 로 답글 ≥ 1 인 표본 댓글 몫", params="손 값 없음 (표본 판정 30 이상 쟁점)",
    llm=False, human="해당 없음", time=None, robust=[{"stat": "rate"}, {"mn": 5}], convergent=None,
    say={"확정": "댓글 x% 가 답글을 받음", "탐색": "수집한 답글만 셈 · 표본에 공감순 댓글이 섞여 수준은 위로 기욺 - 쟁점끼리 견주기만"}))

MEASURES.append(dict(id="conc", axis="공감 집중", name="공감 집중", level="쟁점", kind="score",
    concept="기사 하나의 댓글 공감이 소수 댓글에 몰리는 정도", not_="댓글이 얼마나 많나 (독자 인기) 와 다름 - 반응 안의 불평등",
    source=("참여 불평등 - 지니 계수 (선행 식 확인 전)", "기억"), formula="기사마다 표본 댓글 공감의 지니, 쟁점 = 기사 댓글 수 무게 평균", params="기사 표본 10 이상",
    llm=False, human="해당 없음", time=None, robust=[{"mn": 30}], convergent=None,
    say={"확정": "공감 지니 x", "탐색": "출처 확인 전 · 표본에 공감순 댓글이 섞여 위쪽 꼬리가 더 들어옴"}))
MEASURES.append(dict(id="vis_emo", axis="보이는 여론", name="보이는 댓글의 적대", level="쟁점", kind="score",
    concept="공감이 많아 위에 보이는 댓글이 표본 전체보다 얼마나 더 (덜) 적대적인가", not_="댓글 전체가 얼마나 적대적인가와 다름 - 보이는 것과 실제의 차이",
    source=("Zhou & Herring 2023 ('best' 정렬 위쪽이 덜 부정적)", "본문"),
    formula="기사마다 공감 위 10 개 평균 적대 − 표본 평균 적대 (기사 무게), 적대 = D50 모델 1 − clean", params="위 10 개 · 위 점수 30 이상 (D50 모델 세 묶음 정확도 .841)",
    llm=False, human="해당 없음", time=None, robust=[{"k": 5}, {"k": 20}], convergent=None,
    say={"확정": "보이는 댓글이 표본보다 적대 점수 x 만큼 높음 (낮음)", "탐색": "방향만 참고"}))
MEASURES.append(dict(id="aff", axis="정서 양극화", name="정서 양극화 (상대 편에게 더 적대적인가)", level="주제", kind="topic",
    concept="답글이 상대 편 댓글에 달릴 때 같은 편 댓글에 달릴 때보다 더 적대적인 정도", not_="의견이 얼마나 갈리나 (대립) 와 다름 - 갈린 뒤 서로를 어떻게 대하나",
    source=("Falkenberg 외 2023 (계산법, 본문) · Yarchi 외 2021 (세 갈래 양극화, 초록)", "본문"),
    formula="D = median(Q_상대) − median(Q_같은), Q = 주제 안 답글 적대 분위 · 맨-휘트니 · 다시 뽑기 1,000. D64 시도 (11/20): 쟁점 값 (axes.json aff.issues) 은 쟁점 27 개 R −0.28 (쟁점 사이 분산 .014 < 평균 SE² .018) - 쟁점끼리 구분이 안 됨 = 쟁점마다 비슷한 값 (가운데값 +.064, 19/27 양수). 신뢰도 (쟁점 구분) 는 '0 보다 큰가' 를 묻는 이 측정의 잣대가 아니라서 주제 값으로 되돌림",
    params="편 = 답글 · 부모 LLM 편 판정 (D41) · 적대 = D50 · 대안 = 반박 vs 지지",
    llm=True, human="side", time=None, robust=[], convergent=None,
    say={"탐색": "주제 넷뿐 · 편 판정 사람 대조 전 - 방향만 참고"}))

MEASURES.append(dict(id="art_gap", axis="의미 엇갈림", name="엇갈림 (댓글이 기사 이야기에서 떨어짐)", level="쟁점", kind="score",
    concept="댓글이 기사 글의 내용에서 얼마나 떨어진 이야기를 하나 - 1 = 아무 댓글만큼", not_="어느 쟁점에 몰렸나 (의제 괴리) 와 다름 - 같은 쟁점 안에서 다른 측면을 말하나",
    source=("D23 엇갈림 (우리 지표, 댓글-기사 임베딩 거리 - 선행 식 확인 전)", "기억"), formula="기사마다 rm (base.json), 쟁점 = 기사 댓글 수 무게 평균", params="D23 기준 말뭉치 · 대안 = 기사마다 같은 무게",
    llm=False, human="해당 없음", time=None, robust=[{"eq": 1}], convergent=None,
    say={"확정": "댓글이 기사에서 아무 댓글의 x 만큼 떨어짐", "탐색": "선행 식 확인 전 - 쟁점끼리 견주기만"}))
MEASURES.append(dict(id="cm_div", axis="이야기 다양성", name="이야기 다양성", level="쟁점", kind="score",
    concept="한 쟁점의 댓글들이 서로 얼마나 다른 이야기를 하나 (주제 안에서 흩어진 정도)", not_="기사와의 거리 (엇갈림) 와 다름 - 댓글끼리의 거리",
    source=("임베딩 평균 쌍 거리 (선행 식 확인 전)", "기억"), formula="표본 댓글 bge 임베딩 (주제 평균으로 가운데 맞춤) 의 무게 평균 쌍 코사인 거리", params="기사 표본 5 이상 · 대안 20 이상",
    llm=False, human="해당 없음", time=None, robust=[{"mn": 20}], convergent=None,
    say={"확정": "댓글끼리 평균 거리 x", "탐색": "선행 식 확인 전 - 쟁점끼리 견주기만"}))
MEASURES.append(dict(id="top_share", axis="공감 집중", name="공감 독점 (위 10 개 몫)", level="쟁점", kind="score",
    concept="공감순 위 10 개 댓글이 기사 공감에서 가져간 몫 - 보이는 몇 댓글이 반응을 독점하나", not_="편이 쏠렸나 (보이는 여론 쏠림) 와 다름",
    source=("Böwing & Gildersleve 2024 (첫 10 개 대 전체)", "본문"), formula="기사마다 공감 위 10 개 공감 ÷ 표본 공감 합, 쟁점 = 기사 댓글 수 무게 평균", params="위 10 개 · 기사 표본 20 이상",
    llm=False, human="해당 없음", time=None, robust=[{"k": 5}, {"k": 20}], convergent=None, same_as="conc",
    say={"확정": "위 10 개가 공감의 x% 를 가져감", "탐색": "공감 집중과 구조상 거의 같은 양"}))

# ---------- 틀 (D60, 11/19 - docs/framework.md) ----------
# 세 관계 × 다섯 내용 = 칸 15 · 칸마다 시간 읽기 넷. 측정 카드는 cell · reads 로 칸에 놓이고, validate.py 가 칸마다 등급을 칠함.
RELS = [("art_cm", "기사 ↔ 댓글", "미디어 의제와 댓글 반응의 일치 · 불일치"),
        ("cm_cm", "댓글 ↔ 댓글", "댓글끼리의 분화 · 양극화 · 상호작용"),
        ("vis_all", "노출 댓글 ↔ 전체 댓글", "공감순 노출이 만드는 지각된 여론 분위기")]
CONTENTS = [("attn", "현저성 · 관심"), ("mean", "내용 · 프레임"), ("pos", "입장"), ("emo", "정서 · 유해성"), ("inter", "상호작용")]
READS = [("level", "수준", "기간 전체 값"), ("change", "변화", "움직임이 잡음보다 큰가"), ("order", "선후", "누가 먼저 움직이나"), ("shape", "모양", "오래 가나, 터지고 끝나나")]
# 칸: 물음 · 이론 뿌리 (인용, 확인 정도) · 상태 = 측정 있음이면 카드 등급으로, 없으면 후보 (무료 · 유료) / 어려움 / 해당 없음
CELLS = {
    ("art_cm", "attn"): dict(q="언론이 많이 다룬 쟁점에 반응도 몰리나", theory=[("의제 설정 (agenda-setting) McCombs & Shaw 1972", "저자 요약"), ("공중 관심의 동학 · 역의제 설정 Neuman 외 2014", "초록"), ("이슈 관심 주기 (issue-attention cycle) Downs 1972", "기억")]),
    ("art_cm", "mean"): dict(q="댓글이 기사 내용에서 벗어나나 (같은 쟁점의 다른 측면)", theory=[("속성 의제 설정 · 프레이밍 (framing) Entman 1993", "기억"), ("기사-댓글 정렬 Alshehri 외 2021", "본문")], status="후보 · 무료", note="예전 '엇갈림' 지표를 다시 재야 함"),
    ("art_cm", "pos"): dict(q="기사가 선 편과 댓글이 선 편이 맞나", theory=[("적대적 매체 지각 (hostile media perception) Vallone, Ross & Lepper 1985", "초록")], status="후보 · 유료", note="기사 편 판정이 특검만 (예전 행위자 그래프 편, 댓글 편과 이름이 안 맞음) - 기사 입장 판정 필요 (비용 먼저). 기사 단위 (언론사 성향 축 아님)"),
    ("art_cm", "emo"): dict(q="기사 논조와 댓글 감정이 맞나", theory=[], status="어려움", note="감정 신호가 약함 (예전 실험)"),
    ("art_cm", "inter"): dict(q="댓글이 기사 · 언론을 향하나", theory=[("누구를 향하나 Reimer 외 2021", "본문")], status="후보 · 유료", note="분류 필요 - 비용 먼저"),
    ("cm_cm", "attn"): dict(q="공감이 소수 댓글에 몰리나", theory=[("관심 집중 Hagar & Shaw 2022", "초록"), ("상호작용 불평등 Pecile 외 2026", "본문")], status="후보 · 무료", note="공감 지니 (likes.py 에 있음)"),
    ("cm_cm", "mean"): dict(q="같은 기사 댓글끼리 얼마나 다른 말을 하나", theory=[("의미적 비유사성 Pellert 2025", "본문")]),
    ("cm_cm", "pos"): dict(q="반응이 두 편으로 갈리나", theory=[("입장 양극화 (positional polarization) Yarchi 외 2021", "초록"), ("논쟁성 (contention) Jang 외 2017", "초록")]),
    ("cm_cm", "emo"): dict(q="상대 편에게 더 유해한 말을 하나", theory=[("정서적 양극화 (affective polarization) Iyengar 외 2012", "초록"), ("Falkenberg 외 2023 계산법", "본문")], status="후보 · 무료", note="D50 적대 모델 로컬 실행"),
    ("cm_cm", "inter"): dict(q="댓글이 답글을 부르나 · 상대 편과 말하나", theory=[("숙의 민주주의 모델 (deliberation) Freelon 2010", "초록"), ("상호작용성 · 토론 요인 (interactivity) Ziegele 외 2014", "초록"), ("상호작용 양극화 Yarchi 외 2021", "초록")]),
    ("vis_all", "attn"): dict(q="공감이 위에 보이는 몇 댓글에 몰리나", theory=[("첫 10 개 대 전체 Böwing & Gildersleve 2024", "본문")]),
    ("vis_all", "mean"): dict(q="—", theory=[], status="해당 없음"),
    ("vis_all", "pos"): dict(q="위에 보이는 댓글에서 다수 의견이 실제보다 커 보이나", theory=[("침묵의 나선 (spiral of silence) Noelle-Neumann 1974", "초록"), ("예시화 이론 (exemplification) Zillmann 1999", "초록"), ("포털 댓글과 지각된 여론 Lee 외 2020", "본문")]),
    ("vis_all", "emo"): dict(q="위에 보이는 댓글이 덜 유해한가", theory=[("정렬과 부정성 Zhou & Herring 2023", "본문")]),
    ("vis_all", "inter"): dict(q="—", theory=[], status="해당 없음"),
}
CELL_OF = {"att_media": (("art_cm", "attn"), ["level", "change"]), "att_public": (("art_cm", "attn"), ["level", "change"]),
           "div_issue": (("art_cm", "attn"), ["level", "change"]), "div_topic": (("art_cm", "attn"), ["level", "change"]),
           "dur_life": (("art_cm", "attn"), ["shape"]), "dur_peak": (("art_cm", "attn"), ["shape"]), "lead": (("art_cm", "attn"), ["order"]),
           "con": (("cm_cm", "pos"), ["level", "change"]), "vis_skew": (("vis_all", "pos"), ["level"]), "talk": (("cm_cm", "inter"), ["level"]),
           "conc": (("cm_cm", "attn"), ["level"]), "art_gap": (("art_cm", "mean"), ["level"]), "cm_div": (("cm_cm", "mean"), ["level"]), "top_share": (("vis_all", "attn"), ["level"]), "vis_emo": (("vis_all", "emo"), ["level"]), "aff": (("cm_cm", "emo"), ["level"])}
for m in MEASURES: m["cell"], m["reads"] = CELL_OF[m["id"]]
# 새 칸의 '변화' 읽기 (11/19, D60): 기사 시각 ±12 시간 창 · 기사 단위 섞기 (axes.art_time). 시간 강건성 대안 = 창 ±24 시간 (대립과 같음)
for m in MEASURES:
    if m["id"] in ("talk", "vis_emo", "conc", "top_share", "art_gap", "cm_div"):
        m["time"] = "art"; m["time_robust"] = [{"half": 24}]; m["reads"] = m["reads"] + ["change"]
# ---------- 학계 용어 (11/19 개발자 '사회학적으로 동의가 된 타당한 용어') ----------
# 이름 = 한국 언론학 · 사회학에서 쓰는 말 (원어). 원 논문이 쓴 용어를 따름 - 원 논문이 더 강한 해석을 하지 않으면 우리도 하지 않음
# (예: Pellert 2025 는 댓글 거리를 '다양성' 이라 부르지 않음 → '의미적 비유사성'). 댓글로 잰 것은 '댓글' 을 붙여 공중 전체로 넓히지 않음.
TERMS = {
    "att_media": ("미디어 현저성", "media salience"),
    "att_public": ("댓글 관심 (공중 관심의 대리 지표)", "public attention (proxy)"),
    "div_issue": ("쟁점 의제 불일치", "agenda divergence (issue)"),
    "div_topic": ("주제 의제 불일치 (JSD) · 의제 다양성", "agenda divergence · agenda diversity"),
    "dur_life": ("이슈 수명", "issue lifespan"),
    "dur_peak": ("정점 집중도", "peak fraction"),
    "con": ("논쟁성", "contention"),
    "lead": ("의제 설정 방향 (보도 → 관심 · 역의제 설정)", "agenda-setting · reverse agenda-setting (Granger)"),
    "vis_skew": ("노출 댓글의 다수 의견 과대표상", "perceived opinion climate bias"),
    "talk": ("상호작용성 (답글 받는 댓글)", "interactivity"),
    "conc": ("공감 집중도 (지니)", "attention concentration · engagement inequality"),
    "vis_emo": ("노출 댓글의 유해성 차이", "toxicity of top-ranked comments"),
    "aff": ("정서적 양극화", "affective polarization"),
    "art_gap": ("기사-댓글 주제 이탈", "article–comment (mis)alignment · off-topic"),
    "cm_div": ("댓글 간 의미적 비유사성", "semantic dissimilarity"),
    "top_share": ("상위 노출 댓글의 공감 점유율", "top-comment share of engagement"),
}
AXES = {"주목도": "현저성 · 관심 (salience · attention)", "의제 괴리": "의제 불일치 (agenda divergence)", "지속 ↔ 폭발": "이슈 주기 (issue-attention cycle)",
        "논쟁성": "논쟁성 (contention)", "보이는 여론": "지각된 여론 분위기 (perceived opinion climate)", "대화": "상호작용성 (interactivity)",
        "공감 집중": "관심 집중 (attention concentration)", "정서 양극화": "정서적 양극화 (affective polarization)", "의미 엇갈림": "기사-댓글 정렬 (alignment)",
        "이야기 다양성": "의미적 비유사성 (semantic dissimilarity)"}
for m in MEASURES:
    m["name"], m["term"] = TERMS[m["id"]]; m["axis"] = AXES.get(m["axis"], m["axis"])
# 출처 확인 (11/19 Undermind): 본문 = PDF 를 읽음 · 초록
for mid, src in {
    "con": ("Jang, Dori-Hacohen & Allan 2017 'contention' (논쟁성 = 갈린 정도, 중요도와 따로)", "초록"),
    "conc": ("Pecile 외 2026 (상호작용 불평등 - 로그 지니, arXiv 심사 전) · Hagar & Shaw 2022 (관심 집중, 초록)", "본문"),
    "art_gap": ("Alshehri 외 2021 (기사-댓글 정렬 · 관련 없는 댓글 22 ~ 48%, 주 방법은 분류기 - 코사인 유사도는 비교 방법)", "본문"),
    "cm_div": ("Pellert 2025 (같은 기사 아래 댓글끼리 평균 코사인 거리 = 의미적 비유사성, 학회 발표문)", "본문"),
}.items():
    BY_ = {m["id"]: m for m in MEASURES}[mid]; BY_["source"] = src
_c = {m["id"]: m for m in MEASURES}
_c["conc"]["robust"] = [{"mn": 30}, {"log": 1}]; _c["conc"]["say"]["탐색"] = "표본에 공감순 댓글이 섞여 위쪽 꼬리가 더 들어옴"
_c["cm_div"].update(concept="같은 기사 아래 댓글들이 서로 얼마나 다른 말을 하나 - 기사마다 댓글 쌍 평균 코사인 거리 (Pellert 2025 식)",
    formula="기사마다 표본 댓글 bge 임베딩 쌍 평균 코사인 거리, 쟁점 = 기사 평균 (원 논문처럼 같은 무게)", params="기사 표본 5 이상 · 대안 = 기사 댓글 수 무게 · 표본 20 이상",
    robust=[{"w": 1}, {"mn": 20}], not_="다양성 · 양극화가 아님 (원 논문도 그렇게 해석하지 않음) - 글이 얼마나 다른가",
    say={"확정": "같은 기사 댓글끼리 평균 거리 x", "탐색": "글의 다름 - 의견 차이로 읽지 않음"})
_c["art_gap"]["say"]["탐색"] = "임베딩 거리라 원 논문의 분류와 다름 - 쟁점끼리 견주기만"
BY = {m["id"]: m for m in MEASURES}

# ---------- 직접 센 값 카드 (12/10) - validate.py 등급을 거치지 않음 (MEASURES 밖) ----------
# 반응 크기 = 이슈의 독자 행동 수. 표본 추정이 아니라 수집한 값을 더한 것이라 신뢰도 · 변별 · 강건성 검사 대상이 아님.
# 등급 대신 한계를 카드에 적음. validate 에 넣으면 독자 인기 (att_public) 와 ρ≈.96 으로 겹쳐 '다른 축과 겹침' 이 나올 것 (사용자 결정 12/10: 카드만).
DIRECT = [dict(id="rx_size", axis="반응 크기", name="반응 크기 (독자 행동 수)", level="쟁점", kind="direct",
    concept="이슈 하나에 독자가 한 행동의 총량 - 댓글 + 공감 + 비공감", not_="댓글당 평균 반응 (지도 점 크기) 이 아님 - 규모이지 밀도가 아님",
    source=("선행 식 없음 - 수집한 독자 행동을 더한 값 (12/10 Undermind 확인: Ziegele 외 2014 는 답글을 부르는 요인 = 상호작용성 연구라 talk 카드 근거이고 반응 규모의 근거는 아님)", "기억"),
    formula="이슈 지도 표본 댓글 수 + 그 댓글의 공감 수 합 + 비공감 수 합 (multiview_ui.html rxTot)",
    params="손 값 없음. 댓글 12,000개 상한에 걸린 이슈 3개 (사전투표 · 부캉이 · 특검 재판) 는 하한값 ('+' 표시). 공감 · 비공감은 수집 시점 누적",
    llm=False, human="해당 없음", time="move", robust=[], convergent=None,
    grade="등급 없음 (직접 센 값 - 검사 대상 아님)",
    say={"확정": "독자 행동 x 건 (댓글 + 공감 + 비공감)", "한계": "상한 이슈는 하한값 · 순위는 댓글 수와 ρ .96 (규모 지표)"})]

# ---------- 이론 틀 (D62 · D63) - 등록은 pipeline/theories.py (고전 넷 + 사용자 이론, 가설 포함) ----------
from theories import THEORY, THEORY_LOOSE
for t in THEORY:
    for c in t["concepts"]:
        for mid in c["measures"]: BY[mid]["theory"] = (t["id"], c["id"])
assert all("theory" in m or m["id"] in THEORY_LOOSE for m in MEASURES), [m["id"] for m in MEASURES if "theory" not in m and m["id"] not in THEORY_LOOSE]

# 사람 대조 기록 (카드의 human 열쇠). 편 판정 = cm_side_all (luna + 명제 지시) 과 사람 정답 κ - docs/comment_discourse_research.md
# 통과 = 그 주제에 대조한 쟁점이 하나 이상이고 모두 κ ≥ GATE["kappa"] (D41 과 같은 .61 - Landis & Koch 1977 '상당한 일치' 아래끝)
HUMAN = {"side": {"특검": [{"issue": "대법관 제청거부", "kappa": 0.72}, {"issue": "공소취소 논란", "kappa": 0.24}]}}

# D59 문턱 (결과를 보기 전에 고정). 관례 값 - 신뢰도 .70 (연구용 관례), 층 2 (Wright & Masters 1982 의 층 = 잡음을 넘어 가르는 등급 수)
GATE = dict(rel=0.70, strata=2.0, time_p=0.05, robust_rho=0.80, robust_jac=0.50, discr=0.70, kappa=0.61)
TIERS = ["숨김", "탐색", "견주기만", "확정"]
