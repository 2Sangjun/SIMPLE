# -*- coding: utf-8 -*-
"""정서 · 요구 측정 범주 (12/06 설계안 - 승인 전).
정서: KOTE 43 감정 라벨을 화면 · 사람 대조에 쓸 6 범주로 묶는다. 묶음은 고정값이라
      개발자 승인 (D 번호) 전에는 '초벌' 로만 쓴다. 분노는 12/05 결정대로 메인 분포에서 빼고
      비교용으로만 센다 (갈등과 겹치고 적대 판정을 못 넘음).
요구: 공개 라벨이 없어 문형 · 낱말 시드로 유형을 정한다. 낱말도 고정값이라 승인 전 '초벌'.
사람 대조 (pipeline/emotion_items.py -> /emotion) 의 선택지도 이 파일을 그대로 쓴다.
"""

# --- 정서 6 범주 (+ 분노 · 그 밖) ---
# key: 코드, name: 화면 · 문항 이름, kote: KOTE 라벨 (2명 이상 정답 기준), desc: 사람에게 주는 설명
EMO_CATS = [
    dict(key="anger", name="분노", main=False,
         kote=["화남/분노", "짜증", "불평/불만", "증오/혐오", "역겨움/징그러움", "귀찮음", "지긋지긋"],
         desc="화남 · 짜증 · 불평 · 혐오. 갈등과 겹쳐 메인 분포에서 뺀다 (비교용)."),
    dict(key="cynic", name="냉소/경멸", main=True,
         kote=["한심함", "어이없음", "우쭐댐/무시함"],
         desc="한심하다 · 어이없다 · 무시한다 · 비꼰다."),
    dict(key="worry", name="불안/걱정", main=True,
         kote=["불안/걱정", "공포/무서움"],
         desc="걱정된다 · 무섭다 · 불안하다."),
    dict(key="letdown", name="실망/허탈", main=True,
         kote=["안타까움/실망", "절망", "슬픔", "서러움", "힘듦/지침", "패배/자기혐오", "불쌍함/연민"],
         desc="안타깝다 · 실망 · 허탈 · 지친다 · 슬프다."),
    dict(key="distrust", name="의심/불신", main=True,
         kote=["의심/불신"],
         desc="믿을 수 없다 · 의심스럽다 · 속임수다."),
    dict(key="support", name="응원/기대", main=True,
         kote=["기대감", "환영/호의", "아껴주는", "고마움", "존경", "뿌듯함", "안심/신뢰", "감동/감탄", "신기함/관심"],
         desc="기대된다 · 응원한다 · 고맙다 · 신뢰한다 · 감동했다."),
]
EMO_ETC = dict(key="etc", name="그 밖",
               kote=["기쁨", "행복", "즐거움/신남", "흐뭇함(귀여움/예쁨)", "재미없음", "편안/쾌적", "비장함", "깨달음",
                     "놀람", "경악", "당황/난처", "부끄러움", "부담/안_내킴", "죄책감"],
               desc="위 여섯 범주 어디에도 뚜렷하지 않거나, 감정 없이 사실만 말한다.")
EMO_ALL = EMO_CATS + [EMO_ETC]
LAB2CAT = {l: c["key"] for c in EMO_ALL for l in c["kote"]}
CAT2NAME = {c["key"]: c["name"] for c in EMO_ALL}
MAIN_CATS = [c["key"] for c in EMO_CATS if c["main"]]
ANGER_CATS = [c["key"] for c in EMO_CATS if not c["main"]]


def cat_of_label(l):
    return LAB2CAT.get(l, "etc")


def cat_scores(labels, probs):
    """라벨 확률 -> 범주 확률 (범주 안 최대 라벨 확률). labels = 모델 labs 순서."""
    out = {c["key"]: 0.0 for c in EMO_ALL}
    for l, p in zip(labels, probs):
        k = cat_of_label(l)
        if p > out[k]: out[k] = float(p)
    return out


# --- 요구 7 유형 ---
# words: 낱말 시드 (고정값 - 승인 필요), cues: 요구 문형 (낱말과 함께 있어야 센다). pri: 여러 유형이 걸릴 때 대표 순서.
DEMAND_TYPES = [
    dict(key="probe", name="규명·특검", pri=0,
         words=["규명", "진상", "특검", "특별검사", "감사", "조사", "수사", "위원회", "진실"],
         desc="진상을 밝혀라 · 특검하라 · 조사하라."),
    dict(key="punish", name="처벌·구속", pri=1,
         words=["처벌", "구속", "감옥", "감금", "처단", "응징", "법적 책임", "형사", "기소", "징역", "벌하", "형벌"],
         desc="처벌하라 · 구속하라 · 책임을 물어라."),
    dict(key="resign", name="사퇴·파면", pri=2,
         words=["사퇴", "물러나", "물러나라", "경질", "해임", "파면", "탄핵", "자진사퇴", "내려와", "징계", "정당해산"],
         desc="사퇴하라 · 물러나라 · 파면하라."),
    dict(key="revote", name="재투표·무효", pri=3,
         words=["재투표", "재선거", "무효", "재검표", "다시 투표", "투표 취소", "선거 무효"],
         desc="다시 투표하자 · 선거를 무효로 하라."),
    dict(key="policy", name="대책·개선", pri=4,
         words=["대책", "마련", "개선", "도입", "폐지", "개혁", "보완", "지원", "예산", "법안", "시행", "강화", "방지", "해결"],
         desc="대책을 내라 · 제도를 고쳐라 · 도입하라."),
    dict(key="explain", name="해명·사과", pri=5,
         words=["해명", "사과", "공개", "설명", "소명", "인정", "반성", "밝혀"],
         desc="해명하라 · 사과하라 · 밝혀라."),
    dict(key="disengage", name="체념·무관심", pri=6,
         words=["관심 없", "관심없", "무관심", "알 바 없", "안 볼래", "안 본다", "안본다", "지겹", "포기했", "안 할래"],
         desc="관심 없다 · 됐다 · 포기했다 (요구가 아니라 체념)."),
]
DEMAND_NONE = dict(key="none", name="요구 없음", desc="요구 · 체념 어느 쪽도 아니다 (비판 · 감정 · 사실 전달만).")
DEMAND_ALL = DEMAND_TYPES + [DEMAND_NONE]

# 요구 문형 - 유형 낱말과 같은 문장 안에 있어야 '요구' 로 센다. 과거 · 서술 ('사퇴했다') 는 빼려는 장치.
DEMAND_CUES = [
    "해야", "해야지", "해야만", "하라", "해라", "하자", "합시다", "하십시오", "하세요", "해 주", "해주",
    "바란", "원한다", "원합니다", "요구하", "요구해", "요구한다", "촉구", "좋겠", "으면 좋", "는 게 맞", "는 것이 맞", "는 게 옳",
    "할 것", "할것", "시켜", "시키", "내놔", "내놓", "밝혀", "공개해", "인정해", "반성해", "사과해", "해명해",
    "하지 마", "하지마", "말아라", "말라", "그만해", "그만 하", "멈춰", "중단해",
]


def demand_label(key):
    for d in DEMAND_ALL:
        if d["key"] == key: return d["name"]
    return key
