# -*- coding: utf-8 -*-
"""
이론 등록 (D62 · D63, 11/19): 이론 → 개념 → 기사 · 댓글 지표 (측정 카드) → 가설.
  개발자 11/19 '이론적 틀이 먼저 있고, 얘가 이름이 되고, 얘를 측정하는 수단으로 기사와 댓글을 썼다'
  개발자 11/19 '일단 저 네 개의 이론으로부터 출발해보고, 나중에 사용자가 가설적 이론을 세우면 우리가 그거에 맞게 지표를 만들고 평가할 수 있도록'

고전 이론 넷 (by="고전") 과 사용자 이론 (by="사용자") 이 같은 꼴을 씀. 사용자 이론을 넣는 절차 = docs/framework.md '사용자 이론 추가'.

이론 = dict(
  id, name, term (원어), by ("고전" | "사용자"),
  refs = [출처 dict(cite, venue, doi, cites, role, level)]   role = "원전" | "리뷰" | "메타분석" | "온라인 적용"
                                                          level = 본문 · 초록 · 저자 요약 · 기억 (11/19 Undermind), cites = Undermind 피인용 (11/19)
  says (이론이 말하는 것), time (왜 시간으로 읽나),
  concepts = [dict(id, name, term, src, art (기사로), cm (댓글로), measures [측정 카드 id], gap (이론과 측정 사이 거리))],
  hyps = [가설 dict - 아래])

가설 = dict(id, says (한 줄), src (이 가설을 말한 출처), derived (True = 이론에서 우리가 끌어낸 가설, 원전이 직접 말하지 않음),
  test = 아래 꼴 하나 - pipeline/hypo.py 가 판정
    ("assoc", x, y, "+"|"-")   쟁점끼리: 측정 x 가 큰 쟁점일수록 y 도 큰가 (작은가) - 주제 안 스피어만, 영분포 = 주제 안 y 섞기
    ("sign", m, "+"|"-")       쟁점 값 (또는 주제 값) 이 0 보다 큰가 (작은가)
    ("lead", "art", "cm")      시간 선후: 기사가 먼저인 쟁점이 댓글이 먼저인 쟁점보다 많은가 (axes.json lead, 그레인저 q < .05)
    ("need", "설명")           지금 측정이 없음 → 새 측정 카드 (D59) 가 먼저
  )
"""

THEORY = [
    dict(id="A", name="의제 설정", term="agenda-setting", by="고전",
         refs=[dict(cite="McCombs & Shaw 1972, The agenda-setting function of mass media", venue="Public Opinion Quarterly 36(2)", doi="10.1086/267990", cites=None, role="원전",
                    level="저자 요약 (Undermind 의 1972 기록이 McCombs 1977 PR Review 요약글과 섞임 - 원 논문 초록 · 본문 미확인)"),
               dict(cite="McCombs, Llamas, López-Escobar & Rey 1997, Candidate images in Spanish elections: second-level agenda-setting effects", venue="Journalism & Mass Communication Quarterly", doi="10.1177/107769909707400404", cites=553, role="원전 (2 단계)", level="초록"),
               dict(cite="Neuman, Guggenheim, Jang & Bae 2014, The dynamics of public attention: agenda-setting theory meets big data", venue="Journal of Communication", doi="10.1111/jcom.12088", cites=None, role="온라인 적용", level="초록"),
               dict(cite="Luo, Burley, Moe & Sui 2019, A meta-analysis of news media's public agenda-setting effects, 1972-2015", venue="Journalism & Mass Communication Quarterly", doi="10.1177/1077699018804500", cites=97, role="메타분석", level="초록 - 연구 67 편, 평균 효과 .49")],
         says="언론이 크게 다룬 것이 공중에게도 중요해진다 - 무엇을 (1 단계 · 대상), 어떻게 (2 단계 · 속성) 생각할지",
         time="의제 설정은 처음부터 시간 과정 (보도가 먼저, 공중이 뒤따름) - 시간으로 읽는 것이 이론의 요구",
         concepts=[
        dict(id="A1", name="대상 현저성의 전이", term="object salience transfer (1st level)", src=[("McCombs & Shaw 1972", "저자 요약")],
             art="쟁점마다 기사 수 → 미디어 의제", cm="쟁점마다 댓글 수 → 공중 의제의 대리",
             measures=["att_media", "att_public", "div_issue", "div_topic"],
             gap="원 연구의 공중 의제는 설문 (가장 중요한 문제). 우리는 댓글 양 - 댓글 쓰는 사람의 관심이고, 중요하다는 판단이 아니라 반응의 양. 댓글은 기사에 달리므로 쟁점 댓글 총량은 기사 수를 따라 기계적으로 커짐 → 가설은 기사당 댓글로 봄"),
        dict(id="A2", name="전이의 방향 · 역의제 설정", term="agenda-setting vs reverse agenda-setting", src=[("Neuman 외 2014", "초록")],
             art="쟁점마다 시간별 기사 수", cm="쟁점마다 시간별 댓글 수",
             measures=["lead"], gap="Neuman 외 2014 도 소셜 미디어 양을 공중 의제로 씀 - 같은 대리. 그레인저는 선후이지 인과가 아님"),
        dict(id="A3", name="속성 현저성의 전이", term="attribute agenda-setting (2nd level)", src=[("McCombs 외 1997", "초록"), ("Entman 1993 (프레이밍)", "기억")],
             art="기사 본문 임베딩", cm="그 기사 댓글 임베딩",
             measures=["art_gap"], gap="원 연구는 속성 목록을 코딩해 순위를 견줌. 우리는 기사-댓글 의미 거리 하나 - 어느 속성이 옮겨 갔는지는 모름 (Alshehri 외 2021 도 분류기를 주 방법으로 씀)"),
        dict(id="A4", name="이슈 관심 주기", term="issue-attention cycle", src=[("Downs 1972", "기억")],
             art="쟁점 기사 수의 시간 모양", cm="-",
             measures=["dur_life", "dur_peak"], gap="Downs 는 다섯 단계를 말함. 우리는 수명 · 정점 몫이라는 모양만 - 단계 판정은 안 함"),
         ],
         hyps=[
        dict(id="A-H1", says="언론이 많이 다룬 쟁점일수록 기사당 댓글도 많다 (현저성 전이)", src="McCombs & Shaw 1972 · Luo 외 2019 메타분석", derived=False,
             test=("assoc", "att_media", "att_public", "+")),
        dict(id="A-H2", says="보도가 댓글보다 먼저 움직이는 쟁점이 그 반대보다 많다 (전이의 방향)", src="McCombs & Shaw 1972 (반대 = 역의제 설정, Neuman 외 2014)", derived=False,
             test=("lead", "art", "cm")),
        dict(id="A-H3", says="언론이 많이 다룬 쟁점일수록 댓글이 기사 내용에 가깝다 (속성 전이도 보도량을 따름)", src="McCombs 외 1997 에서 끌어냄", derived=True,
             test=("assoc", "att_media", "art_gap", "-")),
         ]),
    dict(id="B", name="여론 양극화", term="polarization (positional · affective)", by="고전",
         refs=[dict(cite="DiMaggio, Evans & Bryson 1996, Have Americans' social attitudes become more polarized?", venue="American Journal of Sociology", doi="10.1086/230995", cites=1229, role="원전 (입장 양극화 - 분산 · 두 봉우리)", level="초록"),
               dict(cite="Iyengar, Sood & Lelkes 2012, Affect, not ideology: a social identity perspective on polarization", venue="Public Opinion Quarterly", doi="10.1093/poq/nfs038", cites=2678, role="원전 (정서적 양극화)", level="초록"),
               dict(cite="Iyengar, Lelkes, Levendusky, Malhotra & Westwood 2019, The origins and consequences of affective polarization in the United States", venue="Annual Review of Political Science", doi="10.1146/annurev-polisci-051117-073034", cites=2525, role="리뷰", level="초록"),
               dict(cite="Yarchi, Baden & Kligler-Vilenchik 2020 (온라인 2020, 지면 2021), Political polarization on the digital sphere", venue="Political Communication", doi="10.1080/10584609.2020.1785067", cites=399, role="온라인 적용 (상호작용 · 입장 · 정서 세 갈래)", level="초록")],
         says="공중의 의견이 두 편으로 갈리고 (입장), 상대 편을 싫어하게 된다 (정서)",
         time="양극화는 커지고 작아지는 과정 - Yarchi 외도 16 개월 시간으로 봄",
         concepts=[
        dict(id="B1", name="입장 양극화 · 논쟁성", term="positional polarization · contention", src=[("DiMaggio 외 1996", "초록"), ("Yarchi 외 2020", "초록"), ("Jang, Dori-Hacohen & Allan 2017", "초록")],
             art="-", cm="댓글마다 편 판정 (LLM, D41)", measures=["con"],
             gap="설문의 의견 분포가 아니라 댓글의 편 분포. 편 판정이 LLM 이고 사람 대조는 특검 두 쟁점뿐"),
        dict(id="B2", name="정서적 양극화", term="affective polarization", src=[("Iyengar 외 2012", "초록")],
             art="-", cm="상대 편 · 같은 편 댓글에 단 답글의 유해성 (D50)", measures=["aff"],
             gap="원 개념은 설문의 감정 온도 · 사회적 거리. 우리는 행동 (답글 말투) 으로 잰 대리 - Falkenberg 외 2023 식"),
         ],
         hyps=[
        dict(id="B-H1", says="상대 편 댓글에 단 답글이 같은 편에 단 답글보다 더 유해하다", src="Iyengar 외 2012 · Yarchi 외 2020 (Twitter 의 집단 간 적대)", derived=False,
             test=("sign", "aff", "+")),
         ]),
    dict(id="C", name="온라인 숙의 · 토론의 질", term="online deliberation (public sphere)", by="고전",
         refs=[dict(cite="Habermas 1962/1989, The structural transformation of the public sphere", venue="책 (MIT Press 영역 1989)", doi=None, cites=2643, role="원전", level="기억"),
               dict(cite="Dahlberg 2001, The Internet and democratic discourse", venue="Information, Communication & Society", doi="10.1080/13691180110097030", cites=737, role="온라인 적용", level="초록"),
               dict(cite="Freelon 2010, Analyzing online political discussion using three models of democratic communication", venue="New Media & Society", doi="10.1177/1461444809357927", cites=192, role="온라인 적용 (측정 변수)", level="초록"),
               dict(cite="Friess & Eilders 2015, A systematic review of online deliberation research", venue="Policy & Internet", doi="10.1002/poi3.95", cites=248, role="리뷰", level="초록")],
         says="댓글란이 공론장이라면 서로 말을 주고받고, 소수 목소리에 쏠리지 않아야 한다 - 규범 이론이라 '예측' 보다 '평가 기준' 을 줌",
         time="쟁점이 무르익을수록 대화가 되는지, 쏠리는지",
         concepts=[
        dict(id="C1", name="상호작용성", term="interactivity", src=[("Ziegele, Breiner & Quiring 2014", "초록"), ("Freelon 2010", "초록")],
             art="-", cm="답글을 받은 댓글의 몫", measures=["talk"],
             gap="숙의의 한 조건 (주고받음) 만 잼 - 이유 대기 · 존중 같은 질 (Steenbergen 외 2003) 은 안 잼"),
        dict(id="C2", name="관심 집중 · 참여 불평등", term="attention concentration · interaction inequality", src=[("Hagar & Shaw 2022", "초록"), ("Pecile 외 2026 (arXiv)", "본문")],
             art="-", cm="댓글 공감의 지니 · 위 10 개 몫", measures=["conc", "top_share"],
             gap="누가 말하나가 아니라 어느 댓글이 공감을 받나. 표본에 공감순 댓글이 섞여 위쪽 꼬리가 더 들어옴"),
         ],
         hyps=[
        dict(id="C-H1", says="공감이 소수 댓글에 몰린 쟁점일수록 주고받기 (답글) 가 적다 - 몇 목소리가 토론을 대신함", src="Dahlberg 2001 · Freelon 2010 에서 끌어냄", derived=True,
             test=("assoc", "conc", "talk", "-")),
         ]),
    dict(id="D", name="침묵의 나선 · 지각된 여론 분위기", term="spiral of silence · perceived opinion climate", by="고전",
         refs=[dict(cite="Noelle-Neumann 1974, The spiral of silence: a theory of public opinion", venue="Journal of Communication 24(2)", doi="10.1111/j.1460-2466.1974.tb00367.x", cites=2189, role="원전", level="초록"),
               dict(cite="Scheufele & Moy 2000, Twenty-five years of the spiral of silence", venue="International Journal of Public Opinion Research", doi="10.1093/ijpor/12.1.3", cites=333, role="리뷰", level="초록"),
               dict(cite="Matthes, Knoll & von Sikorski 2018, The 'spiral of silence' revisited: a meta-analysis", venue="Communication Research", doi="10.1177/0093650217745429", cites=219, role="메타분석", level="초록 - 연구 66 편, r = .10, 온라인도 약하지 않음"),
               dict(cite="Zillmann 1999, Exemplification theory", venue="Media Psychology", doi=None, cites=None, role="원전 (예시화)", level="초록"),
               dict(cite="Lee & Jang 2010, What do others' reactions to news on Internet portal sites tell us?", venue="Communication Research", doi=None, cites=None, role="한국 포털 적용", level="초록")],
         says="사람들은 주변에 보이는 의견으로 여론을 짐작하고, 소수라 느끼면 입을 닫는다 - 포털에서는 위에 보이는 댓글이 그 '주변'",
         time="나선은 되먹임 - 보이는 쏠림이 커지면 다음 반응이 바뀌나",
         concepts=[
        dict(id="D1", name="노출 의견의 대표성", term="opinion climate representativeness", src=[("Lee & Jang 2010", "초록"), ("Lee, Jang & Chung 2020", "본문")],
             art="-", cm="공감순 위 10 개 댓글 대 전체 댓글의 편 몫", measures=["vis_skew"],
             gap="지각 · 침묵은 안 잼 - 사람들이 보는 자극 (노출 댓글) 이 전체와 다른가만"),
        dict(id="D2", name="노출 댓글의 정서", term="toxicity of top-ranked comments", src=[("Zhou & Herring 2023", "본문")],
             art="-", cm="위 10 개 댓글 대 전체의 유해성", measures=["vis_emo"],
             gap="같은 자극 쪽 측정. 유해성 = D50 모델"),
         ],
         hyps=[
        dict(id="D-H1", says="공감순으로 위에 보이는 댓글에서 다수 편이 전체보다 크게 보인다", src="Noelle-Neumann 1974 · Lee & Jang 2010", derived=False,
             test=("sign", "vis_skew", "+")),
        dict(id="D-H2", says="쟁점이 이어질수록 소수 편 댓글의 몫이 줄어든다 (침묵의 나선의 핵심 예측)", src="Noelle-Neumann 1974", derived=False,
             test=("need", "쟁점 안 시간에 따른 소수 편 몫의 추세 - 새 측정 카드 필요 (편 판정 사람 대조도 같이)")),
         ]),
]
# 이론 개념에 아직 묶이지 않은 측정 (부록): cm_div - Pellert 2025 는 개념 이론 없이 '글의 다름' 만 말함
THEORY_LOOSE = ["cm_div"]

# 사용자 이론 (by="사용자") 은 여기에 같은 꼴로 더함 - docs/framework.md '사용자 이론 추가'
USER_THEORY = []
THEORY = THEORY + USER_THEORY
