"""합성 예시 입력 생성 (가짜 글, 실제 기사 · 댓글 아님). 사용: python examples/make_synthetic.py [출력 폴더]
화면의 칸이 비지 않게 모양을 넣은 가짜 자료다. 값은 해석하지 않는다.
- 이슈 셋 (가상 정책 · 가상 요금 · 가상 시설), 이슈마다 하위 사건 셋 - 사건마다 낱말이 달라 파급력 갈래가 생긴다.
- 생애 모양: 정책 = 한꺼번에 터지고 빨리 식음, 요금 = 천천히 오르고 길게 감, 시설 = 식었다가 다시 붙음.
- 댓글: 요구 문형 ('~해야 한다', '~하라') · 사회 집단 말 ('국민', '서민', '주민') 을 섞고, 날짜에 따라 몫이 바뀐다
  (요금 = 요구가 늘어남, 시설 = 비공감 우세가 늘어남, 정책 = 반응이 식음).
계약 (docs/data_schema.md) 의 모든 파일을 만든다."""
import json, math, os, random, sys
from datetime import datetime, timedelta

out = sys.argv[1] if len(sys.argv) > 1 else "examples/synthetic_topic"
os.makedirs(out, exist_ok=True); rnd = random.Random(0)
DAYS = 21; t0 = datetime(2026, 1, 1, 9)

# 이슈 -> (사건 셋: (제목 꼴, 본문 낱말)), 생애 곡선 (날 -> 기사 수 기대값)
ISS = {
    "정책": ([("가상 정책 도입 법안 발의", "법안 발의 국회 상임위 여야 협상 개정안 시행령 공청회 의원 입법"),
              ("가상 정책 예산 심사", "예산 심사 기획재정 재원 국비 지방비 추경 세수 편성 삭감"),
              ("가상 정책 해외 사례", "해외 사례 유럽 독일 일본 비교 연구 보고서 전문가 학계 효과")],
             lambda d: 1 + 12 * math.exp(-((d - 2) ** 2) / 3)),
    "요금": ([("가상 요금 인상 발표", "요금 인상 발표 인상률 이용료 공사 적자 원가 회수 단계적"),
              ("가상 요금 서민 부담", "서민 부담 가계 물가 소비자 지출 생활비 저소득 취약계층 할인"),
              ("가상 요금 노조 파업", "노조 파업 임금 협상 단체교섭 운행 차질 출근길 대체 인력")],
             lambda d: 1 + 5 / (1 + math.exp(-(d - 9) / 2.5))),
    "시설": ([("가상 시설 건립 부지", "건립 부지 선정 착공 주민설명회 용역 설계 준공 시공사 입찰"),
              ("가상 시설 주민 반대", "주민 반대 대책위 집회 서명 환경 소음 교통 안전 우려 소송"),
              ("가상 시설 감사 착수", "감사 착수 감사원 특혜 의혹 계약 담당자 징계 수사 의뢰 고발")],
             lambda d: 1 + 8 * math.exp(-((d - 3) ** 2) / 4) + 9 * math.exp(-((d - 14) ** 2) / 3)),
}
# 댓글 조각 - 요구 (유형 낱말 + 요구 문형), 집단 말, 그냥 의견
DEM = {"정책": ["법안 대책을 제대로 마련해야 한다", "졸속 도입 말고 충분히 보완해야 한다", "정부는 해명하라"],
       "요금": ["요금 인상 대책을 마련하라", "서민 지원 예산을 강화해야 한다", "공사는 적자 원인을 공개해라", "사장은 사퇴하라"],
       "시설": ["특혜 의혹 진상 조사하라", "담당자를 처벌해야 한다", "구청장은 주민에게 사과하라", "감사 결과를 공개해야지"]}
GRP = ["국민 모두의 일이다", "서민만 힘들어진다", "청년 세대는 어쩌라는 건지", "지역 주민 생각도 해라", "우리 사회 전체 문제다", "자영업자는 버티기 힘들다"]
OPN = ["찬성합니다 필요한 일이다", "반대한다 이건 아니다", "근거가 부족해 보인다", "일단 지켜보자", "좋은 방향이라고 본다", "기사 잘 봤습니다",
       "또 이런 일이네", "어이가 없다", "걱정된다 앞으로가", "응원합니다 힘내세요", "이게 맞나 싶다", "결국 이렇게 되는구나"]


def comment(iss, frac):
    """frac = 기간 안 위치 (0 ~ 1). 이슈마다 요구 몫 · 비공감 몫이 시간에 따라 바뀐다."""
    p_dem = {"정책": 0.25, "요금": 0.10 + 0.45 * frac, "시설": 0.30}[iss]
    p_grp = {"정책": 0.15, "요금": 0.30, "시설": 0.12}[iss]
    r = rnd.random()
    text = rnd.choice(DEM[iss]) if r < p_dem else rnd.choice(GRP) if r < p_dem + p_grp else rnd.choice(OPN)
    if rnd.random() < 0.3: text += " " + rnd.choice(OPN)
    neg = {"정책": 0.35, "요금": 0.40, "시설": 0.15 + 0.55 * frac}[iss]          # 비공감이 공감보다 많을 확률
    hot = {"정책": max(0.15, 1 - frac * 1.6), "요금": 0.7, "시설": 0.8}[iss]       # 반응이 붙을 확률 (정책은 식음)
    lk = dk = 0
    if rnd.random() < hot:
        a, b = rnd.randint(1, 30), rnd.randint(0, 8)
        lk, dk = (b, a) if rnd.random() < neg else (a, b)
    return text, lk, dk


arts, bodies, recount, fc, fr = [], [], [], [], []
n = 0
for iss, (evs, life) in ISS.items():
    for d in range(DAYS):
        k = int(life(d) + rnd.random())                     # 그날 기사 수
        for _ in range(k):
            e = (min(2, d // 7) + rnd.choice([0, 0, 1])) % 3 if iss != "시설" else (0 if d < 8 else rnd.choice([1, 2]))   # 사건이 시간에 따라 옮겨 감
            title, words = evs[e]
            t = t0 + timedelta(days=d, hours=rnd.randint(0, 13), minutes=rnd.randint(0, 59))
            link = f"https://example.invalid/article/{n:04d}"; n += 1
            arts.append({"title": f"{title} {n}", "link": link, "pubDate": t.strftime("%a, %d %b %Y %H:%M:%S +0900"), "source": f"가상언론{n % 5}"})
            ws = words.split()
            bodies.append({"url": link, "body": " ".join(rnd.choice(ws) for _ in range(120)) + f". 가상 본문 {n}.", "published": t.strftime("%Y-%m-%d %H:%M:%S")})
            m = max(0, int(rnd.lognormvariate(2.2, 0.8)) - (2 if d > 15 else 0))   # 댓글 수: 기사마다 크게 다름
            cs = []
            for j in range(m):
                ct = t + timedelta(hours=rnd.expovariate(1 / 8))
                text, lk, dk = comment(iss, min(1, (ct - t0).total_seconds() / 86400 / DAYS))
                rc = rnd.randint(0, 2) if j < 3 else 0
                cs.append({"comment_no": f"{n}{j:03d}", "text": text, "date": ct.strftime("%Y-%m-%dT%H:%M:%S+0900"),
                           "likes": lk, "dislikes": dk, "reply_count": rc, "deleted": False})
                for r in range(rc):
                    rt, _, _ = comment(iss, 0.5)
                    fr.append({"u": link, "parent": cs[-1]["comment_no"], "replies": [{"comment_no": f"{n}{j:03d}{r}", "text": rt,
                               "date": (ct + timedelta(hours=1 + r)).strftime("%Y-%m-%dT%H:%M:%S+0900"), "likes": rnd.randint(0, 5), "deleted": False}]})
            fc.append({"u": link, "comments": cs}); recount.append({"url": link, "comment": len(cs), "reply": 0, "total": len(cs)})

json.dump({"articles": arts}, open(f"{out}/search.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for name, rs in (("bodies", bodies), ("recount", recount), ("full_comments", fc), ("full_replies", fr)):
    with open(f"{out}/{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"만듦: {out} - 기사 {len(arts)} · 댓글 {sum(len(x['comments']) for x in fc)} · 답글 {len(fr)}")
