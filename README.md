<p align="center"><img src="docs/assets/logo.svg" width="160" alt="SIMPLE"></p>
<p align="center"><a href="README.en.md">English</a> · 한국어</p>

# SIMPLE

**S**ocial **I**ssue **M**ulti-view **P**rofiles of **L**ongitudinal **E**vidence

사회 이슈를 일곱 가지 관점에서 정량화된 수치로 재고, 시간에 따라 · 이슈끼리 견주는 연구 도구.

**데모**: https://2sangjun.github.io/SIMPLE/ — 네이버 뉴스 16개 이슈 (3개 기간) 의 수치 · 지도 점 · 시계열 · 낱말 비율. 댓글 원문 · 기사 제목은 싣지 않았다.

> 이 저장소는 자료도 수집기도 싣지 않는다. 입력 형식만 정해 두었으니 자료는 직접 구해 어댑터로 연결한다.

## 왜 만들었나

이슈가 사회와 사람들에게 미치는 영향을 보여 줄 정량 지표는 한정적이다. 지금 많이 쓰는 지표는 여론조사(누가 앞서나)와 보도량 · 검색량(얼마나 다뤄졌나) 정도다. 이 지표로는 이슈를 두고 사람들이 얼마나 갈렸는지, 얼마나 오래 이어졌는지, 이야기가 어디로 옮겨 갔는지, 무엇을 원했는지가 보이지 않는다. SIMPLE은 이슈를 일곱 가지 질문으로 나누고, 질문마다 정량화된 수치로 답한다.

## 일곱 관점

| 관점 | 질문 | 무엇을 재나 | 재료 |
|---|---|---|---|
| 이슈 생애 | 언제 터지고 얼마나 가나 | 기사 · 댓글 수로 정점과 식는 속도 | 메타데이터 |
| 갈등 | 반응이 얼마나 갈리나 | 이웃 댓글의 공감 · 비공감이 맞먹는 정도 | 의미 + 메타데이터 |
| 반응 크기 | 조용히 지나간 이슈인가, 큰 반응을 부른 이슈인가 | 댓글 + 공감 + 비공감 (독자 행동 수, 댓글 12,000개 상한 이슈는 하한값) | 메타데이터 |
| 다양성 | 이야기가 얼마나 섞였나 | 댓글이 뜻으로 뚜렷한 갈래 몇 개로 나뉘나 (실효 갈래 수) | 의미 |
| 화제 이동 | 이야기가 어디로 옮겨 가나 | 댓글들의 뜻 중심이 시간 따라 옮겨 간 거리 | 의미 |
| 정서 | 어떤 감정이 실렸나 | 쾌-불쾌 × 각성 4 × 4 칸의 감정 몫 (16개 이슈 평균 대비) | 글 읽기 (LLM) |
| 요구 | 무엇을 원하나 | "~해야" 같은 요구 문장이 무엇을 요구하나 (목적어 낱말) | 글 읽기 (요구 문형) |

관점끼리 점수 하나로 합치지 않는다. 의미는 임베딩(bge-m3)으로, 메타데이터는 시각 · 공감 · 비공감 · 달린 기사로, 글 읽기는 LLM과 요구 문형 낱말로 잰다.

## 수치로 답하니 볼 수 있는 것

| 범위 | 질문 | 보여 주는 모양 |
|---|---|---|
| 이슈 안 | 어떤 이야기가 어디에 모였나 | **의미 지도**: 뜻이 비슷한 댓글끼리 가까이 놓은 지도 |
| 시간 | 언제 바뀌었나 | **시계열**: 같은 지표를 시간 칸마다 다시 잰 선 |
| 이슈 밖 | 다른 이슈와 견주면 어디쯤인가 | **지표 하나**: 이슈 전체를 수치 하나로 요약하고 순위로 비교 |

## 방법

```mermaid
flowchart LR
  IN["입력<br/>기사: 제목 · 본문 · 게시 시각<br/>댓글: 본문 · 작성 시각 · 공감 · 비공감 · 달린 기사"]
  IN --> M1["의미<br/>임베딩"]
  IN --> M2["메타데이터"]
  IN --> M3["글 읽기<br/>LLM · 요구 문형"]
  M1 & M2 & M3 --> V1["의미 지도"]
  M1 & M2 & M3 --> V2["시계열"]
  M1 & M2 & M3 --> V3["지표 하나"]
  V1 & V2 & V3 --> S["SIMPLE 화면"]
```

**화면**은 한 이슈를 한 화면에 묶는다.

1. **일곱 칸**: 관점마다 수치와 순위
2. **한 지도에 겹쳐**: 관점을 켜면 지도 위에 (갈등 = 점 색, 댓글당 반응 = 점 크기, 화제 이동 = 화살표)
3. **시간 · 근거**: 시계열에서 시점을 고르면 지도도 그때로 바뀌고, 그때 댓글을 열어 본다

## 예: 지방선거 서울시장 대결

- **의미 지도**: 처음에는 무능 · 칸쿤 · 토론 근처에 모였던 댓글이, 끝 무렵에는 투표 · 선거 · 부정 · 선관위 쪽으로 옮겨 갔다.
- **시계열**: 기사는 투표 전날 가장 많았고, 댓글은 투표 다음 날 가장 많았다.
- **지표 하나**: 화제 이동이 13개 이슈 중 1위, 갈등은 16개 중 5위였다.
- **이슈 밖**: 화제 이동 2위인 출구조사 · 개표 이슈도 같은 낱말(투표 · 부정 · 선거 · 선관위)로 옮겨 갔다.

## 자료와 한계

- **개발 자료**: 네이버 뉴스, 정치 이슈 16개(3개 주제 · 3개 시기), 기사 4,379건. 지도와 시계열은 이슈마다 댓글 최대 12,000개 표본.
- **표본이 작다.** 포털 한 곳 · 정치 이슈 16개라 다른 플랫폼 · 분야 · 시기로 일반화하지 않는다.
- **댓글은 여론 전체가 아니다.** 댓글을 쓴 사람은 일부이고, 포털의 정렬 · 노출 방식에 영향을 받는다. 2026년부터 일부 포털은 정치 섹션 댓글을 최신순으로만 보여 준다.
- 값은 같은 자료 안에서 견주는 상대 값이다. 좋다 · 나쁘다를 판정하지 않는다.

## 사용 흐름

1. **준비**: `pip install -r requirements.txt`
2. **자료 연결**: [adapters/template.py](adapters/template.py)를 복사해 내 수집기 출력을 계약 형식으로 바꾼다.
3. **검증**: `python pipeline/validate_input.py <주제 폴더>` (오류 0이어야 한다)
4. **실행**: 합성 예시로 전체 흐름을 돌린다: `bash examples/run_synthetic.sh`. 실제 자료는 각 단계 파일의 docstring을 따라 돌린다.
5. **보기**: `SPLIT_DIR=cache/spread_synth python pipeline/multiview_ui.py` → http://localhost:8800. 서버 없이 보려면 [examples/demo.html](examples/demo.html).

임베딩 · LLM 단계는 `OPENROUTER_API_KEY`를 읽는다. 일부 단계는 OpenAI 호환 서버(`SIMPLE_LLM_BASE`, 키 `DASHSCOPE_API_KEY`)를 쓴다. 비용이 드는 단계는 캐시를 쓰므로 같은 입력으로 다시 돌리면 돈이 들지 않는다.

## 입력 형식

```
<주제 폴더>/
  search.json          기사 목록 (제목 · 링크 · 발행일)
  bodies.jsonl         기사 본문 + 발행 시각 (선택)
  recount.jsonl        기사별 댓글 수 (선택)
  full_comments.jsonl  기사마다 한 줄, 댓글 전부 (시각 필수)
  full_replies.jsonl   답글 (선택)
```

- 필드 정의: [docs/data_schema.md](docs/data_schema.md)
- 내 수집기 연결: [adapters/README.md](adapters/README.md) · [adapters/template.py](adapters/template.py)
- 합성 예시 만들기: `python examples/make_synthetic.py` → `examples/synthetic_topic/`

본문이 없으면 제목만으로 임베딩한다. 제목 기반 값은 결과에 표시가 붙고, 본문 기반 값과 직접 비교할 수 없다 ([pipeline/text_basis.py](pipeline/text_basis.py)).

## 폴더

| 폴더 | 무엇 |
|---|---|
| [`pipeline/`](pipeline/) | 분석 코드. 공개 흐름과 개발 기록 구분은 [pipeline/README.md](pipeline/README.md) |
| [`adapters/`](adapters/) | 내 자료를 입력 계약으로 바꾸는 틀 |
| [`examples/`](examples/) | 합성 예시 입력 생성기 |
| [`docs/`](docs/) | 입력 계약 · 설계 장부 · 방법 문서 |
| [`worker/`](worker/) | 공개 데모를 Cloudflare Workers 로 내보내는 설정 |

## 공개 데모 배포 (Cloudflare Workers)

데모는 [`worker/`](worker/) 의 Cloudflare Worker 가 `worker/public/index.html` (공개용 스냅숏) 을 정적 파일로 내보낸다. `/api/health` 는 상태 확인, `/api/data/*` 는 R2 에 올린 지표 자료 (선택, `wrangler.jsonc` 의 R2 주석 참고).

1. 스냅숏 만들기 (실제 자료가 있는 곳에서): `python pipeline/ui_snapshot.py worker/public/index.html --public`. `--public` 은 댓글 원문 · 기사 제목 · 링크를 빼고 수치 · 지도 점 · 시계열 · 낱말 비율만 남긴다. 그 자료를 공개해도 되는지 먼저 확인한다.
2. 내 컴퓨터에서 보기: `cd worker && npm install && npx wrangler dev` → http://localhost:8787
3. 배포: `npx wrangler login` 뒤 `npx wrangler deploy`. 또는 Cloudflare 대시보드의 Workers Builds 에 이 레포를 잇고 루트 폴더를 `worker` 로 두면 `main` 에 올릴 때마다 배포된다.

## 라이선스

코드는 [Apache License 2.0](LICENSE), 문서와 로고는 [CC BY 4.0](LICENSE-docs.md). 바깥 자원과 자료의 약관은 [NOTICE.md](NOTICE.md)를 본다.
