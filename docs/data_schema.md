# 입력 자료 계약

공개 레포는 수집기를 싣지 않는다. 아래 형식의 파일만 있으면 어떤 경로로 구했든 분석이 돈다. 필드는 읽는 쪽 코드(`map_spread_data.py`, `export_bodies.py`, `layout.py`)와 `cache/` 샘플로 정리했고, `pipeline/validate_input.py`가 검사한다.

한 주제 = 폴더 하나 (`{d}/`). 모든 파일은 UTF-8 JSON 또는 JSON Lines (줄마다 JSON 하나). 기사의 열쇠는 `url` 하나이고 아래 모든 파일이 이것으로 이어진다.

## 1. `search.json` — 기사 목록

```json
{"articles": [{"title": "...", "link": "https://.../article/011/0004665739",
               "pubDate": "Sun, 27 Sep 2026 23:49:11 +0900", "source": "서울경제"}]}
```

| 필드 | 필수 | 뜻 |
|---|---|---|
| `title` | ✔ | 기사 제목 |
| `link` | ✔ | 기사 열쇠 (url). 이후 파일의 `url` · `u` 와 같아야 함 |
| `pubDate` | ✔ | 발행일. RFC 822 (`Sat, 27 Sep 2026 23:49:11 +0900`) 또는 `YYYY-MM-DD`. 정확한 시각은 2 의 `published` |
| `source` | 선택 | 언론사 (없으면 빈 글) |

## 2. `bodies.jsonl` — 기사 본문 (선택, D149)

없거나 본문이 빈 기사는 **제목만으로 임베딩**한다. 이때 파급력 · 복잡도 결과에 '제목 기반' 표시가 붙고 ([pipeline/text_basis.py](../pipeline/text_basis.py)), 본문 기반 값과 견줄 수 없다. 발행 시각은 이 파일의 `published`, 없으면 `search.json` 의 `pubDate`.

```json
{"url": "...", "body": "본문", "n_chars": 801, "published": "2026-09-27 23:49:11"}
```

| 필드 | 필수 | 뜻 |
|---|---|---|
| `url` | ✔ | 기사 열쇠 |
| `body` | ✔ | 본문 전문 (앞 512 토큰만 임베딩에 쓴다, D01) |
| `published` | ✔ | 발행 시각 `YYYY-MM-DD HH:MM:SS`. 없는 기사는 지도에서 빠진다 |
| `n_chars` | 선택 | 본문 글자 수 |
| `journalist` · `press` | 선택 | 안 씀 |

실패한 줄은 `{"url": ..., "error": "..."}` — `error` 있는 줄은 건너뛴다.

## 3. `recount.jsonl` — 기사별 댓글 수 (댓글 없는 기사까지 구분하려면)

```json
{"url": "...", "comment": 57, "reply": 15, "total": 72}
```
`url`, `total` 필수. `comment` · `reply` 선택. `expose` · `del_user` (노출 · 삭제 수)는 있으면 쓴다.

## 4. `full_comments.jsonl` — 기사마다 한 줄, 댓글 전부

```json
{"u": "<url>", "comments": [
  {"comment_no": "814956521090711580", "text": "...", "date": "2024-01-19T22:50:05+0900",
   "likes": 3, "dislikes": 0, "reply_count": 2, "deleted": false}]}
```

| 필드 | 필수 | 뜻 |
|---|---|---|
| `u` | ✔ | 기사 열쇠 |
| `comments[].text` | ✔ | 댓글 글 (빈 글 · `deleted` 는 건너뜀) |
| `comments[].date` | ✔ | ISO 시각 (시간 창 · 시간 기울기에 쓴다) |
| `comments[].comment_no` | ✔ | 댓글 번호 (답글의 `parent` 와 이어짐). 문자열 |
| `comments[].deleted` | 선택 (기본 false) | |
| `comments[].likes` · `dislikes` | 선택 (기본 0) | 없으면 동조 · 반대 지수가 꺼진다 |
| `comments[].reply_count` | 선택 (기본 0) | 없으면 답글 지수가 꺼진다 |
| `comments[].author_masked_id` | 선택 | 작성자를 가린 ID (앞 4자 정도). 없으면 계정 수 · 지속성 · 집중도와 반복 · 광고 표시가 꺼진다. 실명 · 원 ID 는 넣지 않는다 |
| `comments[].level` | 선택 (기본 1) | 1 = 댓글, 2 = 답글 (같은 줄에 섞어 둘 때) |
| `src` | 선택 | 출처 표식 (안 씀) |

## 5. `full_replies.jsonl` — 부모 댓글마다 한 줄

```json
{"u": "<url>", "parent": "<부모 comment_no>", "replies": [
  {"comment_no": "...", "text": "...", "date": "...", "likes": 0, "deleted": false}]}
```
`u` · `parent` · `replies[].text` · `replies[].date` 필수, 나머지는 4 와 같다. 답글이 없으면 파일이 없어도 된다 (없으면 답글 거리 rr 단계가 꺼진다).

## 6. 이슈 규칙 (선택) — 화면 ① ② ③ 의 단위

이슈 = 사건 키워드의 합집합 (D110). 기사 **제목**에 사건의 낱말이 모두 들면 그 사건 기사, 이슈 = 사건 기사들의 합집합.
파일 경로를 환경 변수 `ISSUES` 로 준다 (`pipeline/issue_keywords.py` 가 읽음). **안 주면 주제 하나 = 이슈 하나** (주제의 모든 기사).

```json
{"groups": [
  {"name": "가상 주제", "topics": ["synth"], "from": "2026-01-01", "to": "2026-01-21",
   "issues": {"가상 정책": {"정책 도입": ["정책"]},
              "가상 시설": {"시설 건립": ["시설/건립"]}}}]}
```

| 필드 | 필수 | 뜻 |
|---|---|---|
| `groups[].name` | 필수 | 묶음 이름 (화면에서 이슈 이름 앞에 앞 두 글자가 붙는다) |
| `groups[].topics` | 필수 | 이 묶음에 드는 주제 이름 (`build_base.py` 에 준 이름) |
| `groups[].from` · `to` | 선택 | 기사 시각 범위 (YYYY-MM-DD, `to` 포함). 없으면 주제의 기간 |
| `groups[].issues` | 필수 | `{이슈: {사건: [낱말, ...]}}`. 낱말은 모두 들어야 하고 (AND), 낱말 안 `/` = 또는. 빈 목록 = 모든 기사 |

한 기사가 여러 이슈에 들 수 있다. 예: [examples/issues.json](../examples/issues.json).

## 어떤 자료로 어디까지 도는가

| 가진 것 | 도는 단계 |
|---|---|
| 1 (본문 없음) + 4 | 기사 · 댓글 단계 모두, 단 기사 벡터 = 제목만 (파급력 · 복잡도에 '제목 기반' 표시) |
| 1 + 2 | 키워드 → 기사 (R), 쟁점 트리 · 부채꼴 |
| 1 + 2 + 4 | + 기사 → 댓글 (r), 댓글 시간 변화 |
| 1 + 2 + 4 + 5 | + 댓글 → 답글 (rr) |
| 댓글만 (본문 · 기사 id 없음) | 기사 거리 단계는 안 돈다. 댓글 자체 거칢 · 갈림 · 시간 기울기만 |
