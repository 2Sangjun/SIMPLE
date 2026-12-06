# 어댑터: 내 수집기를 입력 계약에 연결하기

이 레포는 수집기를 싣지 않는다. 분석은 `docs/data_schema.md` 의 파일 형식만 요구한다.

## 순서
1. `adapters/template.py` 를 복사해 `to_contract()` 안에서 내 자료를 계약 꼴로 바꿔 쓴다.
2. 한 주제 = 폴더 하나에 `search.json` · `bodies.jsonl` (+ `full_comments.jsonl` · `full_replies.jsonl`) 로 저장.
3. `python pipeline/validate_input.py <폴더>` 가 오류 0 이 될 때까지 고친다.
4. 처음 써 보기: `python examples/make_synthetic.py` 로 가짜 자료를 만들어 검사기를 돌려 본다.

## 자료별 도는 범위
`docs/data_schema.md` 의 "어떤 자료로 어디까지 도는가" 표를 본다. 댓글만 있고 기사 id 가 없는 자료는 기사 거리 단계가 안 돈다.
