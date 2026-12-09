# pipeline/ 안내

모듈 140개를 공개 흐름과 개발 기록으로 나눈다. 파일은 옮기지 않았다.

- **공개 흐름**: 입력 계약([docs/data_schema.md](../docs/data_schema.md)) 자료로 도는 단계. [examples/run_synthetic.sh](../examples/run_synthetic.sh) 가 이 순서로 돌린다.
- **개발 기록**: 개발 자료(특검 · 북한 · 지방선거 등 네 주제), 기준 말뭉치, 사람 라벨, LLM 판정을 전제로 한 실험 · 검증 · 옛 화면. 남의 자료로는 그대로 돌지 않는다.

## 공개 흐름

| # | 모듈 | 하는 일 |
|---|---|---|
| 1 | [validate_input.py](validate_input.py) | 입력 계약 검사 |
| 2 | [build_base.py](build_base.py) | 계약 폴더 → 기초 파일 (map_data.json · bodies.json) + 주제 등록 |
| 3 | [embed_full_comments.py](embed_full_comments.py) | 댓글 · 답글 임베딩 |
| 4 | [map_spread_data.py](map_spread_data.py) | 퍼짐 지도 자료 — 키워드에서 기사가 얼마나 멀리 · 다양하게 번지는지, 댓글이 기사를 얼마나 따르는지 |
| 5 | [multiview_raw.py](multiview_raw.py) | LLM 없이 재는 하위 지표 초벌 값 |
| 6 | [multiview_spread_tangle.py](multiview_spread_tangle.py) | 옛 파급력 · 복잡도 (D104, 화면 보조 줄) |
| 7 | [multiview_resolution.py](multiview_resolution.py) | 네 관점 시간 해상도 (D106) |
| 8 | [issue_keywords.py](issue_keywords.py) | 이슈 = 사건 키워드의 합집합 (D110) |
| 9 | [multiview_issue.py](multiview_issue.py) | 이슈 단위 계산 (D116) |
| 10 | [multiview_issue_time.py](multiview_issue_time.py) | 이슈 단위 시간 변화 (D117) |
| 11 | [multiview_issue_trend.py](multiview_issue_trend.py) | 이슈 시간 화면 자료 (D150 · D151) |
| 12 | [multiview_issue_conflict.py](multiview_issue_conflict.py) | 갈등: 다른 기사 이웃의 공감 · 비공감 맞섬, 댓글 평균 (D162) |
| 13 | [multiview_issue_shape.py](multiview_issue_shape.py) | 다양성: 다른 기사 댓글 쌍거리 (D158) |
| 14 | [multiview_spread_drift.py](multiview_spread_drift.py) | 화제 이동: 시간 토막 중심 이동 − 귀무 평균 (D160 · D161) |
| 15 | [multiview_spread_drift_dir.py](multiview_spread_drift_dir.py) | 화제 이동 방향 낱말 (출발 · 도착) |
| 16 | [multiview_issue_topic_blocks.py](multiview_issue_topic_blocks.py) | 기사 주제 흐름 칸 |
| 17 | [demand_cloud.py](demand_cloud.py) | 요구 낱말 구름 (이슈 대 나머지 로그 승산비) |
| 18 | [multiview_conflict_map_ui_data.py](multiview_conflict_map_ui_data.py) | 의미 지도 (UMAP) · 반응 크기 · 갈등 지형 · 구획 |
| 19 | [multiview_ui_data.py](multiview_ui_data.py) | 화면 자료 합치기 → cache/landscape/multiview_ui.json |
| 20 | [ui_snapshot.py](ui_snapshot.py) | 서버 없이 여는 HTML 한 장 (댓글 원문 없음) |
| 21 | [multiview_ui.py](multiview_ui.py) | 로컬 화면 서버 → http://localhost:8800 |

정서 (LLM 판정 필요): [emotion_cb_sample.py](emotion_cb_sample.py) → [emotion_cb_llm.py](emotion_cb_llm.py) → [emotion_cb_issue.py](emotion_cb_issue.py) → [emotion_map_spread.py](emotion_map_spread.py). 관점 정의 · 계산 = [docs/multiview_formulas.md](../docs/multiview_formulas.md).

나머지 모듈은 개발 기록이다. 각 파일 맨 위 docstring에 입력 · 출력 · 실행 명령이 있다.
