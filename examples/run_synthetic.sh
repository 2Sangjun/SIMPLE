#!/bin/bash
# 합성 입력으로 앞 절반 (계약 -> 퍼짐 측정) 을 모델 · API 없이 돌려 본다. 값에는 뜻이 없다 (해시 벡터) - 파이프라인이 끝까지 도는지만 본다.
# 사용 (저장소 맨 위에서): bash examples/run_synthetic.sh
# 지난 확인: 2026-12-09, 기사 120 · 댓글 1,114 · 답글 포함, 아래 끝까지 통과. 기준 말뭉치 (cache/ref/v2) 가 없으면 눈금은 자기 자료 (pipeline/baseline.py).
# 안 돈 것: multiview_coherence (창이 모자라 실패), 정서 (LLM 판정 필요).
# NRC VAD 사전이 없으면 감정 렌즈만 빼고 계속한다. 화면: python pipeline/multiview_ui.py (이슈 자료가 없어 안내만 뜸).
set -e
# 개발 자료가 있는 저장소에서는 돌리지 않는다 (cache/landscape 의 실제 결과를 합성 값으로 덮어쓴다)
if [ -d cache/ref/v2 ] || [ -d cache/e2e ]; then echo "개발 자료 (cache/ref/v2 · cache/e2e) 가 있다 - 실제 결과를 덮어쓰므로 멈춤"; exit 1; fi
export EMBED_LOCAL=hash NO_LLM=1 AUDIT=0 FILTER=0 PYTHONIOENCODING=utf-8
D=examples/synthetic_topic
python examples/make_synthetic.py $D
python pipeline/validate_input.py $D
python pipeline/build_base.py $D synth 가상            # 계약 -> map_data.json · bodies.json · cache/topics/synth
python pipeline/embed_full_comments.py synth           # 댓글 · 답글 임베딩 (해시)
# NRC VAD 한국어 사전 (cache/lexicon/vad1.zip) 은 저장소에 없다 (비상업 연구 · 교육용 라이선스). 있으면 감정 렌즈까지, 없으면 빼고 돈다
ONLY=synth SPLIT_DIR=cache/spread_synth python pipeline/map_spread_data.py
SPLIT_DIR=cache/spread_synth
export SPLIT_DIR; mkdir -p docs cache/landscape
python pipeline/multiview_raw.py                        # 참여도 · 갈등 · 관심 주기 초벌 (눈금 = 자기 자료)
python pipeline/multiview_spread_tangle.py              # 파급력 · 복잡도
python pipeline/multiview_resolution.py                 # 시간 창별 값
# 이슈 단위 (화면 ① ② ③). 이슈 규칙 = examples/issues.json (docs/data_schema.md 6절). ISSUES 를 안 주면 주제 하나 = 이슈 하나
export ISSUES=examples/issues.json
python pipeline/issue_keywords.py > /dev/null            # 이슈 = 사건 키워드의 합집합
python pipeline/multiview_issue.py                      # 이슈별 값
python pipeline/multiview_issue_time.py                 # 이슈별 시간 줄
python pipeline/multiview_issue_trend.py                # 하루 줄 · 기울기 (정서 줄은 KOTE 모델이 있을 때만)
python pipeline/multiview_issue_conflict.py             # 갈등: 다른 기사 이웃 공감 · 비공감 맞섬의 댓글 평균
SHAPE_N=500 python pipeline/multiview_issue_shape.py    # 다양성: 다른 기사 댓글 쌍거리 (표본 500, 원래 1000 - 합성 이슈가 작아서)
python pipeline/multiview_spread_drift.py 200           # 화제 이동: 시간 토막 중심 이동 - 기사 시각 섞기 귀무 (순열 200 회, 원래 1000)
python pipeline/multiview_spread_drift_dir.py           # 화제 이동 방향 낱말 (출발 · 도착)
python pipeline/multiview_issue_topic_blocks.py         # 기사 주제 흐름 칸
python pipeline/demand_cloud.py                         # 요구 낱말 구름 (이슈 대 나머지 로그 승산비)
python pipeline/multiview_conflict_map_ui_data.py       # 의미 지도 (UMAP) · 지형 · 구획 (정서 묶음은 KOTE 모델이 있을 때만)
# 정서 (emotion_cb_sample -> emotion_cb_llm -> emotion_cb_issue -> emotion_map_spread) 는 LLM 판정이 있어야 해서 여기선 안 돈다
python pipeline/multiview_ui_data.py                    # 화면 자료 합치기
python pipeline/ui_snapshot.py examples/demo.html       # 서버 없이 여는 화면 한 장 (원문 열어보기 없음)
# 화면 (서버, 원문 열어보기 포함): SPLIT_DIR=cache/spread_synth python pipeline/multiview_ui.py  -> http://localhost:8800
