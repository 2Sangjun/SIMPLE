# -*- coding: utf-8 -*-
"""D92 보정 검사용 - CONTAM_EXCL=1 이면 오염 표시 댓글 (cache/contam/flags.json, contamination.py 가 만듦) 을 빼고, 출력 이름에 _clean 을 붙임.
   쓰는 곳: interaction.ok (D88 · D89 · D90) · arrival · voices (index_comments 줄)"""
import json, os

ON = os.getenv("CONTAM_EXCL") == "1"
SUF = "_clean" if ON else ""
_F = None


def _load():
    global _F
    if _F is None:
        x = json.load(open("cache/contam/flags.json", encoding="utf-8")) if ON else {"c": [], "rows": {}}
        _F = (set(x["c"]), {u: set(v) for u, v in x["rows"].items()})
    return _F


def drop_c(c):
    """원 댓글 dict (comment_no 있음)"""
    return ON and str(c.get("comment_no")) in _load()[0]


def drop_row(u, text80):
    """index_comments 줄 - 기사 url · 앞 80 자 (공백 하나로)"""
    return ON and text80 in _load()[1].get(u, ())
