# -*- coding: utf-8 -*-
"""
기사 본문을 수업 서버 임베딩용으로 내보낸다.

`crawl_bodies.py` 가 받아 둔 본문에 기사 메타(언론사·발행 시각)를 붙이고,
임베딩할 텍스트를 미리 만들어 둔다. 노트북 쪽은 이 `text` 를 글자 그대로
임베딩하고, 돌아온 npz 는 키가 곧 그 텍스트라서 url 로 되짚을 수 있다.
그래서 텍스트 조립을 양쪽에서 따로 하지 않고 여기서 한 번만 한다.

무엇을 임베딩할 것인가
----------------------
제목 + 본문을 bge-m3 토큰 512 에서 자른 앞부분을 쓴다 (D01, 2026-10-28 - 그 전에는 본문 앞 1,000자).

제목만으로는 부족하다. 15~20자에 낚시가 섞이고, 같은 사안 기사 수십 건이
글자까지 같은 제목을 쓰기도 한다(6·3 하루에 59건). 본문 전체도 맞지 않는다 —
길이가 0자에서 41,840자까지 벌어지는데, 뒤로 갈수록 관련 기사 목록·다른
후보 득표율 같은 것이 붙어 프레임과 무관해진다. 기사의 관점은 제목과 리드에
실린다는 것이 통상의 작법이므로 앞쪽을 쓴다.

짧은 기사는 걸러내지 않고 `n_chars` 로 표시만 해 둔다. 300자 미만 227건은
사진·그래픽 기사인데, 이들이 '관점 없음'으로 나오는 것 자체가 결과이기
때문이다. 사안 평균을 낼 때 뺄지는 분석 쪽에서 정한다.
"""

from __future__ import annotations

import json
import os
import re
import sys

LEAD_CHARS = 1000       # 2026-10-28 까지의 값 (글자). 지금은 LEAD_TOKENS
LEAD_TOKENS = 512       # D01 (10/28 승인): 제목 + 본문을 bge-m3 토큰 512 (특수 토큰 둘 포함) 에서 앞만 자른다
MIN_CHARS = 300          # 이보다 짧으면 사진·그래픽 기사로 본다
# 512 토큰 = BERT 계열 입력 한계라 굳은 관행 (Sun et al. 2019 - 앞 자르기 · 앞뒤 자르기 견줌). 뉴스는 앞에 요점이 온다 (lead bias,
# Grenander et al. 2019). 긴 글은 임베딩이 한데 몰린다 (length collapse, Zhou et al. ACL 2025) - bge-m3 은 8,192 까지 받지만 전문을 넣지 않는 까닭.
# 우리 자료 확인 (experiments/evidence T1 · T2 · T6): 사람이 전문을 읽고 고른 '더 벗어난 쪽' 과 R 순서가 300 ~ 1,000자 0.77 · 전문 0.23.
# 한국어 기사 512 토큰 ≈ 900자 (1,000자 = 토큰 중앙 572).
_TOK = None


def _tok():
    global _TOK
    if _TOK is None:
        from tokenizers import Tokenizer
        _TOK = Tokenizer.from_pretrained("BAAI/bge-m3")
    return _TOK


def head_tokens(text, n=LEAD_TOKENS):
    """글 -> bge-m3 토큰 앞 n 개 (특수 토큰 <s> </s> 자리 둘을 뺀다) 까지의 글자"""
    enc = _tok().encode(text, add_special_tokens=False)
    if len(enc.ids) <= n - 2: return text
    k = n - 3                                                   # 자른 글을 다시 나누면 끝 토큰이 갈라져 늘 수 있다 - 들어갈 때까지 하나씩 줄인다
    while len(_tok().encode(text[:enc.offsets[k][1]], add_special_tokens=False).ids) > n - 2: k -= 1
    return text[:enc.offsets[k][1]]


BACK_TOKENS = 64        # D26: 구절 창은 구절 앞 이만큼에서 시작한다 (구절이 놓인 문장 머리를 함께)


def compose(title, body, lead_chars=None, kws=None):
    """임베딩에 넣을 텍스트. 양쪽에서 똑같이 만들어야 하므로 여기서만 만든다.

    lead_chars 없음 = 제목 + 본문을 LEAD_TOKENS 토큰에서 자른다 (D01). 숫자를 주면 본문 앞 그 글자 수, 0 이면 본문 전문 (근거 실험용).
    kws (D26, 10/28) = 키워드가 앞 512 토큰에 없고 본문 뒤쪽에만 있으면, 앞 대신 **처음 나온 구절 둘레 512 토큰** (구절 앞 BACK_TOKENS 부터).
        문서를 조각으로 나눠 질의와 이어진 조각으로 재는 검색 관행 (Dai & Callan 2019 - 앞 조각(FirstP)만 쓰면 관련 조각이 뒤에 있는 문서를 놓친다).
        우리 T4 에서도 키워드 창이 0.70 으로 앞 600자 0.59 · 전문 0.58 보다 사람 정답과 맞았다. 키워드가 앞에 있으면 D01 그대로 (뉴스 앞 요점)
    """
    body = " ".join((body or "").split()); title = (title or "").strip()
    if lead_chars is None:
        text = head_tokens(f"{title}\n\n{body}".strip())
        if not kws: return text
        kre = re.compile("|".join(map(re.escape, kws)))
        m = kre.search(body)
        if kre.search(text) or not m: return text                # 앞에 있다 · 어디에도 없다 (측정 구멍 - article_filter 가 뺀다)
        enc = _tok().encode(body, add_special_tokens=False)
        k = next((i for i, (a, b) in enumerate(enc.offsets) if b > m.start()), 0)
        return head_tokens(f"{title}\n\n… {body[enc.offsets[max(0, k - BACK_TOKENS)][0]:]}")
    lead = body if not lead_chars else body[:lead_chars]
    return f"{(title or '').strip()}\n\n{lead}".strip()


def main(data_path, bodies_path, out_path, lead_chars=None, kws=None):
    with open(data_path, encoding="utf-8") as f:
        articles = {a["url"]: a for a in json.load(f)["articles"] if a.get("url")}

    rows = []
    missing = 0
    with open(bodies_path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in r:
                missing += 1
                continue
            a = articles.get(r["url"])
            if not a:
                continue
            rows.append({
                "url": r["url"],
                "title": a.get("title", ""),
                "source": a.get("source", ""),
                "journalist": r.get("journalist"),
                "pubDate": a.get("pubDate", ""),
                "n_chars": r.get("n_chars", 0),
                "short": r.get("n_chars", 0) < MIN_CHARS,
                "text": compose(a.get("title", ""), r.get("body", ""), lead_chars, kws),
            })

    # 같은 텍스트가 둘 이상이면 임베딩은 한 번만 하면 된다. 여기서는 지우지
    # 않고 그대로 두되, 몇 건인지 알려 준다 - 통신사 기사를 그대로 받은
    # 매체들이라 그 자체가 볼 거리다.
    seen = {}
    for r in rows:
        seen.setdefault(r["text"], []).append(r["url"])
    dup = sum(1 for v in seen.values() if len(v) > 1)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)

    size = os.path.getsize(out_path) / 1e6
    was_cut = (lambda r: r["n_chars"] > len(r["text"]) - len(r["title"]) - 2) if lead_chars is None else (lambda r: lead_chars and r["n_chars"] > lead_chars)
    cut = sum(1 for r in rows if was_cut(r))
    longest = max((len(r["text"]) for r in rows), default=0)
    where = f"토큰 {LEAD_TOKENS}" if lead_chars is None else "본문 전문" if not lead_chars else f"본문 앞 {lead_chars}자"
    print(f"{out_path}  {size:.1f} MB  ({where})")
    print(f"  그 길이에서 잘린 기사 {cut}건 ({cut / max(1, len(rows)):.0%})"
          f" · 가장 긴 텍스트 {longest:,}자")
    print(f"  기사 {len(rows)}건 · 본문 없음 {missing}건" + (f" · 구절 창 (D26) {sum(1 for r in rows if chr(10) * 2 + '… ' in r['text'])}건" if kws else ""))
    print(f"  고유 텍스트 {len(seen)}종 (중복 텍스트를 가진 묶음 {dup}개)")
    print(f"  짧은 기사(<{MIN_CHARS}자) {sum(1 for r in rows if r['short'])}건")
    print(f"  기자명 있는 기사 {sum(1 for r in rows if r['journalist'])}건")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0] if args else "cache/지방_선거/all_now_naver/data.json",
         args[1] if len(args) > 1 else "cache/bodies/C1_지방선거.jsonl",
         args[2] if len(args) > 2 else "export/C1_지방선거_bodies.json",
         int(args[3]) if len(args) > 3 else None)       # 넷째 인자 = 글자 수 (근거 실험용), 없으면 토큰 512
