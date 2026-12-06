"""빈 어댑터 템플릿. 내 자료를 읽어 입력 계약 파일로 쓴다. 사용: python adapters/template.py <내 자료> <출력 폴더>
to_contract() 만 채우면 된다. 필드 설명은 docs/data_schema.md."""
import json, os, sys


def to_contract(src):
    """내 자료 -> (articles, bodies, comments, replies)
    articles : [{"title","link","pubDate","source"?}]
    bodies   : [{"url","body","published":"YYYY-MM-DD HH:MM:SS"}]
    comments : [{"u": url, "comments": [{"comment_no","text","date", "likes"?,"dislikes"?,"reply_count"?,"deleted"?}]}]
    replies  : [{"u": url, "parent": comment_no, "replies": [{"text","date", ...}]}]  (없으면 [])"""
    raise NotImplementedError("내 자료에 맞게 채운다")


def write(out, articles, bodies, comments, replies):
    os.makedirs(out, exist_ok=True)
    json.dump({"articles": articles}, open(f"{out}/search.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for name, rs in (("bodies", bodies), ("full_comments", comments), ("full_replies", replies)):
        if rs:
            with open(f"{out}/{name}.jsonl", "w", encoding="utf-8") as f:
                for r in rs: f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit(__doc__)
    write(sys.argv[2], *to_contract(sys.argv[1]))
