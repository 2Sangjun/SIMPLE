"""적대 (D50 제안, 11/12 개발자 '4번은 ㄱㄱ') - 댓글 · 답글마다 Kim & Noh 2025 (arXiv 2508.16040) 판정 규칙 그대로
   모델 = KcELECTRA 를 UnSmile 로 다중 라벨 미세 조정 (experiments/fb1112/hostile_train.py → cache/unsmile/model)
   규칙: 라벨 10 점수 중 가장 높은 것 하나, 모두 0.5 미만이면 뺌 (판정 없음) · 묶기: clean = 보통 (civil) · 악플/욕설 = 무례 (uncivil) · 여성/가족 … 기타 혐오 = 혐오 (hateful)
   -> cache/hostile/scores.json  {글: [묶음 0 보통 · 1 무례 · 2 혐오 · -1 판정 없음, 적대 점수 = 1 − clean 점수]}   (글이 같으면 한 번만)
   글 = 데모 네 주제의 댓글 · 답글 (삭제 · 빈 글 뺌) + 기준 말뭉치 (cache/ref/v2, 아무 뉴스 기준)
   python pipeline/hostile.py"""
import ctypes, os
if os.name == 'nt':
    for d_ in ('vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll'): ctypes.WinDLL(os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', d_))   # anaconda 의 옛 런타임 대신
import json, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import topics
from transformers import AutoTokenizer, AutoModelForSequenceClassification
SPLIT = os.getenv('SPLIT_DIR', 'cache/spread_demo_1103'); MD = 'cache/unsmile/model'; OUT = 'cache/hostile/scores.json'; BS = 64; ML = 128
torch.set_num_threads(os.cpu_count())


def texts():
    S = set(); ok = lambda c: str(c.get('deleted')) != 'True' and (c.get('text') or '').strip()
    for T in json.load(open(f'{SPLIT}/meta.json', encoding='utf-8'))['order']:
        U = {a['u'] for a in json.load(open(f'{SPLIT}/{T}/base.json', encoding='utf-8'))['articles']}; d = topics.load()[T]['d']
        for line in open(f'{d}/full_comments.jsonl', encoding='utf-8-sig'):
            x = json.loads(line)
            if x.get('u') in U: S.update(c['text'] for c in x.get('comments') or [] if ok(c))
        if os.path.exists(f'{d}/full_replies.jsonl'):
            for line in open(f'{d}/full_replies.jsonl', encoding='utf-8'):
                x = json.loads(line)
                if x.get('u') in U: S.update(c['text'] for c in x.get('replies') or [] if ok(c))
    for line in open('cache/ref/v2/comments.jsonl', encoding='utf-8'):
        S.update(c['text'] for c in json.loads(line).get('comments') or [] if ok(c))
    return sorted(S, key=len)                                                                  # 길이 순 - 덧대기 (padding) 를 줄임


if __name__ == '__main__':
    tok = AutoTokenizer.from_pretrained(MD); model = AutoModelForSequenceClassification.from_pretrained(MD).eval()
    LAB = [model.config.id2label[i] for i in range(model.config.num_labels)]
    if LAB[0].startswith('LABEL_'):                                                               # 학습 때 이름을 안 붙였으면 UnSmile 열 순서 (개인지칭 뺌)
        LAB = [c for c in open('cache/unsmile/unsmile_train_v1.0.tsv', encoding='utf-8').readline().rstrip('\n').split('\t') if c not in ('문장', '개인지칭')]
    hate = [i for i, l in enumerate(LAB) if l not in ('clean', '악플/욕설')]; inc, cl = LAB.index('악플/욕설'), LAB.index('clean')
    os.makedirs('cache/hostile', exist_ok=True); old = json.load(open(OUT, encoding='utf-8')) if os.path.exists(OUT) else {}; todo = [t for t in texts() if t not in old]
    print(f'라벨 {LAB} · 글 {len(todo):,} (이미 {len(old):,})', flush=True); t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(todo), BS):
            B = todo[i:i + BS]; P = torch.sigmoid(model(**tok(B, truncation=True, max_length=ML, padding=True, return_tensors='pt')).logits).numpy()
            for t, p in zip(B, P):
                j = int(p.argmax()); g = -1 if p[j] < 0.5 else 0 if j == cl else 1 if j == inc else 2
                old[t] = [g, round(float(1 - p[cl]), 3)]
            if (i // BS) % 200 == 0:
                print(f'  {i + len(B):,}/{len(todo):,} {time.time() - t0:.0f}초', flush=True)
                if i: json.dump(old, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False)
    json.dump(old, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False); print('저장', OUT, len(old), flush=True)
