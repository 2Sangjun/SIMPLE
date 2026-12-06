"""D90 무례 · 불관용 축 - hostile.py 와 같은 모델 · 같은 글로 라벨 10 점수를 모두 저장 (scores.json 은 그대로 둠)
   -> cache/hostile/labels.json  {"labels": [...], "p": {글: [라벨마다 점수 (시그모이드, 소수 셋째)]}}
   python pipeline/hostile_labels.py   (CPU, 로컬 - 비용 없음)"""
import ctypes, os
if os.name == 'nt':
    for d_ in ('vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll'): ctypes.WinDLL(os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', d_))
import json, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostile import texts, MD, BS, ML
from transformers import AutoTokenizer, AutoModelForSequenceClassification
OUT = 'cache/hostile/labels.json'
torch.set_num_threads(os.cpu_count())

if __name__ == '__main__':
    tok = AutoTokenizer.from_pretrained(MD); model = AutoModelForSequenceClassification.from_pretrained(MD).eval()
    LAB = [model.config.id2label[i] for i in range(model.config.num_labels)]
    if LAB[0].startswith('LABEL_'):
        LAB = [c for c in open('cache/unsmile/unsmile_train_v1.0.tsv', encoding='utf-8').readline().rstrip('\n').split('\t') if c not in ('문장', '개인지칭')]
    old = json.load(open(OUT, encoding='utf-8'))['p'] if os.path.exists(OUT) else {}; todo = [t for t in texts() if t not in old]
    print(f'라벨 {LAB} · 글 {len(todo):,} (이미 {len(old):,})', flush=True); t0 = time.time()
    save = lambda: json.dump({'labels': LAB, 'p': old}, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    with torch.no_grad():
        for i in range(0, len(todo), BS):
            B = todo[i:i + BS]; P = torch.sigmoid(model(**tok(B, truncation=True, max_length=ML, padding=True, return_tensors='pt')).logits).numpy()
            for t, p in zip(B, P): old[t] = [round(float(x), 3) for x in p]
            if (i // BS) % 200 == 0:
                print(f'  {i + len(B):,}/{len(todo):,} {time.time() - t0:.0f}초', flush=True)
                if i: save()
    save(); print('저장', OUT, len(old), flush=True)
