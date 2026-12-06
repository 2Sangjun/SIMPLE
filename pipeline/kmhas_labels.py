"""D97 무례 · 불관용 - K-MHaS 로 학습한 모델 (cache/kmhas/best) 로 hostile.py 와 같은 글 전부에 라벨 아홉 점수
   -> cache/hostile/labels_kmhas.json  {"labels": [...], "p": {글: [라벨마다 점수 (시그모이드, 소수 셋째)]}, "speed": 글/초}
   python pipeline/kmhas_labels.py   (kmhas_train.py 다음, CPU, 비용 0 - 끊기면 이어서)"""
import ctypes, os
if os.name == 'nt':
    for d_ in ('vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll'): ctypes.WinDLL(os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', d_))
import json, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostile import texts
from transformers import AutoTokenizer, AutoModelForSequenceClassification
OUT = 'cache/hostile/labels_kmhas.json'; MD = 'cache/kmhas/best'; BS = 64; ML = 128
torch.set_num_threads(os.cpu_count())

if __name__ == '__main__':
    tok = AutoTokenizer.from_pretrained(MD); model = AutoModelForSequenceClassification.from_pretrained(MD).eval()
    LAB = [model.config.id2label[i] for i in range(model.config.num_labels)]
    old = json.load(open(OUT, encoding='utf-8'))['p'] if os.path.exists(OUT) else {}
    todo = sorted([t for t in texts() if t not in old], key=len)   # 길이순 묶음 (속도만)
    print(f'라벨 {LAB} · 글 {len(todo):,} (이미 {len(old):,})', flush=True); t0 = time.time(); sp = None
    save = lambda: json.dump({'labels': LAB, 'p': old, 'speed': sp}, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    with torch.no_grad():
        for i in range(0, len(todo), BS):
            B = todo[i:i + BS]; P = torch.sigmoid(model(**tok(B, truncation=True, max_length=ML, padding=True, return_tensors='pt')).logits).numpy()
            for t, p in zip(B, P): old[t] = [round(float(x), 3) for x in p]
            if (i // BS) % 200 == 0:
                sp = (i + len(B)) / max(time.time() - t0, 1e-9); print(f'  {i + len(B):,}/{len(todo):,} {time.time() - t0:.0f}초 · {sp:.0f} 글/초', flush=True)
                if i: save()
    sp = len(todo) / max(time.time() - t0, 1e-9) if todo else sp; save(); print('저장', OUT, len(old), f'{sp:.0f} 글/초', flush=True)
