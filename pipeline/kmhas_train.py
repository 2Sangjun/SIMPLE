# -*- coding: utf-8 -*-
"""
D97 K-MHaS 로 KcELECTRA-base-v2022 미세조정 (설계 docs/incivility.md 'D97', 결과 보기 전에 고정)
자료 = cache/kmhas/kmhas_{train,valid,test}.txt (github.com/adlnlp/K-MHaS, CC BY-SA 4.0)
-> cache/kmhas/model_e{1,2}/ · cache/kmhas/best (검증 macro-F1) · cache/kmhas/eval.json (검증 · 시험 F1)
중간 저장 (cache/kmhas/ckpt.pt, 200 걸음마다) - 끊기면 같은 명령으로 이어서. CPU, 비용 0.
python pipeline/kmhas_train.py
"""
import ctypes, os
if os.name == 'nt':
    for d_ in ('vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll'): ctypes.WinDLL(os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', d_))
import json, math, random, shutil, sys, time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

MD = "beomi/KcELECTRA-base-v2022"; D = "cache/kmhas"; LAB = ["origin", "physical", "politics", "profanity", "age", "gender", "race", "religion", "not_hate_speech"]
LR, BS, EP, ML, WU, SEED, SAVE = 3e-5, 32, 2, 128, .1, 97, 200
torch.set_num_threads(os.cpu_count())


def load(split):
    out = []
    for l in open(f"{D}/kmhas_{split}.txt", encoding="utf-8").readlines()[1:]:
        t, y = l.rstrip("\n").rsplit("\t", 1); t = t.strip()
        if len(t) >= 2 and t[0] == '"' and t[-1] == '"': t = t[1:-1]
        v = np.zeros(len(LAB), np.float32); v[[int(k) for k in y.split(",")]] = 1; out.append((t, v))
    return out


def batches(data, tok, rng):
    """길이 비슷한 글끼리 묶음 (속도만): 섞은 뒤 100 묶음 크기 덩어리 안에서 길이로 정렬, 묶음 순서는 다시 섞음"""
    idx = list(range(len(data))); rng.shuffle(idx); out = []
    for c in range(0, len(idx), BS * 100):
        ch = sorted(idx[c:c + BS * 100], key=lambda i: len(data[i][0])); out += [ch[k:k + BS] for k in range(0, len(ch), BS)]
    rng.shuffle(out); return out


def predict(model, tok, texts, bs=64):
    model.eval(); P = []; order = np.argsort([len(t) for t in texts]); res = [None] * len(texts)
    with torch.no_grad():
        for k in range(0, len(texts), bs):
            ix = order[k:k + bs]; x = tok([texts[i] for i in ix], truncation=True, max_length=ML, padding=True, return_tensors="pt")
            for i, p in zip(ix, torch.sigmoid(model(**x).logits).numpy()): res[i] = p
    return np.array(res)


def f1s(P, Y, t=.5):
    Q = P >= t; out = {}
    for j, l in enumerate(LAB):
        tp = (Q[:, j] & (Y[:, j] > 0)).sum(); fp = (Q[:, j] & (Y[:, j] == 0)).sum(); fn = (~Q[:, j] & (Y[:, j] > 0)).sum()
        out[l] = float(2 * tp / max(2 * tp + fp + fn, 1))
    out["macro"] = float(np.mean([out[l] for l in LAB])); return out


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(MD); tr, va = load("train"), load("valid")
    model = AutoModelForSequenceClassification.from_pretrained(MD, num_labels=len(LAB), problem_type="multi_label_classification", id2label=dict(enumerate(LAB)), label2id={l: i for i, l in enumerate(LAB)})
    rng = random.Random(SEED); plan = [batches(tr, tok, rng) for _ in range(EP)]; total = sum(len(p) for p in plan)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01); sch = get_linear_schedule_with_warmup(opt, int(WU * total), total)
    step0, ev = 0, {}
    if os.path.exists(f"{D}/ckpt.pt"):
        ck = torch.load(f"{D}/ckpt.pt", weights_only=False); model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"]); step0, ev = ck["step"], ck.get("ev", {})
        torch.set_rng_state(ck["rng"]); print(f"이어서 {step0}/{total}", flush=True)
    step, t0 = 0, time.time()
    for e in range(EP):
        model.train()
        for b in plan[e]:
            step += 1
            if step <= step0: continue
            x = tok([tr[i][0] for i in b], truncation=True, max_length=ML, padding=True, return_tensors="pt"); y = torch.tensor(np.stack([tr[i][1] for i in b]))
            loss = model(**x, labels=y).loss; loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad()
            if step % 50 == 0: print(f"  회독 {e + 1} 걸음 {step}/{total} 손실 {loss.item():.4f} {(time.time() - t0) / max(step - step0, 1):.2f}초/걸음", flush=True)
            if step % SAVE == 0: torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), step=step, ev=ev, rng=torch.get_rng_state()), f"{D}/ckpt.tmp"); os.replace(f"{D}/ckpt.tmp", f"{D}/ckpt.pt")
        if f"e{e + 1}" not in ev:
            P = predict(model, tok, [t for t, _ in va]); ev[f"e{e + 1}"] = f1s(P, np.stack([v for _, v in va])); model.save_pretrained(f"{D}/model_e{e + 1}"); tok.save_pretrained(f"{D}/model_e{e + 1}")
            print(f"회독 {e + 1} 검증 macro-F1 {ev[f'e{e + 1}']['macro']:.3f}", flush=True)
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), step=step, ev=ev, rng=torch.get_rng_state()), f"{D}/ckpt.tmp"); os.replace(f"{D}/ckpt.tmp", f"{D}/ckpt.pt")
    best = max(ev, key=lambda k: ev[k]["macro"]); shutil.copytree(f"{D}/model_{best}", f"{D}/best", dirs_exist_ok=True)
    te = load("test"); bm = AutoModelForSequenceClassification.from_pretrained(f"{D}/best"); t1 = time.time(); P = predict(bm, tok, [t for t, _ in te]); sp = len(te) / (time.time() - t1)
    out = dict(D="D97", base=MD, best=best, valid=ev, test=f1s(P, np.stack([v for _, v in te])), speed_per_sec=sp, settings=dict(lr=LR, bs=BS, epochs=EP, max_len=ML, warmup=WU, seed=SEED))
    json.dump(out, open(f"{D}/eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); print(json.dumps(out, ensure_ascii=False)[:600], flush=True)


if __name__ == "__main__":
    main()
