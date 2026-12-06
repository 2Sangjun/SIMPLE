"""첨예를 leave-out 으로 (D49, 11/12 승인) -> {SPLIT}/{주제}/cmstream.json 의 칸 값을 바꿔 씀
   칸 · 편 판정 · 거름은 cm_stream.py (experiments/jev) 와 같음: 잎 (쟁점) × 12 시간, 판정 댓글 (가 · 나) 중 임베딩 있는 것, 편마다 10 이상.
   칸 gap = π − 무작위 (pipeline/leave_out.py), lo · hi = 다시 뽑기 5 ~ 95%. 예전 MMD 값은 mmd · mlo · mhi 로 옮겨 둠 (처음 한 번).
   기사 (artmeet.json, art_meet.py 와 같은 줄 - 판정 댓글 10 이상 기사, 편마다 10 이상일 때 값): g · lo · hi 를 같은 방법으로, 판정 v 는 화면이 δ 로 다시 냄.
   잎마다 판정 명제 prop (cache/side/props_{주제}.json) 도 같이 싣는다 - 화면 쟁점 판이 진영 대신 명제 + 댓글 편 몫을 보임.
   python pipeline/opinion_lo.py [주제 ...]      (SPLIT_DIR 없으면 데모 폴더)"""
import json, os, sys, collections
from datetime import datetime
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import topics, leave_out as LO
SPLIT = os.getenv('SPLIT_DIR', 'cache/spread_demo_1103'); BIN = 12; MINN = 10


def run(T):
    B = json.load(open(f'{SPLIT}/{T}/base.json', encoding='utf-8')); A = B['articles']; t0 = datetime.fromisoformat(B['issue']['t0'])
    hours = lambda s: (datetime.fromisoformat(s[:19]) - t0).total_seconds() / 3600
    d = topics.load()[T]['d']; U = {a['u'] for a in A}; EK = set(np.load(f'{d}/bge_comment_full.npz', allow_pickle=True)['keys'])
    RAW = {}
    for line in open(f'{d}/full_comments.jsonl', encoding='utf-8-sig'):
        x = json.loads(line)
        if x.get('u') in U and 'comments' in x: RAW[x['u']] = x['comments']
    ok = lambda c: str(c.get('deleted')) != 'True' and c.get('text')
    TK = {(u, k): LO.tokens(c['text']) for u, cs in RAW.items() for k, c in enumerate(cs) if ok(c)}
    V = LO.vocab(TK.values()); EP = f'{SPLIT}/{T}/cmstream.json'; CS = json.load(open(EP, encoding='utf-8')); SL = json.load(open(f'{SPLIT}/{T}/side.json', encoding='utf-8'))['leaves']
    rng = np.random.default_rng(0); n = 0
    for key, X in CS['leaves'].items():
        L = SL[key]['node']; PP = f'cache/side/props_{T}.json'; X['prop'] = (json.load(open(PP, encoding='utf-8')).get(str(L)) or {}).get('prop') if os.path.exists(PP) else X.get('prop')   # 화면 쟁점 판 (진영 대신 명제)
        SA = json.load(open(f'cache/side/cmside_all_{T}_{L}.json' if X.get('src', 'prop') == 'prop' else f'cache/side/cmside_tg_{T}_{L}.json', encoding='utf-8')); SA.pop('_names', None)
        cb = collections.defaultdict(list)
        for kk, s in SA.items():
            if s not in ('가', '나'): continue
            u, k = kk.rsplit('|', 1); k = int(k); c = RAW.get(u, [None] * (k + 1))[k] if u in RAW and k < len(RAW[u]) else None
            if c is None or not ok(c) or c['text'] not in EK: continue
            cb[int(hours(c['date']) // BIN)].append((s == '가', TK[(u, k)]))
        for b in X['bins']:
            if 'mmd' not in b: b['mmd'], b['mlo'], b['mhi'] = b.get('gap'), b.get('lo'), b.get('hi')
            it = cb.get(b['t0'] // BIN, []); y = np.array([s for s, _ in it], bool); b.update({'gap': None, 'lo': None, 'hi': None, 'pi': None, 'null': None})
            if y.sum() < MINN or (~y).sum() < MINN: continue
            r = LO.cell(LO.matrix([tk for _, tk in it], V), y, rng)
            if r: b.update(r); n += 1
    AP = f'{SPLIT}/{T}/artmeet.json'
    if os.path.exists(AP):
        AM = json.load(open(AP, encoding='utf-8')); na_ = 0
        for key, lst in AM.items():
            if key not in SL: continue
            L = SL[key]['node']; fp = f'cache/side/cmside_all_{T}_{L}.json'; fp = fp if os.path.exists(fp) else f'cache/side/cmside_tg_{T}_{L}.json'
            SA = {k: v for k, v in json.load(open(fp, encoding='utf-8')).items() if not k.startswith('_')}; per = collections.defaultdict(list)
            for kk, s in SA.items():
                if s not in ('가', '나'): continue
                u, k = kk.rsplit('|', 1); k = int(k)
                if u in RAW and k < len(RAW[u]) and ok(RAW[u][k]) and RAW[u][k]['text'] in EK: per[u].append((s == '가', TK[(u, k)]))
            us = [A[a[0]]['u'] for a in SL[key]['arts'] if len(per.get(A[a[0]]['u'], [])) >= 10]          # art_meet.py 의 순서 · 거름
            if len(us) != len(lst): print(f'   기사 수 다름 {key}: {len(us)} vs {len(lst)} - 건너뜀'); continue
            for u, o in zip(us, lst):
                if 'g' not in o: continue
                if 'mg' not in o: o['mg'], o['mlo'], o['mhi'] = o['g'], o['lo'], o['hi']
                y = np.array([s for s, _ in per[u]], bool); r = LO.cell(LO.matrix([tk for _, tk in per[u]], V), y, rng) if y.sum() >= MINN and (~y).sum() >= MINN else None
                o['g'], o['lo'], o['hi'] = (r['gap'], r['lo'], r['hi']) if r else (None, None, None); na_ += r is not None
        json.dump(AM, open(AP, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':')); print(f'   기사 {na_}', flush=True)
    CS['opinion'] = 'leave-out π − 무작위 (D49, pipeline/opinion_lo.py) · 예전 MMD² = mmd'
    json.dump(CS, open(EP, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':')); print(f'[{T}] 사전 {len(V):,} 낱말 · 칸 {n}', flush=True)


def finalize(ref='특검'):
    """D39 같은 규칙으로 δ 다시 (믿을 만하게 갈린 칸 = 구간 아래끝 > 0 중 가장 작은 값, 특검 칸) → 기사 판정 v (포갬 = 위끝 < δ 먼저 · 갈림 = 아래끝 > 0 · 모름)"""
    B = [b for v in json.load(open(f'{SPLIT}/{ref}/cmstream.json', encoding='utf-8'))['leaves'].values() for b in v['bins'] if b.get('gap') is not None]
    D = min(b['gap'] for b in B if b['lo'] > 0); print(f'δ = {D} ({ref} 갈린 칸 {sum(b["lo"] > 0 for b in B)} 중 가장 작은 값)')
    for T in json.load(open(f'{SPLIT}/meta.json', encoding='utf-8'))['order']:
        AP = f'{SPLIT}/{T}/artmeet.json'
        if os.path.exists(AP):
            AM = json.load(open(AP, encoding='utf-8'))
            for lst in AM.values():
                for o in lst:
                    if 'g' in o and o['g'] is not None: o['v'] = '포갬' if o['hi'] < D else '갈림' if o['lo'] > 0 else '모름'
            json.dump(AM, open(AP, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
        EP = f'{SPLIT}/{T}/cmstream.json'; CS = json.load(open(EP, encoding='utf-8')); CS['delta'] = D; json.dump(CS, open(EP, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    return D


if __name__ == '__main__':
    if sys.argv[1:] == ['--finalize']: finalize(); sys.exit()
    for T in sys.argv[1:] or json.load(open(f'{SPLIT}/meta.json', encoding='utf-8'))['order']: run(T)
    if not sys.argv[1:]: finalize()
