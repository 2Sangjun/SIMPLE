"""주제 견주기 (11/12 개발자 시나리오 2 '북한 => 지방 선거와 비교해서 사람들이 더 비슷하게 생각하는지') -> {SPLIT}/compare.json   (LLM 없음)

   지수마다 화면과 같은 칸 (쟁점 × 12 시간) 값을 주제마다 모아 가운데값 · 25 ~ 75% · 칸 수를 싣는다. 칸 값은 이미 구운 파일에서 그대로:
     키워드 거리 · 엇갈림 = base.json 기사 R · rm 의 칸 평균 (기사 2 이상, 믿을 만함 relOf 와 같은 칸)
     감정 · 파급 = pace.json 쟁점 ser (A · pace)  /  첨예 = cmstream.json gap  /  공감 몰림 = likes.json emo G  /  편별 지지 = likes.json opinion sup
     다수 편 몫 (D47 제안, 승인 전) = cmstream.json 칸의 판정 댓글 중 많은 편 몫 - 판정 댓글 30 이상 칸 (likes.py MINC 와 같은 칸 거름). 0.5 = 반반, 1 = 한 편만
   같은 명제: side.json 명제 (가벼운 판 prop) 가 같은 쟁점끼리 주제를 넘어 묶어, 쟁점마다 가 · 나 판정 수 · 다수 편 몫 · 첨예 칸 평균
   python pipeline/compare.py        (SPLIT_DIR 없으면 데모 폴더)
"""
import json, os, collections
import numpy as np
SPLIT = os.getenv('SPLIT_DIR', 'cache/spread_demo_1103'); MINC = 30


def J(T, n):
    p = f'{SPLIT}/{T}/{n}.json'
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None


def summ(v):
    v = np.array([x for x in v if x is not None], float)
    if not len(v): return None
    q = np.percentile(v, [25, 50, 75]); return {'n': int(len(v)), 'p25': round(float(q[0]), 4), 'med': round(float(q[1]), 4), 'p75': round(float(q[2]), 4), 'mean': round(float(v.mean()), 4)}


def run():
    order = json.load(open(f'{SPLIT}/meta.json', encoding='utf-8'))['order']; out = {'note': 'pipeline/compare.py', 'topics': {}, 'props': []}; PR = collections.defaultdict(list); G = collections.defaultdict(list)
    for T in order:
        B = J(T, 'base'); A = B['articles']; I = B['issues']; P = J(T, 'pace'); L = J(T, 'likes'); CS = (J(T, 'cmstream') or {}).get('leaves', {}); SD = (J(T, 'side') or {}).get('leaves', {})
        cells = {}
        for k, f in (('dist', 'R'), ('drift', 'rm')):
            by = collections.defaultdict(list)
            for a in A:
                if a.get('g') is not None and a.get('h') is not None and a.get(f) is not None: by[(a['g'], int(a['h'] // 12))].append(a[f])
            cells[k] = [float(np.mean(v)) for v in by.values() if len(v) >= 2]
        cells['emo'] = [x for o in (P or {}).get('issues', {}).values() for x in (o.get('ser') or {}).get('A', []) if x is not None]
        cells['burst'] = [x for o in (P or {}).get('issues', {}).values() for x in (o.get('ser') or {}).get('pace', []) if x is not None]
        cells['opinion'] = [b['gap'] for X in CS.values() for b in X['bins'] if b.get('gap') is not None]
        cells['conc'] = [x for o in (L or {}).get('emo', {}).values() for x in o.get('G', []) if x is not None]
        cells['sup'] = [b['sup'] for o in (L or {}).get('opinion', {}).values() for b in o['bins'] if b.get('sup') is not None]
        cells['maj'] = [max(b['n']) / sum(b['n']) for X in CS.values() for b in X['bins'] if sum(b['n']) >= MINC]
        out['topics'][T] = {'span': B['issue']['span_h'], 't0': B['issue']['t0'], 'n_articles': len(A), 'n_comments': B['issue'].get('n_comments'), 'ix': {k: summ(v) for k, v in cells.items()}}
        for k, X in CS.items():
            S = SD.get(k) or {}; prop = S.get('prop')
            if not prop: continue
            n = [sum(b['n'][0] for b in X['bins']), sum(b['n'][1] for b in X['bins'])]; g = [b['gap'] for b in X['bins'] if b.get('gap') is not None]
            G[(prop, T)] += g
            PR[prop].append({'topic': T, 'issue': int(k), 'name': I['names'][int(k)], 'n': [round(n[0]), round(n[1])], 'maj': round(max(n) / sum(n), 3) if sum(n) else None,
                             'nay': round(n[1] / sum(n), 3) if sum(n) else None, 'gap': round(float(np.mean(g)), 4) if g else None, 'cells': len(g)})
    rng = np.random.default_rng(0); out['props'] = []
    for p, r in sorted(PR.items(), key=lambda kv: -len({x['topic'] for x in kv[1]})):
        pool = {}
        for T in dict.fromkeys(x['topic'] for x in r):                                   # 주제마다 같은 명제 쟁점을 모아 - 첨예 칸 평균과 다시 뽑기 2,000 번 95% 구간, 나 편 몫
            g = np.array(G[(p, T)]); n = np.array([x['n'] for x in r if x['topic'] == T]).sum(0)
            ci = np.percentile([g[rng.integers(0, len(g), len(g))].mean() for _ in range(2000)], [2.5, 97.5]) if len(g) >= 5 else None
            pool[T] = {'gap': round(float(g.mean()), 4) if len(g) else None, 'gap_ci': None if ci is None else [round(float(ci[0]), 4), round(float(ci[1]), 4)], 'cells': int(len(g)), 'n': [int(n[0]), int(n[1])], 'nay': round(float(n[1] / n.sum()), 3) if n.sum() else None}
        out['props'].append({'prop': p, 'rows': r, 'pool': pool})
    json.dump(out, open(f'{SPLIT}/compare.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    for T, o in out['topics'].items(): print(T, {k: (v and v['med']) for k, v in o['ix'].items()})
    for p in out['props']:
        if len(p['pool']) > 1: print('같은 명제:', p['prop'][:40], p['pool'])


if __name__ == '__main__': run()
