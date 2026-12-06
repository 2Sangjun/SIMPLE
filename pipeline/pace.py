"""피드백 11/09 #11 폭발력 - 쟁점마다 '댓글이 얼마나 빨리 붙나' 와 '얼마나 격한가' (LLM 없음, 새 손 값 없음)
   -> {SPLIT}/{주제}/pace.json  {issues: {쟁점 번호 g: {pace, A}}, all: {...}}

   붙는 속도 = D30 (11/11 고침, experiments/fb1109/pace_window.py): 고정 '첫 48 시간 · 기간 끝 48 시간 안 기사 뺌' 대신
               기사를 빼지 않고 기사마다 본 만큼 쓴다. 관찰 끝 = 주제 마지막 댓글 시각 (모은 때 이상이라 안전한 쪽).
               지연 d 의 댓글 무게 = 1 / (그 쟁점에서 d 까지 관찰된 기사 수) - 반복 사건 평균 누적 함수 (MCF, Nelson 1988 · Lawless & Nadeau 1995).
               창 끝 Dmax = 주제의 관찰 기간 중앙값 (기사 절반이 아직 관찰되는 지연, 주제마다 데이터로). 반감 = 누적이 Dmax 값의 반에 닿는 지연, 꼬리 = 24 시간 뒤 몫.
               실험: 창 길이 (24h ~ Dmax) 는 쟁점 순위를 거의 안 바꿈 (Spearman 0.95 ~ 1.00), 옛 틀의 기사 빼기 (25 ~ 56%) 가 순위를 바꿨음 (특검 0.30)
               95% 구간 = 기사를 뽑아 다시 세기 (군집 부트스트랩 1,000 번, D40 과 같은 방식). 기사 3 개 아래 쟁점은 안 잼
   격함     = 댓글 각성 A (bge VAD 회귀, lenses.vad_models) 를 **기준 말뭉치 댓글**로 표준화한 평균 (11/11 - 전엔 굽기 주제 바구니로 표준화해서 주제가 바뀌면 0 이 움직였다). 0 = 아무 뉴스 댓글
   기준 대비 크기 (11/11, ref_null.py): 쟁점과 같은 기사 수 n 을 기준 말뭉치에서 무작위로 1,000 번 모아 같은 값을 잰 분포에서 쟁점 값의 분위
               pace.pct = 아무 기사 n 건 묶음 중 반감이 쟁점 이하인 몫 (작을수록 아무 뉴스보다 빨리 붙음) · A_pct = 각성이 쟁점 이하인 몫 (클수록 격함)
   욕 비율은 사전을 새로 골라야 해서 (손 값) 뺐다
   굽기 (live.py 8) 뒤 자동으로 돈다 (main). 데모 주제 다시 내기: python pipeline/pace.py [주제 ...]   (SPLIT_DIR 없으면 데모 폴더)
"""
import json, os, sys
from datetime import datetime
import numpy as np
NB = 1000


def main(T, d, SPLIT, quiet=False):
    b = json.load(open(f'{SPLIT}/{T}/base.json', encoding='utf-8')); A = b['articles']; t0 = datetime.fromisoformat(b['issue']['t0']); span = b['issue']['span_h']
    au = {a['u']: a for a in A if a.get('h') is not None}; D = {}; last = 0.0
    for line in open(f'{d}/full_comments.jsonl', encoding='utf-8-sig'):
        x = json.loads(line); a = au.get(x['u'])
        if not a or 'comments' not in x: continue
        ds = []
        for c in x['comments']:
            if str(c.get('deleted')) == 'True' or not c['text']: continue
            t = (datetime.fromisoformat(c['date'][:19]) - t0).total_seconds() / 3600; last = max(last, t)
            if t >= a['h']: ds.append(t - a['h'])
        if ds: D[x['u']] = np.array(ds)
    FOL = {u: last - au[u]['h'] for u in D}                                       # 기사마다 관찰 기간
    DMAX = float(np.median(list(FOL.values()))) if FOL else 0.0
    rng = np.random.default_rng(0)
    import ref_null; NULL = ref_null.load()
    RD = [np.array(v) for v in NULL['pace'].values()] if NULL else []
    RA = [np.array(v) for v in NULL['arousal']['arts'].values()] if NULL else []
    MU, SD = (NULL['arousal']['mu'], NULL['arousal']['sd']) if NULL else (0.0, 1.0)
    CT = {}                                                                         # 기사마다 댓글 글 (각성)
    for line in open(f'{d}/full_comments.jsonl', encoding='utf-8-sig'):
        x = json.loads(line)
        if x.get('u') in au and 'comments' in x: CT[x['u']] = [(c['text'], (datetime.fromisoformat(c['date'][:19]) - t0).total_seconds() / 3600) for c in x['comments'] if str(c.get('deleted')) != 'True' and c['text']]
    AZ = {}; AZT = {}; AZX = {}
    if NULL and os.path.exists(f'{d}/bge_comment_full.npz'):
        from lenses import load_npz, unit
        E = load_npz(f'{d}/bge_comment_full.npz'); M = ref_null.vad(); ks = sorted({t for v in CT.values() for t, _ in v if t in E})
        if ks:
            Z = (M.predict(unit(np.array([E[t] for t in ks], 'float32')))[:, 1] - MU) / SD; zt = dict(zip(ks, Z))
            AZ = {u: np.array([zt[t] for t, _ in v if t in zt]) for u, v in CT.items()}; AZ = {u: v for u, v in AZ.items() if len(v)}
            AZT = {u: np.array([h for t, h in v if t in zt]) for u, v in CT.items() if u in AZ}      # 댓글 시각 (h) - 칸별 각성
            AZX = {u: [t for t, h in v if t in zt] for u, v in CT.items() if u in AZ}                  # 댓글 글 (근거 예시)
        del E

    def null_pct(val, n, pool, f):
        if not pool or n < 1: return None
        sims = [f([pool[i] for i in rng.integers(0, len(pool), n)]) for _ in range(NB)]
        return round(float(np.mean(np.array(sims) <= val)), 3)

    def mcf(us):
        fs = np.sort([FOL[u] for u in us]); ds = np.sort(np.concatenate([D[u][D[u] <= min(DMAX, FOL[u])] for u in us]))
        if len(ds) == 0: return None
        w = 1 / np.maximum(len(fs) - np.searchsorted(fs, ds, side='left'), 1); cum = np.cumsum(w)
        half = float(ds[np.searchsorted(cum, cum[-1] / 2)]); j = np.searchsorted(ds, 24, side='right')
        return half, float(1 - cum[j - 1] / cum[-1]) if j else 1.0, len(ds)

    def pace(us):
        us = [u for u in us if u in D]
        if len(us) < 3: return None
        m = mcf(us)
        if m is None: return None
        bs = [r[0] for r in (mcf([us[i] for i in rng.integers(0, len(us), len(us))]) for _ in range(NB)) if r]
        pct = null_pct(m[0], len(us), RD, lambda xs: float(np.median(np.concatenate([x[x <= DMAX] for x in xs]))))
        return {'half': round(m[0], 2), 'lo': round(float(np.percentile(bs, 2.5)), 2), 'hi': round(float(np.percentile(bs, 97.5)), 2),
                'tail': round(m[1], 3), 'na': len(us), 'nc': m[2], 'pct': pct}

    def arousal(arts):
        us = [a['u'] for a in arts if a['u'] in AZ]
        if not us: return None, None
        v = float(np.concatenate([AZ[u] for u in us]).mean())
        return round(v, 3), null_pct(v, len(us), RA, lambda xs: float((np.concatenate(xs).mean() - MU) / SD))

    # ---- 시간 흐름 (11/11, '관점마다 같은 틀의 그림'): 12 시간 칸마다 값 + 아무 뉴스였다면 95% 띠 ----
    BIN = 12; NBIN = int(np.ceil(span / BIN)); NBB = 200; BAND = {}
    def band(kind, n):                                                              # 같은 크기 무작위 묶음 200 개의 2.5 ~ 97.5% (n 을 반올림해 캐시)
        if not NULL or n < 1: return None
        key = (kind, int(round(n, -1 if n > 50 else 0)))
        if key not in BAND:
            if kind == 'p': sims = [float(np.median(np.concatenate([x[x <= DMAX] for x in (RD[i] for i in rng.integers(0, len(RD), key[1] or 1))]))) for _ in range(NBB)]
            else:
                sims = []
                for _ in range(NBB):
                    acc, m = [], 0
                    while m < key[1]: x = RA[rng.integers(0, len(RA))]; acc.append(x); m += len(x)
                    sims.append(float((np.concatenate(acc).mean() - MU) / SD))
            BAND[key] = [round(float(np.percentile(sims, 2.5)), 3), round(float(np.percentile(sims, 97.5)), 3)]
        return BAND[key]

    def series(us):
        us = [u for u in us if u in D or u in AZ]; P, PB, Az, AB, EX = [], [], [], [], []
        for k in range(NBIN):
            a0, a1 = k * BIN, (k + 1) * BIN
            pu = [u for u in us if u in D and a0 <= au[u]['h'] < a1]                # 파급: 그 칸에 난 기사
            m = mcf(pu) if len(pu) >= 3 else None
            P.append(round(m[0], 2) if m else None); PB.append(band('p', len(pu)) if m else None)
            zs = [AZ[u][(AZT[u] >= a0) & (AZT[u] < a1)] for u in us if u in AZ]      # 감정: 그 칸에 달린 댓글
            zs = np.concatenate(zs) if zs else np.array([])
            Az.append(round(float(zs.mean()), 3) if len(zs) >= 30 else None); AB.append(band('a', len(zs)) if len(zs) >= 30 else None)
            if len(zs) >= 30:                                                            # 근거: 그 칸 가장 격한 · 가장 차분한 댓글 셋씩 (12 자 이상)
                cand = [(float(AZ[u][j]), AZX[u][j]) for u in us if u in AZ for j in np.nonzero((AZT[u] >= a0) & (AZT[u] < a1))[0] if len(AZX[u][j]) >= 12]
                cand.sort(key=lambda x: x[0]); f = lambda xs: [[round(z, 2), t[:110]] for z, t in xs]
                EX.append([f(cand[::-1][:3]), f(cand[:3])])
            else: EX.append(None)
        return {'pace': P, 'pace_band': PB, 'A': Az, 'A_band': AB, 'A_ex': EX}

    IDX = {a['u']: i for i, a in enumerate(A)}; ARTS = {}                          # 기사마다 [반감, 각성, 댓글 수] - 펼친 화면 점 (11/11)
    for u in set(D) | set(AZ):
        dd = D.get(u); dd = dd[dd <= min(DMAX, FOL[u])] if dd is not None else None
        ARTS[str(IDX[u])] = [round(float(np.median(dd)), 2) if dd is not None and len(dd) >= 3 else None,
                             round(float(AZ[u].mean()), 3) if u in AZ and len(AZ[u]) >= 3 else None, int(len(D.get(u, [])))]
    out = {}
    for g in range(b['issues']['k']):
        arts = [a for a in A if a.get('g') == g]
        av, ap = arousal(arts); out[str(g)] = {'pace': pace([a['u'] for a in arts]), 'A': av, 'A_pct': ap, 'ser': series([a['u'] for a in arts])}
    av, ap = arousal([a for a in A if a.get('h') is not None])
    res = {'note': '붙는 속도 (D30 - MCF, 기사마다 본 만큼) · 격함 (각성 A, 기준 말뭉치 표준화) · pct = 기준 말뭉치 같은 기사 수 무작위 묶음 대비 분위 - pipeline/pace.py',
           'dmax': round(DMAX, 1), 'last_h': round(last, 1), 'short': DMAX < 24, 'ref': bool(NULL), 'bin': BIN, 'arts': ARTS, 'issues': out, 'all': {'pace': pace(list(D)), 'A': av, 'A_pct': ap, 'ser': series(list(au))}}
    json.dump(res, open(f'{SPLIT}/{T}/pace.json', 'w', encoding='utf-8'), ensure_ascii=False)
    if quiet: return {'issues': len(out), 'half': (res['all']['pace'] or {}).get('half')}
    p0 = res['all']['pace']
    print(f"\n[{T}] 전체 반감 {p0['half']}h (기준 분위 {p0['pct']}) · 꼬리 {p0['tail']:.0%} · 각성 {res['all']['A']} (기준 분위 {res['all']['A_pct']})" if p0 else f"\n[{T}] 전체 - 잴 기사 없음")
    for g, o in sorted(out.items(), key=lambda kv: kv[1]['pace']['half'] if kv[1]['pace'] else 99):
        p = o['pace']; nm = b['issues']['names'][int(g)][:14]
        print(f"  {nm:14s} " + (f"반감 {p['half']:5.2f}h [{p['lo']:.2f}, {p['hi']:.2f}] 분위 {p['pct']} · 꼬리 {p['tail']:.0%} · 기사 {p['na']} · 댓글 {p['nc']}" if p else '기사 3 아래') + f" · 각성 {o['A']} 분위 {o['A_pct']}")


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import topics
    TP = topics.load(); SP = os.getenv('SPLIT_DIR', 'cache/spread_demo_1103')
    for T in sys.argv[1:] or ['특검', '부캉이', '북한', '지방선거']: main(T, TP[T]['d'], SP)
