"""공감 무게 (11/11 개발자 '지금 지수에 공감수를 통합') -> {SPLIT}/{주제}/likes.json   (LLM 없음, 손 값 없음)

   목소리 수 w = 1 + 공감 - 그 글을 쓴 사람 하나 + 그 글에 공감을 누른 사람 수. 글을 '그 말에 동의한 사람 수' 만큼 센다.
   비공감은 무게에 넣지 않는다 (누른 사람이 어느 편인지 모름) - 기사마다 합만 따로 싣는다.
   댓글 지수 셋을 같은 댓글 · 같은 거름으로, 무게만 바꿔 다시 잰다:
     엇갈림 rmw = 기사마다 Σw·d / Σw ÷ (같은 댓글 d 평균) × rm      d = 1 − cos(댓글, 기사) (bge, map_spread_data 와 같은 임베딩)
                  rm 의 분모 (아무 댓글이 그 기사에서 떨어진 거리) 는 기사마다 하나라 비율로 옮기면 base.json rm 과 같은 눈금
     감정 Aw    = 각성 z (pace.py 와 같은 bge VAD 회귀 · 기준 말뭉치 표준화) 의 w 무게 평균 - 기사마다, 쟁점 · 12 시간 칸마다 (칸은 댓글 30 개 이상, pace.py 와 같음)
     첨예 gap_w = leave-out π − 무작위 (D49 11/12 승인, pipeline/leave_out.py) 를 무게로: 낱말 빈도 (ρ̂) 는 그대로, 편 평균만 w 무게 평균.
                  같은 댓글 · 같은 편 판정 · 같은 사전 (opinion_lo.py) · 구간 = 편마다 따로 다시 뽑기 200 번 5 ~ 95% (예전 = MMD² 무게 평균, D43)
   공감을 축으로 (11/11 개발자 '공감 자체를 축으로'):
     공감 몰림  = 공감 지니 계수 - 기사마다 (댓글 10 개 이상), 쟁점 · 12 시간 칸마다 (댓글 30 개 이상). 소수 댓글이 공감을 독차지하나
     편별 지지  = 그 칸 다수 편 (판정 댓글이 많은 편) 의 공감 몫 − 댓글 몫. + = 다수 편이 댓글 수보다 공감을 더 가져감, − = 소수 편이 더 받음.
                  편마다 10 개 이상 · 공감 1 이상. 구간 = 첨예와 같은 다시 뽑기 200 번 5 ~ 95%
     공감 쏠림 (무게 낸 값 − 무게 없는 값) 은 화면이 이 파일과 pace · cmstream 에서 바로 뺀다
   유효 표본 n_eff = (Σw)² / Σw² (Kish 1965) 를 같이 싣는다 - 공감이 몇 댓글에 몰리면 무게 낸 값은 그 몇 댓글에 달린다. 그래서 칸 거름 (댓글 30 · 편마다 10) 은 n_eff 로 건다.
   쓰지 않는 곳: 파급 (댓글 시각) - 공감은 누른 때를 모른다. 키워드 거리 · 퍼짐 - 기사만 씀.
   표본 주의: 댓글 표본에 공감순 쪽 (FAV1 · FAVlast) 으로 들어온 댓글이 섞여 있다 (특검 21.7%, 그것으로만 8.6%) - 무게 없는 값도 이미 공감 많은 쪽으로 조금 기움.
   댓글 점 (11/11 개발자 '눌렀을 때도 피벗 차트를 따라가도록') -> {SPLIT}/{주제}/cm/{쟁점}.json (쟁점을 펼칠 때만 받음)
     기사마다 표본 댓글 전부 [쓴 시각, 기사 뒤 지연, 엇갈림 d, 각성 z, 공감, 기사 공감 몫, 편, 글 앞 80자]
     엇갈림 d = rm × (1 − cos(댓글, 기사)) ÷ 그 기사 댓글 평균 - 기사 rm 이 그 댓글들의 평균이 되는 같은 눈금
     편 = cmside_all / cmside_tg 판정 (가 · 나, 없으면 null). 기사 편별 지지 = 칸과 같은 식 · 같은 거름 (편마다 10 이상) - arts[i][8]
   답글 (11/12 개발자 '댓글과 대댓글 사이의 관계도') -> 같은 cm/{쟁점}.json 의 r: {기사: {댓글 줄: [답글 ...]}}
     답글 줄 = 댓글 줄과 같은 칸 [쓴 시각, 기사 뒤 지연, 엇갈림 d (댓글과 같은 눈금 - 그 기사 댓글 평균으로 나눔), 각성 z, 공감, 그 댓글 답글 공감 몫, 편 (없음), 글, 비공감, 부모에서 떨어짐]
     부모에서 떨어짐 = (1 − cos(답글, 부모 댓글)) ÷ (이 주제 아무 답글 · 아무 댓글 쌍 2,000 개의 가운데값) - 1 = 아무 댓글만큼 딴 이야기
     답글 편 · 관계 = D41 판정 (experiments/jev/rp_side.py → cache/side/rpside_{주제}_{잎}.json): 편 (가 · 나) 은 줄 [6], 관계 (지지 · 반박 · 질문 · 상관없음) 는 줄 [10]. 판정 안 한 답글은 없음
     댓글 줄 뒤에 [비공감, 실제 답글 수 (표본 답글 기준)] 를 붙인다. 답글 출처 = full_replies.jsonl (collect_full.py, 삭제 · 빈 글 뺌)
   키워드 거리 (11/12): 댓글 · 답글 줄 [11] = 이 글이 키워드 중심 o 에서 떨어진 거리 ÷ 기준 말뭉치 아무 뉴스 댓글의 그 거리 중앙값 (1 = 아무 뉴스 댓글만큼). 댓글 줄 [10] 은 비움 (답글 줄의 관계 자리)
   python pipeline/likes.py [주제 ...]        (SPLIT_DIR 없으면 데모 폴더, 주제 없으면 meta.json order 전부)
"""
import json, os, sys, collections
from datetime import datetime
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SPLIT = os.getenv('SPLIT_DIR', 'cache/spread_demo_1103'); BIN = 12; MINC = 30; MINN = 10; NB = 200


def neff(w): w = np.asarray(w, float); return float(w.sum() ** 2 / (w ** 2).sum()) if len(w) else 0.0


def gini(x):
    """공감 몰림 = 지니 계수 (0 = 모든 댓글이 공감을 똑같이 · 1 = 한 댓글이 다 가짐). 공감이 하나도 없으면 없음"""
    x = np.sort(np.asarray(x, float)); n = len(x); s = x.sum()
    return None if n < 2 or s <= 0 else float(2 * (np.arange(1, n + 1) @ x) / (n * s) - (n + 1) / n)


def run(T):
    import topics, ref_null
    from lenses import unit
    b = json.load(open(f'{SPLIT}/{T}/base.json', encoding='utf-8')); A = b['articles']; t0 = datetime.fromisoformat(b['issue']['t0'])
    d = topics.load()[T]['d']; hours = lambda s: (datetime.fromisoformat(s[:19]) - t0).total_seconds() / 3600
    IDX = {a['u']: i for i, a in enumerate(A)}; RAW = {}
    for line in open(f'{d}/full_comments.jsonl', encoding='utf-8-sig'):
        x = json.loads(line)
        if x.get('u') in IDX and 'comments' in x: RAW[x['u']] = x['comments']
    z = np.load(f'{d}/bge_comment_full.npz', allow_pickle=True); E = {str(k): v for k, v in zip(z['keys'], z['emb'])}; del z
    za = np.load(f'{d}/bge_article.npz', allow_pickle=True); ak = za['urls'] if 'urls' in za.files else za['keys']; ZE = za['emb']; XA = {str(u): ZE[j] for j, u in enumerate(ak)}   # za['emb'] 는 읽을 때마다 zip 에서 통째로 새로 읽음 - 한 번만 (11/12, 북한 23 GB)
    import re                                                                        # 댓글 키워드 거리 (11/12 개발자 '거리에서 왜 댓글이 축이 무효화') - 기사 R 과 같은 중심 o (제목에 키워드 든 기사 평균, map_spread_data D09),
    from lenses import load_npz                                                      # 나누는 값 = 기준 말뭉치 아무 뉴스 댓글이 o 에서 떨어진 거리의 중앙값 (기사 R 은 아무 기사 - D11 과 같은 짜임) → 1 = 아무 뉴스 댓글만큼
    kre = re.compile('|'.join(map(re.escape, topics.load()[T]['kws']))); KS = [XA[a['u']] for a in A if a['u'] in XA and kre.search(a.get('ti') or '')]
    KO = None
    if KS:
        KO = np.mean(unit(np.array(KS, 'float32')), 0); KO /= np.linalg.norm(KO); ER = load_npz('cache/ref/v2/bge_comment.npz')
        KDN = float(np.median(1 - unit(np.array(list(ER.values()), 'float32')) @ KO)); del ER
    kdist = lambda t: None if KO is None or t not in E else round(float((1 - unit(np.array([E[t]], 'float32'))[0] @ KO) / KDN), 3)
    NULL = ref_null.load(); MU, SD = (NULL['arousal']['mu'], NULL['arousal']['sd']) if NULL else (0.0, 1.0)
    ok = lambda c: str(c.get('deleted')) != 'True' and c.get('text')
    RPL = {}
    if os.path.exists(f'{d}/full_replies.jsonl'):
        for ln in open(f'{d}/full_replies.jsonl', encoding='utf-8'):
            r = json.loads(ln)
            if 'error' not in r and r.get('u') in IDX: RPL[(r['u'], str(r['parent']))] = [x for x in r['replies'] if x.get('text') and not x.get('deleted')]
    rpt = [x['text'] for xs in RPL.values() for x in xs if x['text'] in E]
    if rpt:                                                                          # 부모에서 떨어짐의 분모 - 아무 답글 · 아무 댓글 쌍
        ct = [c['text'] for cs in RAW.values() for c in cs if ok(c) and c['text'] in E]; rg = np.random.default_rng(5)
        ra = unit(np.array([E[rpt[j]] for j in rg.integers(0, len(rpt), 2000)], 'float32')); rb = unit(np.array([E[ct[j]] for j in rg.integers(0, len(ct), 2000)], 'float32'))
        RPB = float(np.median(1 - (ra * rb).sum(1)))
    import glob
    RPS = {}
    for fp in glob.glob(f'cache/side/rpside_{T}_*.json'):
        RPS.update(json.load(open(fp, encoding='utf-8')))
    SIDEC = side_of(T)                                                               # '{url}|{원래 차례}' -> 가 · 나
    texts = sorted({c['text'] for cs in RAW.values() for c in cs if ok(c) and c['text'] in E} | set(rpt))
    Z = dict(zip(texts, (ref_null.vad().predict(unit(np.array([E[t] for t in texts], 'float32')))[:, 1] - MU) / SD)) if texts else {}
    arts, byg, byl = {}, collections.defaultdict(list), collections.defaultdict(list); tot = [0, 0, 0]
    CMP = collections.defaultdict(dict); CMR_ = collections.defaultdict(dict)
    for u, cs0 in RAW.items():
        i = IDX[u]; a = A[i]; kk = [k for k, c in enumerate(cs0) if ok(c)]; cs = [cs0[k] for k in kk]
        lk = np.array([c.get('likes') or 0 for c in cs], float); dl = sum(c.get('dislikes') or 0 for c in cs); w = 1 + lk
        tot[0] += len(cs); tot[1] += int(lk.sum()); tot[2] += dl
        rec = [None, None, round(neff(w), 1), int(w.sum()), int(lk.sum()), int(dl), len(cs), None]    # [rmw, Aw, n_eff, 목소리, 공감, 비공감, 댓글, 공감 지니, (뒤에) 편별 지지]
        dd_all = [None] * len(cs); DN = None
        gn = gini(lk) if len(cs) >= 10 else None; rec[7] = None if gn is None else round(gn, 3)
        if a.get('rm') is not None and u in XA:
            x = XA[u] / np.linalg.norm(XA[u]); m = np.array([c['text'] in E for c in cs])
            if m.sum() >= 3:
                V = unit(np.array([E[c['text']] for c, k in zip(cs, m) if k], 'float32')); dd = 1 - V @ x; ww = w[m]
                rec[0] = round(float(a['rm'] * (ww @ dd / ww.sum()) / dd.mean()), 3)
                for j, v in zip(np.flatnonzero(m), dd * a['rm'] / dd.mean()): dd_all[j] = round(float(v), 3)
                DN = (x, a['rm'] / dd.mean())
        m = np.array([c['text'] in Z for c in cs])
        if m.sum() >= 3: zz = np.array([Z[c['text']] for c, k in zip(cs, m) if k]); rec[1] = round(float(w[m] @ zz / w[m].sum()), 3)
        sd = [SIDEC.get(f'{u}|{k}') for k in kk]; rec.append(art_sup(sd, lk))
        if a.get('g') is not None:                                                     # 댓글 점
            ls = lk.sum(); rows = []; RR = {}
            for j, c in enumerate(cs):
                h = round(hours(c['date']), 2); xs = RPL.get((u, str(c.get('comment_no'))), [])
                rows.append([h, None if a.get('h') is None else round(max(h - a['h'], 0.0), 2), dd_all[j], None if c['text'] not in Z else round(float(Z[c['text']]), 2),
                             int(lk[j]), None if ls <= 0 else round(float(lk[j] / ls), 4), sd[j], ' '.join(c['text'].split())[:80], int(c.get('dislikes') or 0), len(xs), None, kdist(c['text'])])
                if not xs: continue
                pe = unit(np.array([E[c['text']]], 'float32'))[0] if c['text'] in E else None; rl = sum(x.get('likes') or 0 for x in xs); out_r = []
                for x in xs:
                    hr = round(hours(x['date']), 2); e = unit(np.array([E[x['text']]], 'float32'))[0] if x['text'] in E else None
                    out_r.append([hr, None if a.get('h') is None else round(max(hr - a['h'], 0.0), 2),
                                  None if e is None or DN is None else round(float((1 - e @ DN[0]) * DN[1]), 3), None if x['text'] not in Z else round(float(Z[x['text']]), 2),
                                  int(x.get('likes') or 0), None if rl <= 0 else round((x.get('likes') or 0) / rl, 4), None, ' '.join(x['text'].split())[:80], int(x.get('dislikes') or 0),
                                  None if e is None or pe is None else round(float((1 - e @ pe) / RPB), 3)])
                    js = RPS.get(f"{u}|{c.get('comment_no')}|{x.get('comment_no')}")
                    if js: out_r[-1][6] = js.get('side') if js.get('side') in ('가', '나') else None
                    out_r[-1] += [js.get('rel') if js else None, kdist(x['text'])]
                RR[str(j)] = out_r
            CMP[a['g']][str(i)] = rows
            if RR: CMR_[a['g']][str(i)] = RR
        arts[str(i)] = rec
        if a.get('g') is not None:
            for c, l in zip(cs, lk): byl[a['g']].append((hours(c['date']), float(l)))
            for c, ww in zip(cs, w):
                if c['text'] in Z: byg[a['g']].append((hours(c['date']), float(ww), float(Z[c['text']])))
    NBIN = int(np.ceil(b['issue']['span_h'] / BIN)); emo = {}
    for g, rows in byg.items():
        r = np.array(rows); Aw, Ne = [], []
        for k in range(NBIN):
            s = r[(r[:, 0] >= k * BIN) & (r[:, 0] < (k + 1) * BIN)]; ne = neff(s[:, 1]) if len(s) else 0
            Aw.append(round(float(s[:, 1] @ s[:, 2] / s[:, 1].sum()), 3) if ne >= MINC else None); Ne.append(round(ne, 1))
        rl = np.array(byl[g]); G = []
        for k in range(NBIN):
            s = rl[(rl[:, 0] >= k * BIN) & (rl[:, 0] < (k + 1) * BIN), 1] if len(rl) else np.array([]); gn = gini(s) if len(s) >= MINC else None
            G.append(None if gn is None else round(gn, 3))
        emo[str(g)] = {'A': Aw, 'neff': Ne, 'G': G}
    del Z
    out = {'note': '공감 무게 w = 1 + 공감 (pipeline/likes.py)', 'bin': BIN, 'arts': arts, 'emo': emo, 'opinion': opinion(T, A, E, hours, d),
           'stats': {'comments': tot[0], 'likes': tot[1], 'dislikes': tot[2]}}
    os.makedirs(f'{SPLIT}/{T}/cm', exist_ok=True)
    for g, DD in CMP.items():
        json.dump({'f': ['h', 'delay', 'd', 'A', 'likes', 'share', 'side', 't', 'dislikes', 'nrep'], 'rf': ['h', 'delay', 'd', 'A', 'likes', 'share', 'side', 't', 'dislikes', 'dpar', 'rel'], 'a': DD, 'r': CMR_.get(g, {})}, open(f'{SPLIT}/{T}/cm/{g}.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    json.dump(out, open(f'{SPLIT}/{T}/likes.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print(f'[{T}] 댓글 {tot[0]:,} · 공감 {tot[1]:,} · 비공감 {tot[2]:,} · 기사 {len(arts)} · 첨예 잎 {len(out["opinion"])}', flush=True)


def side_of(T):
    """댓글 편 판정 (cm_stream 과 같은 파일) - '{url}|{원래 차례}' -> 가 · 나"""
    EP = f'{SPLIT}/{T}/cmstream.json'; out = {}
    if not os.path.exists(EP): return out
    ST = json.load(open(EP, encoding='utf-8'))['leaves']; SL = json.load(open(f'{SPLIT}/{T}/side.json', encoding='utf-8'))['leaves']
    for key, X in ST.items():
        L = SL[key]['node']; fp = f'cache/side/cmside_all_{T}_{L}.json' if X.get('src', 'prop') == 'prop' else f'cache/side/cmside_tg_{T}_{L}.json'
        if not os.path.exists(fp): continue
        SA = json.load(open(fp, encoding='utf-8')); SA.pop('_names', None); out.update({k: v for k, v in SA.items() if v in ('가', '나')})
    return out


def art_sup(sd, lk):
    """기사 편별 지지 - 칸과 같은 식 (다수 편 공감 몫 − 댓글 몫), 편마다 10 이상 · 공감 1 이상"""
    ga = [l for s, l in zip(sd, lk) if s == '가']; na = [l for s, l in zip(sd, lk) if s == '나']
    if len(ga) < MINN or len(na) < MINN or sum(ga) + sum(na) <= 0: return None
    La, Lb = sum(ga), sum(na); big = len(ga) >= len(na)
    return round(float((La if big else Lb) / (La + Lb) - (len(ga) if big else len(na)) / (len(ga) + len(na))), 4)


def opinion(T, A, E, hours, d):
    """opinion_lo.py 와 같은 줄 (편 판정 · 거름 · 사전) 에 무게만 - 잎 (쟁점) 마다 12 시간 칸 [gap, lo, hi, n_eff 가, n_eff 나]"""
    EP = f'{SPLIT}/{T}/cmstream.json'
    if not os.path.exists(EP): return {}
    import leave_out as LO
    TK = {}
    for line in open(f'{d}/full_comments.jsonl', encoding='utf-8-sig'):
        x = json.loads(line)
        if x.get('u') in {a['u'] for a in A} and 'comments' in x:
            for k, c in enumerate(x['comments']):
                if str(c.get('deleted')) != 'True' and c.get('text'): TK[(x['u'], k)] = LO.tokens(c['text'])
    VOC = LO.vocab(TK.values())
    ST = json.load(open(EP, encoding='utf-8'))['leaves']; SL = json.load(open(f'{SPLIT}/{T}/side.json', encoding='utf-8'))['leaves']; res = {}
    for key, X in ST.items():
        L = SL[key]['node']; camp = {A[a[0]]['u']: a[1] for a in SL[key]['arts']}
        fp = f'cache/side/cmside_all_{T}_{L}.json' if X.get('src', 'prop') == 'prop' else f'cache/side/cmside_tg_{T}_{L}.json'
        if not os.path.exists(fp): continue
        SA = json.load(open(fp, encoding='utf-8')); SA.pop('_names', None); rows = []
        for line in open(f'{d}/full_comments.jsonl', encoding='utf-8-sig'):
            x = json.loads(line)
            if x['u'] not in camp: continue
            for k, c in enumerate(x['comments']):
                s = SA.get(f"{x['u']}|{k}")
                if s in ('가', '나') and str(c.get('deleted')) != 'True' and c['text'] in E: rows.append((s == '가', int(hours(c['date']) // BIN), TK[(x['u'], k)], 1.0 + (c.get('likes') or 0)))
        if not rows: continue
        W = np.array([r[3] for r in rows])
        cb = collections.defaultdict(list)
        for j, r in enumerate(rows): cb[r[1]].append(j)
        rng = np.random.default_rng(0); bins = []
        for bi in sorted(cb):
            J = np.array(cb[bi]); sd = np.array([rows[j][0] for j in J]); ga, na = J[sd], J[~sd]; o = {'t0': bi * BIN, 'gap': None, 'lo': None, 'hi': None, 'ne': [round(neff(W[ga]), 1), round(neff(W[na]), 1)]}
            if len(ga) >= 2 and len(na) >= 2 and min(o['ne']) >= MINN:
                K = np.r_[ga, na]; r = LO.cell(LO.matrix([rows[j][2] for j in K], VOC), np.r_[np.ones(len(ga), bool), np.zeros(len(na), bool)], rng, w=W[K])
                if r: o['gap'], o['lo'], o['hi'] = r['gap'], r['lo'], r['hi']
            if len(ga) >= MINN and len(na) >= MINN:                                  # 편별 지지 - 다수 편 공감 몫 − 댓글 몫 (공감 = W − 1)
                def sup(Ka, Kb):
                    La, Lb = (W[Ka] - 1).sum(), (W[Kb] - 1).sum()
                    if La + Lb <= 0: return None
                    return (La / (La + Lb) - len(Ka) / (len(Ka) + len(Kb))) if len(Ka) >= len(Kb) else (Lb / (La + Lb) - len(Kb) / (len(Ka) + len(Kb)))
                v = sup(ga, na)
                if v is not None:
                    bs = [x for x in (sup(rng.choice(ga, len(ga)), rng.choice(na, len(na))) for _ in range(NB)) if x is not None]
                    o['sup'] = round(float(v), 4); o['slo'], o['shi'] = [round(float(q), 4) for q in np.quantile(bs, [0.05, 0.95])]
            bins.append(o)
        res[key] = {'bin': BIN, 'bins': bins}
    return res


if __name__ == '__main__':
    TS = sys.argv[1:] or json.load(open(f'{SPLIT}/meta.json', encoding='utf-8'))['order']
    for T in TS: run(T)
