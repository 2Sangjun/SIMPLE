"""기준 말뭉치 영분포 재료 (11/11, '관점마다 크기 칸') -> cache/ref/v2/null.json   한 번 만들고 얼린다 (기준 말뭉치처럼)
   파급: 기준 기사마다 댓글 지연 (시간, 발행 = bodies.jsonl published, 댓글 = comments.jsonl 전부)
   감정: 기준 댓글 (임베딩 있는 것 = 기사마다 무작위 20 까지) 각성 A - bge VAD 회귀 (lenses.vad_models) 의 날 값. 평균 · 표준편차로 주제 댓글을 표준화
   pace.py 가 이걸로 '아무 뉴스 기사 n 건을 무작위로 모으면' 분포를 만들어 쟁점 값의 분위를 낸다
   python pipeline/ref_null.py
"""
import json, os, sys
from datetime import datetime
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REF = os.getenv('REF_DIR', 'cache/ref/v2'); OUT = f'{REF}/null.json'


def vad():
    from lenses import vad_models
    return vad_models(None)['bge']


def arousal_of(texts, E, M):
    from lenses import unit
    ks = [t for t in texts if t in E]
    if not ks: return {}
    A = M.predict(unit(np.array([E[t] for t in ks], 'float32')))[:, 1]
    return dict(zip(ks, A))


def build():
    from lenses import load_npz
    pub = {}
    for line in open(f'{REF}/bodies.jsonl', encoding='utf-8'):
        x = json.loads(line)
        if x.get('published'): pub[x['u']] = datetime.fromisoformat(x['published'])
    E = load_npz(f'{REF}/bge_comment.npz'); M = vad(); delays, arts = {}, {}
    for line in open(f'{REF}/comments.jsonl', encoding='utf-8'):
        x = json.loads(line); p = pub.get(x['u'])
        if p is None or not x.get('comments'): continue
        cs = [c for c in x['comments'] if not c.get('deleted') and c['text'].strip()]
        ds = [round((datetime.fromisoformat(c['date'][:19]) - p).total_seconds() / 3600, 3) for c in cs]
        ds = [d for d in ds if d >= 0]
        if ds: delays[x['u']] = ds
        av = arousal_of([c['text'] for c in cs], E, M)
        if av: arts[x['u']] = [round(float(v), 4) for v in av.values()]
    allA = np.concatenate([np.array(v) for v in arts.values()])
    res = {'note': '기준 말뭉치 영분포 재료 - pipeline/ref_null.py', 'ref': REF, 'pace': delays,
           'arousal': {'mu': float(allA.mean()), 'sd': float(allA.std()), 'arts': arts}}
    json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False)
    print(f'기사 (지연) {len(delays)} · 댓글 {sum(map(len, delays.values()))} · 각성 기사 {len(arts)} 댓글 {len(allA)} · A 평균 {allA.mean():.3f} sd {allA.std():.3f}')
    allD = np.concatenate([np.array(v) for v in delays.values()]); print('기준 지연 중앙값', round(float(np.median(allD)), 2), 'h · 24h 뒤 몫', round(float(np.mean(allD >= 24)), 3))


def load():
    return json.load(open(OUT, encoding='utf-8')) if os.path.exists(OUT) else None


if __name__ == '__main__':
    build()
