# -*- coding: utf-8 -*-
"""
Family D (Tsinghua Laya-ModernBERT 2048-token ThreeHeadDetector) offline bridge.
Can be run via an isolated venv (recommended when main env uses transformers 4.x
while Laya-ModernBERT requires transformers 5.x / torch >= 2.6).

Reads JSON payload from stdin:
  {"paragraphs": ["p1", "p2", ...], "mode": "full" | "solo" | "sentences"}
Writes JSON result to stdout:
  {
    "doc_prob_ai": float (0-100),
    "doc_ai_prop": float (0-100),
    "paragraphs": [{"idx": 1, "solo_ai": float, "solo_tok": float, "ctx_tok": float, "sentences": [...]}]
  }
"""
import json
import os
import re
import sys

DEFAULT_LAYA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models', 'laya_detector'))
LAYA_DIR = os.environ.get('LAYA_MODEL_DIR') or DEFAULT_LAYA_DIR
if LAYA_DIR not in sys.path:
    sys.path.insert(0, LAYA_DIR)

from predict import ThreeHeadDetector


def split_sentences(text: str):
    parts = [s for s in re.split(r'(?<=[。！？；])', text) if s.strip()]
    return parts if parts else ([text] if text.strip() else [])


def main():
    raw = sys.stdin.buffer.read().decode('utf-8-sig')
    req = json.loads(raw)
    paras = req.get('paragraphs', [])
    mode = req.get('mode', 'full')
    with_sents = bool(req.get('sentences', False))

    det = ThreeHeadDetector.from_pretrained(LAYA_DIR, device='cpu')

    out_paras = []
    # 1. Full-document single-newline context scan (matches Word paragraph separation, avoids \n\n Markdown bias)
    doc_prob_ai = 0.0
    doc_ai_prop = 0.0
    ctx_avgs = [0.0] * len(paras)
    sent_ctx_map = [[] for _ in paras]

    if paras and mode in ('full', 'context'):
        full_text = '\n'.join(paras)
        res_doc = det.predict(full_text)
        doc_prob_ai = round(res_doc['probability_ai'] * 100.0, 2)
        doc_ai_prop = round(res_doc['ai_proportion'] * 100.0, 2)

        offsets = res_doc['token_offsets']
        tprobs = res_doc['token_probabilities']
        pos = 0
        for i, p in enumerate(paras):
            st = full_text.find(p, pos)
            ed = st + len(p)
            pos = ed
            sp = [tp for (ts, te), tp in zip(offsets, tprobs) if tp is not None and te > st and ts < ed]
            ctx_avgs[i] = round(sum(sp) / len(sp) * 100.0, 2) if sp else 0.0

            if with_sents:
                spos = st
                s_list = []
                for si, s in enumerate(split_sentences(p), 1):
                    sst = full_text.find(s, spos)
                    sed = sst + len(s)
                    spos = sed
                    ssp = [tp for (ts, te), tp in zip(offsets, tprobs) if tp is not None and te > sst and ts < sed]
                    s_list.append({
                        'idx': si,
                        'ctx_tok': round(sum(ssp) / len(ssp) * 100.0, 1) if ssp else 0.0,
                        'text': s,
                    })
                sent_ctx_map[i] = s_list

    # 2. Standalone per-paragraph scores
    for i, p in enumerate(paras):
        solo_ai = 0.0
        solo_tok = 0.0
        if mode in ('full', 'solo') and p.strip():
            r = det.predict(p)
            solo_ai = round(r['probability_ai'] * 100.0, 2)
            tps = [x for x in r['token_probabilities'] if x is not None]
            solo_tok = round(sum(tps) / len(tps) * 100.0, 2) if tps else 0.0
        item = {
            'idx': i + 1,
            'solo_ai': solo_ai,
            'solo_tok': solo_tok,
            'ctx_tok': ctx_avgs[i],
        }
        if with_sents:
            item['sentences'] = sent_ctx_map[i]
        out_paras.append(item)

    res = {
        'doc_prob_ai': doc_prob_ai,
        'doc_ai_prop': doc_ai_prop,
        'paragraphs': out_paras,
    }
    sys.stdout.buffer.write(json.dumps(res, ensure_ascii=False).encode('utf-8'))


if __name__ == '__main__':
    main()
