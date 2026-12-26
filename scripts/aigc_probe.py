# -*- coding: utf-8 -*-
"""
中文论文白盒 AIGC 四家族五模型 + PaperYY Qwen2.5 困惑度/词表门控离线集成探针引擎 (v1.0.0)

四大独立检测家族 + PaperYY 专用四重硬门控：
  - 家族 A (MPU-RoBERTa / 贴合 PaperMomo):
      1. yuchuantian/AIGC_detector_zhv3      (长文本主力)
      2. yuchuantian/AIGC_detector_zhv3short (短句红线预警)
  - 家族 B (独立 BERT-base-chinese / 含 Gemini & DeepSeek 语料):
      3. AnxForever/chinese-ai-detector-bert (v11c 学术/现代 LLM 判别)
  - 家族 C (独立中文 RoBERTa 单 logit / 严格跨平台):
      4. ronghua/xiaoyu-chinese-ai-detect    (晓语 V3.3)
  - 家族 D (清华 Laya-ModernBERT 2048-token 三头长窗口):
      5. chengli-thu/laya-multilingual-zh-ai-detector (经 laya_bridge.py 桥接)
  - PaperYY 专用代理 (--mode paperyy，整篇 96.5%->16.9% / R5 6.0% 实证):
      6. Qwen/Qwen2.5-0.5B Base 困惑度 bPPL (负相关主变量 AUC=0.855，>56 必锁红，<=38 为绿区)
         + 中文二字词不重复率 bTTR (<=0.822) + 单段控长防切片 (<=198字) + Laya/Anx/晓语联合门控

支持 .docx / .md / .txt / 纯文本，提供：
  - scan     : 全篇扫描（ensemble=三家族 / four=四家族 / paperyy=PaperYY四重门控 / fast=仅家族A）
  - diagnose : 逐句多家族热点定位（--mode paperyy 下同时输出逐句 bPPL 与 Top-5 高惊奇词元）
  - loo      : 分句级 Leave-One-Out 遮蔽归因（定位触发任意家族的元凶短语）
  - compare  : 多个改写候选一键择优（支持 --mode paperyy 按四重门控排序）
"""
import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
import warnings
from collections import Counter

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CACHE = (
    os.environ.get('AIGC_HF_CACHE')
    or os.environ.get('HF_HOME')
    or os.path.join(os.path.expanduser('~'), '.cache', 'huggingface')
)


def _detect_default_laya_python() -> str:
    env_py = os.environ.get('LAYA_PYTHON', '').strip()
    if env_py:
        return env_py
    for rel in (os.path.join('laya_venv', 'Scripts', 'python.exe'), os.path.join('laya_venv', 'bin', 'python')):
        cand = os.path.join(_REPO_ROOT, rel)
        if os.path.isfile(cand):
            return cand
    return sys.executable


DEFAULT_LAYA_PYTHON = _detect_default_laya_python()
DEFAULT_LAYA_MODEL = os.environ.get('LAYA_MODEL_DIR') or os.path.join(_REPO_ROOT, 'models', 'laya_detector')
LAYA_BRIDGE_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'laya_bridge.py')
os.environ.setdefault('HF_HOME', DEFAULT_CACHE)
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
warnings.filterwarnings('ignore', category=FutureWarning)

MODEL_SPECS = [
    ('zhv3', 'yuchuantian/AIGC_detector_zhv3', 'softmax'),
    ('short', 'yuchuantian/AIGC_detector_zhv3short', 'softmax'),
    ('anx', 'AnxForever/chinese-ai-detector-bert', 'softmax'),
    ('xiaoyu', 'ronghua/xiaoyu-chinese-ai-detect', 'sigmoid'),
]

_ENGINES = {}
_QWEN_SCORERS = {}


def compute_lexical_metrics(text: str) -> dict:
    """Compute PaperYY-calibrated Chinese lexical repetition metrics (bTTR, rep_bg, length)."""
    t = (text or '').strip()
    cn = re.findall(r'[\u4e00-\u9fff]', t)
    n_cn = len(cn)
    if n_cn < 2:
        return {'tot_len': len(t), 'cn_len': n_cn, 'bttr': 1.0, 'rep_bg': 0.0, 'over_chunk': len(t) > 198}
    bg = [cn[i] + cn[i + 1] for i in range(n_cn - 1)]
    cnt = Counter(bg)
    bttr = round(len(set(bg)) / len(bg), 3)
    rep_bg = round(sum(v for v in cnt.values() if v >= 2) / len(bg), 3)
    return {
        'tot_len': len(t),
        'cn_len': n_cn,
        'bttr': bttr,
        'rep_bg': rep_bg,
        'over_chunk': len(t) > 198,
    }


class QwenPPLScorer:
    """Lazy-loaded local Qwen2.5-0.5B Base perplexity scorer (PaperYY inverse proxy, AUC=0.855)."""
    def __init__(self, cache_dir=None, offline=True):
        if cache_dir:
            os.environ['HF_HOME'] = cache_dir
        if offline:
            os.environ['HF_HUB_OFFLINE'] = '1'
        else:
            os.environ.pop('HF_HUB_OFFLINE', None)

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        base_dir = cache_dir or os.environ.get('HF_HOME', DEFAULT_CACHE)
        snaps = glob.glob(os.path.join(base_dir, '**', 'models--Qwen--Qwen2.5-0.5B', 'snapshots', '*'), recursive=True)
        model_ref = snaps[0] if snaps else 'Qwen/Qwen2.5-0.5B'
        kw = {'local_files_only': offline}
        self.tok = AutoTokenizer.from_pretrained(model_ref, **kw)
        self.mdl = AutoModelForCausalLM.from_pretrained(model_ref, **kw).eval()

    def score_ppl(self, text: str, top_k: int = 0):
        t = (text or '').strip()
        if not t:
            return (0.0, []) if top_k else 0.0
        ids = self.tok(t, return_tensors='pt', truncation=True, max_length=1024).input_ids
        if ids.shape[1] < 3:
            return (0.0, []) if top_k else 0.0
        with self.torch.no_grad():
            logits = self.mdl(ids).logits[0, :-1, :]
            targets = ids[0, 1:]
            nlls = -self.torch.log_softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
        ppl = round(math.exp(nlls.mean().item()), 1)
        if not top_k:
            return ppl
        pairs = sorted(
            [(round(nlls[j].item(), 1), self.tok.decode([targets[j].item()])) for j in range(len(targets))],
            reverse=True,
        )
        return ppl, pairs[:top_k]


def get_qwen_scorer(cache_dir=None, offline=True) -> QwenPPLScorer:
    key = (cache_dir or DEFAULT_CACHE, bool(offline))
    if key not in _QWEN_SCORERS:
        _QWEN_SCORERS[key] = QwenPPLScorer(cache_dir=cache_dir, offline=offline)
    return _QWEN_SCORERS[key]


def evaluate_paperyy_gate(tot_len: int, bttr: float, bppl: float, laya_solo: float, anx: float, xiaoyu: float) -> tuple:
    """
    PaperYY 4-gate calibrated hard check (verified 96.5%->16.9% full-paper, R5 6.0% 0% red):
      - len <= 198 (防 PaperYY 中途切段破坏 bTTR/bPPL)
      - bPPL <= 38.0 (Qwen2.5-0.5B Base 困惑度；>56 实测 23/23=100% 锁红)
      - bTTR <= 0.825 (自然词表复现，关闭同义词轮换)
      - Laya_solo <= 22.0 & Anx <= 5.0 & Xiaoyu <= 15.0 (去大模型评论文句式)
    Note: deliberately ignores zhv3 because zhv3 false-positives low-bPPL human prose.
    Returns (passed: bool, tier: 'low'|'mid'|'high', flags: list[str]).
    """
    flags = []
    if tot_len > 198:
        flags.append(f'LEN({tot_len})')
    if bppl > 38.0:
        flags.append(f'PPL({bppl:.1f})')
    if bttr > 0.825:
        flags.append(f'TTR({bttr:.3f})')
    if laya_solo is not None and laya_solo > 22.0:
        flags.append(f'LAYA({laya_solo:.0f})')
    if anx > 5.0:
        flags.append(f'ANX({anx:.0f})')
    if xiaoyu > 15.0:
        flags.append(f'XY({xiaoyu:.0f})')

    if not flags:
        return True, 'low', flags
    # Hard red triggers verified across R2-R5 + Full-v1/v2
    if bppl > 55.0 or (bppl > 45.0 and bttr > 0.84) or (laya_solo is not None and laya_solo >= 45.0 and bppl > 38.0) or (bttr > 0.88 and bppl > 42.0):
        return False, 'high', flags
    return False, 'mid', flags


class EnsembleAIGCEngine:
    def __init__(self, cache_dir=None, offline=True, mode='ensemble', load_cb=None):
        if cache_dir:
            os.environ['HF_HOME'] = cache_dir
        if offline:
            os.environ['HF_HUB_OFFLINE'] = '1'
        else:
            os.environ.pop('HF_HUB_OFFLINE', None)

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.mode = mode
        specs = MODEL_SPECS if mode == 'ensemble' else MODEL_SPECS[:2]
        self.models = {}
        kw = {'local_files_only': offline}

        for idx, (key, mid, head) in enumerate(specs, 1):
            if load_cb:
                load_cb(idx, len(specs), key, mid)
            tok = AutoTokenizer.from_pretrained(mid, **kw)
            mdl = AutoModelForSequenceClassification.from_pretrained(mid, **kw).eval()
            self.models[key] = (tok, mdl, head)

    def _score_one(self, key: str, text: str):
        tok, mdl, head = self.models[key]
        # Xiaoyu V3.3 official sliding window for texts > 500 chars
        chunks = [text]
        if key == 'xiaoyu' and len(text) > 500:
            chunks = []
            step, win = 400, 500
            for start in range(0, len(text), step):
                seg = text[start:start + win]
                if len(seg) >= 40 or not chunks:
                    chunks.append(seg)
                if start + win >= len(text):
                    break

        probs = []
        logits_out = []
        with self.torch.no_grad():
            for seg in chunks:
                inp = tok(seg, return_tensors='pt', truncation=True, max_length=512)
                lg = mdl(**inp).logits[0]
                if head == 'sigmoid':
                    val = lg.squeeze().item()
                    p = self.torch.sigmoid(lg.squeeze()).item() * 100.0
                    logits_out.append(val)
                else:
                    p = self.torch.softmax(lg, dim=-1)[1].item() * 100.0
                    logits_out.append((lg[1] - lg[0]).item())
                probs.append(p)
        return round(sum(probs) / len(probs), 2), round(sum(logits_out) / len(logits_out), 3)

    def score_text(self, text: str):
        """Return multi-family scores, logits, risk tier, and overfit warning."""
        text = (text or '').strip()
        if not text:
            return {
                'zhv3': 0.0, 'short': 0.0, 'anx': 0.0, 'xiaoyu': 0.0,
                'fam_a': 0.0, 'fam_b': 0.0, 'fam_c': 0.0,
                'ens_mean': 0.0, 'ens_max': 0.0,
                'logit_v3': 0.0, 'logit_short': 0.0, 'logit_anx': 0.0, 'logit_xiaoyu': 0.0,
                'risk': 'low', 'overfit_warn': False, 'families_passed': 3,
            }

        p_v3, l_v3 = self._score_one('zhv3', text)
        p_sh, l_sh = self._score_one('short', text)
        fam_a = round(max(p_v3, p_sh), 2)

        if 'anx' in self.models and 'xiaoyu' in self.models:
            p_anx, l_anx = self._score_one('anx', text)
            p_xy, l_xy = self._score_one('xiaoyu', text)
            fam_b = p_anx
            fam_c = p_xy
            ens_mean = round((fam_a + fam_b + fam_c) / 3.0, 2)
            ens_max = round(max(fam_a, fam_b, fam_c), 2)
            overfit_warn = (fam_a < 20.0 and (fam_b >= 60.0 or fam_c >= 60.0))
            fam_pass = int(fam_a < 20.0) + int(fam_b < 30.0) + int(fam_c < 40.0)
            risk = classify_risk(fam_a, fam_b, fam_c)
        else:
            p_anx, l_anx = 0.0, 0.0
            p_xy, l_xy = 0.0, 0.0
            fam_b = fam_c = 0.0
            ens_mean = fam_a
            ens_max = fam_a
            overfit_warn = False
            fam_pass = 3 if fam_a < 20.0 else 0
            risk = 'high' if fam_a >= 60.0 else ('mid' if fam_a >= 20.0 else 'low')

        return {
            'zhv3': p_v3,
            'short': p_sh,
            'anx': p_anx,
            'xiaoyu': p_xy,
            'fam_a': fam_a,
            'fam_b': fam_b,
            'fam_c': fam_c,
            'ens_mean': ens_mean,
            'ens_max': ens_max,
            'logit_v3': l_v3,
            'logit_short': l_sh,
            'logit_anx': l_anx,
            'logit_xiaoyu': l_xy,
            'risk': risk,
            'overfit_warn': overfit_warn,
            'families_passed': fam_pass,
        }

    def diagnose_sentences(self, text: str, hot_thresh: float = 35.0):
        sents = split_sentences(text)
        base = self.score_text(text)
        out = []
        for idx, s in enumerate(sents, 1):
            sc = self.score_text(s)
            is_hot = (
                sc['fam_a'] >= min(hot_thresh, 25.0)
                or sc['anx'] >= hot_thresh
                or sc['xiaoyu'] >= max(hot_thresh, 50.0)
            )
            out.append({
                'idx': idx,
                'text': s,
                'len': len(s),
                'zhv3': sc['zhv3'],
                'short': sc['short'],
                'anx': sc['anx'],
                'xiaoyu': sc['xiaoyu'],
                'ens_mean': sc['ens_mean'],
                'hot': is_hot,
            })
        return {'base': base, 'sentences': out}

    def loo_clauses(self, text: str):
        base = self.score_text(text)
        units = split_clauses(text)
        items = []
        for i, u in enumerate(units):
            reduced = ''.join(units[:i] + units[i + 1:])
            sc = self.score_text(reduced) if reduced.strip() else self.score_text('')
            drop_v3 = round(base['zhv3'] - sc['zhv3'], 2)
            drop_sh = round(base['short'] - sc['short'], 2)
            drop_anx = round(base['anx'] - sc['anx'], 2)
            drop_xy = round(base['xiaoyu'] - sc['xiaoyu'], 2)
            drop_mean = round(base['ens_mean'] - sc['ens_mean'], 2)
            drop_logit = round(
                (base['logit_v3'] - sc['logit_v3'])
                + (base['logit_short'] - sc['logit_short'])
                + (base['logit_anx'] - sc['logit_anx'])
                + (base['logit_xiaoyu'] - sc['logit_xiaoyu']),
                3,
            )
            is_trigger = (
                drop_v3 >= 10.0 or drop_sh >= 10.0
                or drop_anx >= 12.0 or drop_xy >= 12.0
                or drop_logit >= 2.0
            )
            items.append({
                'idx': i + 1,
                'clause': u,
                'after_zhv3': sc['zhv3'],
                'after_short': sc['short'],
                'after_anx': sc['anx'],
                'after_xiaoyu': sc['xiaoyu'],
                'drop_zhv3': drop_v3,
                'drop_short': drop_sh,
                'drop_anx': drop_anx,
                'drop_xiaoyu': drop_xy,
                'drop_mean': drop_mean,
                'impact_score': drop_logit,
                'trigger': is_trigger,
            })
        return {'base': base, 'clauses': items}


def get_engine(cache_dir=None, offline=True, mode='ensemble', load_cb=None) -> EnsembleAIGCEngine:
    key = (cache_dir or DEFAULT_CACHE, bool(offline), mode)
    if key not in _ENGINES:
        _ENGINES[key] = EnsembleAIGCEngine(cache_dir=cache_dir, offline=offline, mode=mode, load_cb=load_cb)
    return _ENGINES[key]


def classify_risk(fam_a: float, fam_b: float, fam_c: float) -> str:
    """
    Calibrated 3-family cross-platform risk tier:
      - low  (三家族通杀绿标): Fam A < 20% AND Fam B (Anx) < 30% AND Fam C (Xiaoyu) < 40%
      - high (跨平台高危红标): Fam A >= 60% OR Fam B >= 60% OR Fam C >= 80%
      - mid  (单家族警戒橙标): everything else
    """
    if fam_a >= 60.0 or fam_b >= 60.0 or fam_c >= 80.0:
        return 'high'
    if fam_a < 20.0 and fam_b < 30.0 and fam_c < 40.0:
        return 'low'
    return 'mid'


def is_para_passed(sc: dict, threshold: float = 30.0, mode: str = 'ensemble') -> bool:
    if mode != 'ensemble':
        return sc['zhv3'] < threshold and sc['short'] < threshold
    # Default strict cross-family pass: Fam A <= min(threshold, 20), Fam B < threshold, Fam C < max(threshold, 40)
    t_a = min(threshold, 20.0)
    t_b = threshold
    t_c = min(max(threshold, 40.0), 45.0) if threshold >= 25.0 else threshold
    return sc['fam_a'] < t_a and sc['anx'] < t_b and sc['xiaoyu'] < t_c


def split_sentences(text: str):
    parts = [s.strip() for s in re.split(r'(?<=[。！？；])', text) if s.strip()]
    return parts if parts else ([text.strip()] if text.strip() else [])


def split_clauses(text: str):
    parts = re.split(r'([，。；：！？])', text)
    units = []
    for i in range(0, len(parts), 2):
        u = parts[i] + (parts[i + 1] if i + 1 < len(parts) else '')
        if u.strip():
            units.append(u)
    return units


def is_heading_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if s.startswith('#'):
        return True
    if len(s) <= 38 and not re.search(r'[。！？；]$', s):
        if re.match(r'^(摘要|Abstract|引言|绪论|结论|结语|致谢|参考文献|[一二三四五六七八九十]+、|（[一二三四五六七八九十]+）|\([一二三四五六七八九十]+\)|\d+(\.\d+)*[\s、．.])', s, re.I):
            return True
    return False


def is_metadata_or_cover_line(line: str) -> bool:
    s = line.strip()
    if len(s) <= 35 and re.match(r'^(题\s*目|学\s*院|专\s*业|学\s*号|姓\s*名|指\s*导\s*教\s*师|日\s*期|年\s*级)\s*[：:]', s):
        return True
    if re.match(r'^20\d{2}\s*年\s*\d{1,2}\s*月', s) and len(s) <= 18:
        return True
    if re.match(r'^20\d{2}[—\-–]20\d{2}\s*学年', s):
        return True
    if re.match(r'^《.*》\s*(课程)?论文$', s):
        return True
    return False


def parse_document(path: str = None, raw_text: str = None, filename: str = ''):
    """
    Parse .docx / .md / .txt or raw text into structured body paragraphs, headings, and citations.
    """
    lines = []
    if path:
        ext = os.path.splitext(path)[1].lower()
        if ext == '.docx':
            import docx
            d = docx.Document(path)
            lines = [p.text.strip() for p in d.paragraphs if p.text and p.text.strip()]
        else:
            with open(path, 'r', encoding='utf-8-sig', errors='replace') as f:
                lines = [l.strip() for l in f.read().splitlines() if l.strip()]
    elif raw_text is not None:
        lines = [l.strip() for l in raw_text.splitlines() if l.strip()]
    else:
        raise ValueError('Either path or raw_text must be provided.')

    body_lines = []
    ref_count = 0
    in_refs = False
    for l in lines:
        clean_l = re.sub(r'^#+\s*', '', l).strip()
        if not in_refs and re.match(r'^(参考文献|References)\s*$', clean_l, re.I):
            in_refs = True
            continue
        if in_refs:
            if re.match(r'^\[\d+\]', clean_l) or len(clean_l) > 8:
                ref_count += 1
            continue
        body_lines.append(l)

    body_paras = []
    headings = []
    title_seen = 0

    for l in body_lines:
        if l == '---' or re.match(r'^(\*\*)?关键词(\*\*)?\s*[：:]', l):
            continue
        if is_metadata_or_cover_line(l):
            continue

        if l.startswith('#') or is_heading_line(l):
            clean_h = re.sub(r'^#+\s*', '', l).strip()
            is_top_title = (l.startswith('# ') or (title_seen < 2 and clean_h.startswith('——')))
            if l.startswith('# ') or clean_h.startswith('——'):
                title_seen += 1
            headings.append({
                'text': clean_h,
                'len': len(clean_h),
                'is_top_title': is_top_title,
                'over_14': (len(clean_h) >= 15 and not is_top_title),
            })
            continue

        if not body_paras and len(l) <= 45 and not re.search(r'[。！？]$', l) and not re.match(r'^(\*\*)?摘要', l):
            headings.append({'text': l, 'len': len(l), 'is_top_title': True, 'over_14': False})
            continue

        cleaned = re.sub(r'^\*\*摘要\*\*[：:]', '摘要：', l)
        cleaned_no_prefix = re.sub(r'^摘要[：:]', '', cleaned)
        body_paras.append({
            'display': cleaned,
            'text': cleaned_no_prefix,
            'len': len(cleaned_no_prefix),
            'zh_len': len(re.findall(r'[\u4e00-\u9fff]', cleaned_no_prefix)),
        })

    all_body_str = '\n'.join(p['text'] for p in body_paras)
    seen_cits = []
    for m in re.finditer(r'\[([\d,\s\-–]+)\]', all_body_str):
        for num in re.findall(r'\d+', m.group(1)):
            n = int(num)
            if n not in seen_cits:
                seen_cits.append(n)
    expected = list(range(1, max(seen_cits) + 1)) if seen_cits else []
    cits_strict = (seen_cits == expected)

    return {
        'paragraphs': body_paras,
        'headings': headings,
        'long_headings': [h for h in headings if h['over_14']],
        'ref_count': ref_count,
        'citations': seen_cits,
        'citations_strict': cits_strict,
        'total_chars': sum(p['len'] for p in body_paras),
        'pure_zh_chars': sum(p['zh_len'] for p in body_paras),
    }


def run_laya_bridge(paragraphs, mode='full', sentences=False, laya_python=DEFAULT_LAYA_PYTHON, laya_model=DEFAULT_LAYA_MODEL):
    """Run Family D (Tsinghua Laya-ModernBERT 2048-token detector) via isolated E-drive venv."""
    if not (os.path.isfile(laya_python) and os.path.isdir(laya_model) and os.path.isfile(LAYA_BRIDGE_SCRIPT)):
        return None
    env = os.environ.copy()
    env['LAYA_MODEL_DIR'] = laya_model
    payload = json.dumps({'paragraphs': paragraphs, 'mode': mode, 'sentences': sentences}, ensure_ascii=False).encode('utf-8')
    proc = subprocess.run([laya_python, LAYA_BRIDGE_SCRIPT], input=payload, capture_output=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f'Laya bridge failed: {proc.stderr.decode("utf-8", errors="replace")[:400]}')
    return json.loads(proc.stdout.decode('utf-8'))


def scan_document(engine: EnsembleAIGCEngine, parsed: dict, threshold: float = 30.0, progress_cb=None, use_laya: bool = False, paperyy_mode: bool = False, cache_dir=None, offline: bool = True):
    paras = parsed['paragraphs']
    total = len(paras)
    results = []
    sum_v3 = sum_sh = sum_anx = sum_xy = sum_ens = 0.0
    total_len = 0
    low_cnt = mid_cnt = high_cnt = overfit_cnt = 0
    est_strict_num = 0.0
    est_pm_num = 0.0

    for idx, p in enumerate(paras, 1):
        sc = engine.score_text(p['text'])
        lex = compute_lexical_metrics(p['text'])
        ln = p['len']
        sum_v3 += sc['zhv3'] * ln
        sum_sh += sc['short'] * ln
        sum_anx += sc['anx'] * ln
        sum_xy += sc['xiaoyu'] * ln
        sum_ens += sc['ens_mean'] * ln
        total_len += ln

        passed = is_para_passed(sc, threshold=threshold, mode=engine.mode)
        if sc['overfit_warn']:
            overfit_cnt += 1

        # Family A (PaperMomo-like) estimate
        if sc['fam_a'] < 20.0:
            est_pm_num += ln * min(5.5, sc['fam_a'] * 0.25)
        elif sc['fam_a'] < 60.0:
            est_pm_num += ln * 25.0
        else:
            est_pm_num += ln * 100.0

        # Strict cross-platform (3-family worst-case aware) estimate
        if sc['risk'] == 'low':
            low_cnt += 1
            est_strict_num += ln * min(8.0, sc['ens_mean'] * 0.35)
        elif sc['risk'] == 'mid':
            mid_cnt += 1
            est_strict_num += ln * 35.0
        else:
            high_cnt += 1
            est_strict_num += ln * 92.0

        item = {
            'idx': idx,
            'len': ln,
            'zh_len': p['zh_len'],
            'bttr': lex['bttr'],
            'rep_bg': lex['rep_bg'],
            'over_chunk': lex['over_chunk'],
            'text': p['text'],
            'display': p['display'],
            **sc,
            'passed': passed,
        }
        results.append(item)
        if progress_cb:
            progress_cb(idx, total, item)

    w_v3 = round(sum_v3 / total_len, 2) if total_len else 0.0
    w_sh = round(sum_sh / total_len, 2) if total_len else 0.0
    w_anx = round(sum_anx / total_len, 2) if total_len else 0.0
    w_xy = round(sum_xy / total_len, 2) if total_len else 0.0
    w_ens = round(sum_ens / total_len, 2) if total_len else 0.0
    est_cross = round(est_strict_num / total_len, 1) if total_len else 0.0
    est_pm = round(est_pm_num / total_len, 1) if total_len else 0.0

    laya_doc_ai = None
    laya_doc_prop = None
    need_laya = use_laya or paperyy_mode
    if need_laya and paras:
        laya_res = run_laya_bridge([p['text'] for p in paras], mode='full', sentences=False)
        if laya_res:
            laya_doc_ai = laya_res['doc_prob_ai']
            laya_doc_prop = laya_res['doc_ai_prop']
            for r_item, l_item in zip(results, laya_res['paragraphs']):
                r_item['laya_solo'] = l_item['solo_ai']
                r_item['laya_ctx'] = l_item['ctx_tok']
                if not paperyy_mode and (r_item['laya_solo'] >= 45.0 or r_item['laya_ctx'] >= 50.0):
                    r_item['passed'] = False
                    if r_item['risk'] == 'low':
                        r_item['risk'] = 'mid'

    mean_bppl = None
    mean_bttr = round(sum(r['bttr'] for r in results) / total, 3) if total else 0.0
    est_paperyy = None
    if paperyy_mode and paras:
        qwen = get_qwen_scorer(cache_dir=cache_dir, offline=offline)
        bppl_sum = 0.0
        pyy_num = 0.0
        low_cnt = mid_cnt = high_cnt = 0
        for r_item in results:
            bp = qwen.score_ppl(r_item['text'])
            r_item['bppl'] = bp
            bppl_sum += bp
            ok, tier, flags = evaluate_paperyy_gate(
                r_item['len'], r_item['bttr'], bp, r_item.get('laya_solo'), r_item['anx'], r_item['xiaoyu']
            )
            r_item['passed'] = ok
            r_item['paperyy_tier'] = tier
            r_item['paperyy_flags'] = flags
            r_item['risk'] = tier
            if tier == 'low':
                low_cnt += 1
                # PaperYY assigns 0 weight to <40% green chunks
            elif tier == 'mid':
                mid_cnt += 1
                pyy_num += r_item['len'] * 30.0
            else:
                high_cnt += 1
                pyy_num += r_item['len'] * 96.0
        mean_bppl = round(bppl_sum / total, 1)
        est_paperyy = round(pyy_num / total_len, 1) if total_len else 0.0

    out_mode = 'paperyy' if paperyy_mode else ('four' if (use_laya and laya_doc_ai is not None) else engine.mode)
    return {
        'summary': {
            'mode': out_mode,
            'para_count': total,
            'total_chars': parsed['total_chars'],
            'pure_zh_chars': parsed['pure_zh_chars'],
            'weighted_zhv3': w_v3,
            'weighted_short': w_sh,
            'weighted_anx': w_anx,
            'weighted_xiaoyu': w_xy,
            'weighted_ensemble': w_ens,
            'mean_bttr': mean_bttr,
            'mean_bppl': mean_bppl,
            'laya_doc_ai': laya_doc_ai,
            'laya_doc_prop': laya_doc_prop,
            'estimated_paperyy_rate': est_paperyy,
            'estimated_cross_platform_rate': est_cross,
            'estimated_papermomo_rate': est_pm,
            'estimated_commercial_rate': est_paperyy if paperyy_mode else est_cross,
            'pass_count': sum(1 for r in results if r['passed']),
            'fail_count': sum(1 for r in results if not r['passed']),
            'overfit_count': overfit_cnt,
            'low_count': low_cnt,
            'mid_count': mid_cnt,
            'high_count': high_cnt,
            'threshold': threshold,
            'ref_count': parsed['ref_count'],
            'citations': parsed['citations'],
            'citations_strict': parsed['citations_strict'],
            'long_headings': parsed['long_headings'],
        },
        'paragraphs': results,
    }


def cmd_scan(args):
    paperyy_mode = (args.mode == 'paperyy')
    use_laya = (args.mode in ('four', 'paperyy')) or getattr(args, 'laya', False)
    eng_mode = 'ensemble' if args.mode in ('four', 'paperyy') else args.mode
    engine = get_engine(cache_dir=args.cache, offline=not args.online, mode=eng_mode)
    parsed = parse_document(path=args.file)
    report = scan_document(
        engine, parsed, threshold=args.threshold, use_laya=use_laya,
        paperyy_mode=paperyy_mode, cache_dir=args.cache, offline=not args.online
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    s = report['summary']
    print('=== 结构与合规核验 ===')
    print(f"正文段数: {s['para_count']} | 总字符: {s['total_chars']} | 纯中文字符: {s['pure_zh_chars']}")
    print(f"参考文献: {s['ref_count']} 条 | 引用顺序: {s['citations']} | 严格顺次: {s['citations_strict']}")
    print(f"内文长标题(>=15字): {len(s['long_headings'])} 个")
    for h in s['long_headings']:
        print(f"  [长标题 {h['len']}字] {h['text']}")

    if s['mode'] == 'paperyy':
        print('\n=== PaperYY 四重硬门控 (字数<=198 | bPPL<=38 | bTTR<=0.825 | Laya<=22 | Anx<=5 | 晓语<=15) ===')
        print(f"{'段号':<4} {'字数':>4} {'bTTR':>5} {'rep2':>4} {'bPPL':>5} {'L单%':>5} {'Anx%':>4} {'晓语%':>5} {'状态':<6} 告警/预览")
        print('-' * 106)
        over_56 = 0
        over_len = 0
        for r in report['paragraphs']:
            if r.get('bppl', 0) > 56.0:
                over_56 += 1
            if r['len'] > 198:
                over_len += 1
            st = 'PASS' if r['passed'] else ('HIGH!' if r['paperyy_tier'] == 'high' else 'MID')
            fl = ','.join(r.get('paperyy_flags', []))
            tail = f"[{fl}] {r['text'][:18]}" if fl else r['text'][:24]
            print(
                f"B{r['idx']:02d}  {r['len']:4d} {r['bttr']:5.3f} {r['rep_bg']:4.2f} {r.get('bppl',0):5.1f} "
                f"{r.get('laya_solo',0):5.1f} {r['anx']:4.1f} {r['xiaoyu']:5.1f} {st:<6} {tail}"
            )
        print('-' * 106)
        print(
            f"均值: bPPL={s['mean_bppl']:.1f} (>56死线={over_56}段) | bTTR={s['mean_bttr']:.3f} | "
            f"超198字防切片={over_len}段 | Anx={s['weighted_anx']:.1f}% | 晓语={s['weighted_xiaoyu']:.1f}% | "
            f"Laya全文={s['laya_doc_ai']:.1f}%"
        )
        print(
            f"PaperYY 绿区全过={s['pass_count']}/{s['para_count']} | 高危红={s['high_count']}段 | 中度橙={s['mid_count']}段 | "
            f"预估 PaperYY 总率~{s['estimated_paperyy_rate']:.1f}% (提示: 勿强压 zhv3<10%，易误杀低bPPL真人语体)"
        )
    elif s['mode'] == 'four':
        print('\n=== 四家族五模型硬门控 (A:zhv3/short<20 | B:Anx<30 | C:晓语<40 | D:Laya单<45 窗<50) ===')
        print(f"{'段号':<4} {'字数':>4} {'zhv3%':>5} {'shrt%':>5} {'Anx%':>5} {'晓语%':>5} {'L单%':>5} {'L窗%':>5} {'状态':<8} 预览")
        print('-' * 102)
        for r in report['paragraphs']:
            if r['passed']:
                st = 'PASS'
            elif r['overfit_warn']:
                st = 'OVERFIT!'
            elif r.get('laya_solo', 0) >= 60 or r.get('laya_ctx', 0) >= 60:
                st = 'LAYA!'
            elif r['risk'] == 'high':
                st = 'HIGH!'
            else:
                st = 'MID'
            print(
                f"B{r['idx']:02d}  {r['len']:4d} {r['zhv3']:5.1f} {r['short']:5.1f} "
                f"{r['anx']:5.1f} {r['xiaoyu']:5.1f} {r.get('laya_solo',0):5.1f} {r.get('laya_ctx',0):5.1f} "
                f"{st:<8} {r['text'][:20]}"
            )
        print('-' * 102)
        print(
            f"加权均值: zhv3={s['weighted_zhv3']:.1f}% | short={s['weighted_short']:.1f}% | "
            f"Anx={s['weighted_anx']:.1f}% | 晓语={s['weighted_xiaoyu']:.1f}% | "
            f"Laya全文={s['laya_doc_ai']:.1f}% (AI占比={s['laya_doc_prop']:.1f}%)"
        )
        print(
            f"四家族全绿={s['pass_count']}/{s['para_count']} | PaperPass类风险~{s['estimated_cross_platform_rate']:.1f}% | 过拟合告警={s['overfit_count']}段"
        )
    elif args.mode == 'ensemble':
        print('\n=== 三家族四模型集成硬门控 (A:zhv3/short<20% | B:Anx<30% | C:晓语<40%) ===')
        print(f"{'段号':<4} {'字数':>4} {'zhv3%':>6} {'shrt%':>6} {'Anx%':>6} {'晓语%':>6} {'状态':<8} 预览")
        print('-' * 92)
        for r in report['paragraphs']:
            if r['passed']:
                st = 'PASS'
            elif r['overfit_warn']:
                st = 'OVERFIT!'
            elif r['risk'] == 'high':
                st = 'HIGH!'
            else:
                st = 'MID'
            print(
                f"B{r['idx']:02d}  {r['len']:4d} {r['zhv3']:6.1f} {r['short']:6.1f} "
                f"{r['anx']:6.1f} {r['xiaoyu']:6.1f} {st:<8} {r['text'][:24]}"
            )
        print('-' * 92)
        print(
            f"加权均值: zhv3={s['weighted_zhv3']:.1f}% | short={s['weighted_short']:.1f}% | "
            f"Anx={s['weighted_anx']:.1f}% | 晓语={s['weighted_xiaoyu']:.1f}% | 三家族均={s['weighted_ensemble']:.1f}%"
        )
        print(
            f"跨平台综合风险: ~{s['estimated_cross_platform_rate']:.1f}% (单家族类PaperMomo: ~{s['estimated_papermomo_rate']:.1f}%) | "
            f"三家族全绿={s['pass_count']}/{s['para_count']} | 单家族过拟合告警={s['overfit_count']}段"
        )
    else:
        print(f"\n=== 快速双模型扫描 (家族A: zhv3 + short < {s['threshold']:.0f}%) ===")
        print(f"{'段号':<5} {'字数':>4} {'zhv3%':>7} {'short%':>7} {'状态':<6} 预览")
        print('-' * 78)
        for r in report['paragraphs']:
            st = 'PASS' if r['passed'] else ('HIGH!' if r['risk'] == 'high' else 'MID ')
            print(f"B{r['idx']:02d}  {r['len']:4d} {r['zhv3']:7.2f} {r['short']:7.2f} {st:<6} {r['text'][:30]}")
        print('-' * 78)
        print(f"加权均值: zhv3={s['weighted_zhv3']:.2f}% | short={s['weighted_short']:.2f}% | PASS={s['pass_count']}/{s['para_count']}")


def cmd_diagnose(args):
    paperyy_mode = (args.mode == 'paperyy')
    eng_mode = 'ensemble' if args.mode in ('four', 'paperyy') else args.mode
    engine = get_engine(cache_dir=args.cache, offline=not args.online, mode=eng_mode)
    parsed = parse_document(path=args.file)
    paras = parsed['paragraphs']
    qwen = get_qwen_scorer(cache_dir=args.cache, offline=not args.online) if paperyy_mode else None

    target_indices = []
    if args.paras:
        target_indices = [int(x.strip()) for x in args.paras.split(',') if x.strip().isdigit()]
    elif paperyy_mode:
        laya_res = run_laya_bridge([p['text'] for p in paras], mode='full', sentences=False)
        for i, p in enumerate(paras, 1):
            sc = engine.score_text(p['text'])
            lex = compute_lexical_metrics(p['text'])
            bp = qwen.score_ppl(p['text'])
            ls = laya_res['paragraphs'][i - 1]['solo_ai'] if laya_res else None
            ok, _, _ = evaluate_paperyy_gate(lex['tot_len'], lex['bttr'], bp, ls, sc['anx'], sc['xiaoyu'])
            if not ok:
                target_indices.append(i)
    else:
        for i, p in enumerate(paras, 1):
            sc = engine.score_text(p['text'])
            if not is_para_passed(sc, threshold=args.above, mode=eng_mode):
                target_indices.append(i)

    out = []
    for idx in target_indices:
        if 1 <= idx <= len(paras):
            txt = paras[idx - 1]['text']
            d = engine.diagnose_sentences(txt, hot_thresh=args.hot)
            d['para_idx'] = idx
            if paperyy_mode:
                lex = compute_lexical_metrics(txt)
                bp, top5 = qwen.score_ppl(txt, top_k=5)
                d['bttr'] = lex['bttr']
                d['bppl'] = bp
                d['top_high_nll'] = top5
                for s in d['sentences']:
                    s['bppl'] = qwen.score_ppl(s['text'])
            out.append(d)

    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    if not out:
        print('没有需要诊断的超标段落（全部已低于阈值）。')
        return
    for d in out:
        b = d['base']
        if paperyy_mode:
            hi_str = ', '.join(f"'{tk}'({v})" for v, tk in d.get('top_high_nll', []))
            print(f"\n=== B{d['para_idx']:02d} (bPPL={d['bppl']:.1f} | bTTR={d['bttr']:.3f} | Anx={b['anx']:.1f}% | 晓语={b['xiaoyu']:.1f}%) ===")
            print(f"  高惊奇词元 Top-5 (降 bPPL 优先替换): {hi_str}")
            for s in d['sentences']:
                tag = ' <-- HIGH-PPL!' if s.get('bppl', 0) > 75.0 else ''
                print(f"  S{s['idx']} [bPPL:{s.get('bppl',0):5.1f} Anx:{s['anx']:4.0f} 晓:{s['xiaoyu']:4.0f}]{tag} {s['text']}")
        else:
            print(f"\n=== B{d['para_idx']:02d} (v3={b['zhv3']:.1f}% | sh={b['short']:.1f}% | Anx={b['anx']:.1f}% | 晓语={b['xiaoyu']:.1f}%) ===")
            for s in d['sentences']:
                tag = ' <-- HOT!' if s['hot'] else ''
                print(f"  S{s['idx']} [v3:{s['zhv3']:4.0f} sh:{s['short']:4.0f} Anx:{s['anx']:4.0f} 晓:{s['xiaoyu']:4.0f}]{tag} {s['text']}")


def cmd_loo(args):
    eng_mode = 'ensemble' if args.mode in ('four', 'paperyy') else args.mode
    engine = get_engine(cache_dir=args.cache, offline=not args.online, mode=eng_mode)
    if args.text:
        txt = args.text
        title = '自定义文本'
    else:
        parsed = parse_document(path=args.file)
        paras = parsed['paragraphs']
        if not (1 <= args.para <= len(paras)):
            raise SystemExit(f'段号越界: {args.para}（共 {len(paras)} 段）')
        txt = paras[args.para - 1]['text']
        title = f'B{args.para:02d}'

    res = engine.loo_clauses(txt)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    b = res['base']
    print(f"=== {title} 三家族分句 LOO 遮蔽归因 | 基准: v3={b['zhv3']:.1f}% sh={b['short']:.1f}% Anx={b['anx']:.1f}% 晓语={b['xiaoyu']:.1f}% ===")
    for c in res['clauses']:
        mark = ' <<< 强拉高!' if c['trigger'] else ''
        print(
            f"  删#{c['idx']:02d} -> [v3:{c['after_zhv3']:4.0f} sh:{c['after_short']:4.0f} "
            f"Anx:{c['after_anx']:4.0f} 晓:{c['after_xiaoyu']:4.0f}] "
            f"(Δlogit={c['impact_score']:+5.2f}){mark} | {c['clause']}"
        )


def cmd_compare(args):
    paperyy_mode = (args.mode == 'paperyy')
    eng_mode = 'ensemble' if args.mode in ('four', 'paperyy') else args.mode
    engine = get_engine(cache_dir=args.cache, offline=not args.online, mode=eng_mode)
    items = []
    if args.file:
        with open(args.file, 'r', encoding='utf-8-sig') as f:
            blocks = [b.strip() for b in re.split(r'\r?\n\s*\r?\n', f.read()) if b.strip()]
        items = [(f'候选{i}', b) for i, b in enumerate(blocks, 1)]
    else:
        items = [(f'候选{i}', t) for i, t in enumerate(args.texts, 1)]

    rows = []
    if paperyy_mode and items:
        qwen = get_qwen_scorer(cache_dir=args.cache, offline=not args.online)
        laya_res = run_laya_bridge([t for _, t in items], mode='full', sentences=False)
        for idx, (name, txt) in enumerate(items):
            sc = engine.score_text(txt)
            lex = compute_lexical_metrics(txt)
            bp = qwen.score_ppl(txt)
            ls = laya_res['paragraphs'][idx]['solo_ai'] if laya_res else 0.0
            ok, tier, flags = evaluate_paperyy_gate(lex['tot_len'], lex['bttr'], bp, ls, sc['anx'], sc['xiaoyu'])
            rank_score = (0 if ok else 1000) + bp + ls * 0.6 + max(0.0, lex['bttr'] - 0.80) * 150 + max(0, lex['tot_len'] - 198) * 10
            rows.append({
                'name': name, 'len': lex['tot_len'], 'bttr': lex['bttr'], 'rep_bg': lex['rep_bg'],
                'bppl': bp, 'laya_solo': ls, 'passed': ok, 'tier': tier, 'flags': flags,
                'rank_score': round(rank_score, 2), **sc, 'preview': txt[:26]
            })
        rows.sort(key=lambda x: x['rank_score'])
    else:
        for name, txt in items:
            sc = engine.score_text(txt)
            rows.append({'name': name, 'len': len(txt), **sc, 'preview': txt[:32]})
        rows.sort(key=lambda x: (x['ens_max'], x['ens_mean']))

    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    if paperyy_mode:
        print(f"{'名称':<6} {'字数':>4} {'bTTR':>5} {'bPPL':>5} {'L单%':>5} {'Anx%':>4} {'晓语%':>5} {'门控':<5} 预览")
        print('-' * 88)
        for r in rows:
            st = 'PASS' if r['passed'] else ('HIGH' if r['tier'] == 'high' else 'MID ')
            print(
                f"{r['name']:<6} {r['len']:4d} {r['bttr']:5.3f} {r['bppl']:5.1f} {r['laya_solo']:5.1f} "
                f"{r['anx']:4.1f} {r['xiaoyu']:5.1f} {st:<5} {r['preview']}"
            )
    else:
        print(f"{'名称':<7} {'字数':>4} {'zhv3%':>6} {'shrt%':>6} {'Anx%':>6} {'晓语%':>6} {'风险':<5} 预览")
        print('-' * 86)
        for r in rows:
            print(
                f"{r['name']:<7} {r['len']:4d} {r['zhv3']:6.1f} {r['short']:6.1f} "
                f"{r['anx']:6.1f} {r['xiaoyu']:6.1f} {r['risk']:<5} {r['preview']}"
            )


def main():
    parser = argparse.ArgumentParser(description='中文论文白盒 AIGC 多家族 + PaperYY 四重门控离线探针 (v1.0.0)')
    parser.add_argument('--cache', default=DEFAULT_CACHE, help='HuggingFace 缓存目录（默认读取 AIGC_HF_CACHE / HF_HOME / ~/.cache/huggingface）')
    parser.add_argument('--online', action='store_true', help='允许联网拉取缺失模型')
    parser.add_argument(
        '--mode',
        choices=['ensemble', 'four', 'paperyy', 'fast'],
        default='ensemble',
        help='ensemble=三家族四模型(PaperMomo/PaperPass); four=四家族五模型(+Laya); paperyy=PaperYY四重硬门控(+Qwen2.5 bPPL/bTTR/Laya); fast=仅家族A',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_scan = sub.add_parser('scan', help='全篇多家族集成硬门控扫描')
    p_scan.add_argument('file', help='输入 .docx / .md / .txt 文件')
    p_scan.add_argument('--threshold', type=float, default=30.0, help='跨家族通过基准阈值（默认 30）')
    p_scan.add_argument('--laya', action='store_true', help='叠加家族 D（Laya 2048-token 长窗口，等同 --mode four）')
    p_scan.add_argument('--json', action='store_true', help='输出 JSON')
    p_scan.set_defaults(func=cmd_scan)

    p_diag = sub.add_parser('diagnose', help='句级多家族热点白盒诊断')
    p_diag.add_argument('file', help='输入 .docx / .md / .txt 文件')
    p_diag.add_argument('--paras', default='', help='指定段号，逗号分隔，如 1,14,24')
    p_diag.add_argument('--above', type=float, default=30.0, help='未指定段号时自动诊断未过三家族门控的段落')
    p_diag.add_argument('--hot', type=float, default=35.0, help='高热句子标红阈值')
    p_diag.add_argument('--json', action='store_true')
    p_diag.set_defaults(func=cmd_diagnose)

    p_loo = sub.add_parser('loo', help='分句级 Leave-One-Out 三家族遮蔽归因')
    p_loo.add_argument('file', nargs='?', help='输入文件路径')
    p_loo.add_argument('--para', type=int, default=1, help='段号（从 1 开始）')
    p_loo.add_argument('--text', default='', help='直接传入一段文本进行归因')
    p_loo.add_argument('--json', action='store_true')
    p_loo.set_defaults(func=cmd_loo)

    p_cmp = sub.add_parser('compare', help='多个改写候选一键三家族择优')
    p_cmp.add_argument('--file', default='', help='空行分隔的候选文本文件')
    p_cmp.add_argument('texts', nargs='*', help='命令行直接传入的多个候选段落')
    p_cmp.add_argument('--json', action='store_true')
    p_cmp.set_defaults(func=cmd_compare)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
