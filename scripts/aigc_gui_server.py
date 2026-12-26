# -*- coding: utf-8 -*-
"""
中文论文 AIGC 白盒检测桌面 GUI 后端 + 内嵌现代离线前端（三家族四模型集成版）
搭配原生无黑框 EXE 启动器，以独立桌面窗口模式运行（Edge --app），
支持拖拽/选文件 (.docx/.md/.txt)、纯文本粘贴、实时进度扫描、
三家族四模型集成门控 + 单家族过拟合告警、句级热点诊断、
分句 LOO 遮蔽归因、沙盒改写秒测与离线 HTML 报告导出。
"""
import argparse
import os
import sys
import tempfile
import threading
import time
import uuid

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from flask import Flask, jsonify, request, Response, stream_with_context
import aigc_probe

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32 MB

STATE = {
    'engine_status': 'loading',  # loading | ready | error
    'engine_progress': '正在启动检测引擎...',
    'engine_error': '',
    'engine_started': False,
    'initial_file': '',
    'last_heartbeat': time.time(),
    'active_clients': 0,
    'seen_client': False,
    'shutdown_requested': False,
    'jobs': {},
}
_ENGINE_LOCK = threading.Lock()
_CLIENT_LOCK = threading.Lock()


def ensure_engine_loading():
    with _ENGINE_LOCK:
        if STATE['engine_started']:
            return
        STATE['engine_started'] = True
        threading.Thread(target=preload_engine, daemon=True).start()


def preload_engine():
    try:
        STATE['engine_progress'] = '正在加载推理框架 (PyTorch)...'
        def on_load(idx, total, key, _mid):
            STATE['engine_progress'] = f'正在加载三家族模型 ({idx}/{total}: {key})...'
        aigc_probe.get_engine(mode='ensemble', load_cb=on_load)
        STATE['engine_progress'] = '三家族四模型已就绪 (离线)'
        STATE['engine_status'] = 'ready'
    except Exception as e:
        STATE['engine_status'] = 'error'
        STATE['engine_error'] = str(e)


def run_scan_job(job_id: str, parsed: dict, filename: str, threshold: float):
    job = STATE['jobs'][job_id]
    try:
        while STATE['engine_status'] == 'loading':
            time.sleep(0.15)
        if STATE['engine_status'] == 'error':
            job['status'] = 'error'
            job['error'] = STATE['engine_error']
            return

        engine = aigc_probe.get_engine(mode='ensemble')
        job['status'] = 'running'
        job['total'] = len(parsed['paragraphs'])

        def on_prog(cur, total, _item):
            job['current'] = cur
            job['total'] = total

        report = aigc_probe.scan_document(engine, parsed, threshold=threshold, progress_cb=on_prog)
        report['filename'] = filename
        job['result'] = report
        job['status'] = 'done'
    except Exception as e:
        job['status'] = 'error'
        job['error'] = str(e)


def watchdog_loop(grace_sec: int = 18):
    start_t = time.time()
    while True:
        time.sleep(2.0)
        if STATE['shutdown_requested']:
            time.sleep(0.4)
            os._exit(0)
        with _CLIENT_LOCK:
            active = STATE['active_clients']
            seen = STATE['seen_client']
        if active > 0:
            STATE['last_heartbeat'] = time.time()
            continue
        idle = time.time() - STATE['last_heartbeat']
        if seen and idle > grace_sec:
            os._exit(0)
        if not seen and (time.time() - start_t) > 120:
            os._exit(0)


@app.route('/')
def index():
    with _CLIENT_LOCK:
        STATE['seen_client'] = True
    STATE['last_heartbeat'] = time.time()
    ensure_engine_loading()
    return Response(HTML_PAGE, mimetype='text/html; charset=utf-8')


@app.route('/api/events')
def api_events():
    def gen():
        with _CLIENT_LOCK:
            STATE['active_clients'] += 1
            STATE['seen_client'] = True
        STATE['last_heartbeat'] = time.time()
        try:
            yield 'event: hello\ndata: ok\n\n'
            while not STATE['shutdown_requested']:
                time.sleep(2.0)
                STATE['last_heartbeat'] = time.time()
                yield ': keepalive\n\n'
        except (GeneratorExit, BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            with _CLIENT_LOCK:
                STATE['active_clients'] = max(0, STATE['active_clients'] - 1)
            STATE['last_heartbeat'] = time.time()

    headers = {
        'Cache-Control': 'no-cache',
        'X-Accel-Buffering': 'no',
        'Connection': 'keep-alive',
    }
    return Response(stream_with_context(gen()), mimetype='text/event-stream', headers=headers)


@app.route('/api/status')
def api_status():
    STATE['last_heartbeat'] = time.time()
    if request.args.get('ping') != '1':
        with _CLIENT_LOCK:
            STATE['seen_client'] = True
        ensure_engine_loading()
    return jsonify({
        'engine_status': STATE['engine_status'],
        'engine_progress': STATE['engine_progress'],
        'engine_error': STATE['engine_error'],
        'initial_file': STATE['initial_file'],
    })


@app.route('/api/heartbeat', methods=['POST'])
def api_heartbeat():
    STATE['last_heartbeat'] = time.time()
    return jsonify({'ok': True})


@app.route('/api/shutdown', methods=['POST'])
def api_shutdown():
    STATE['shutdown_requested'] = True
    return jsonify({'ok': True})


@app.route('/api/scan_file', methods=['POST'])
def api_scan_file():
    STATE['last_heartbeat'] = time.time()
    threshold = float(request.form.get('threshold', '30'))
    f = request.files.get('file')
    if not f or not f.filename:
        return jsonify({'error': '未收到文件'}), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in ('.docx', '.md', '.txt'):
        return jsonify({'error': f'不支持的文件格式: {ext}（仅支持 .docx / .md / .txt）'}), 400

    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(suffix=ext)
        os.close(fd)
        f.save(tmp_path)
        parsed = aigc_probe.parse_document(path=tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    if not parsed['paragraphs']:
        return jsonify({'error': '未提取到有效正文段落，请检查文件内容'}), 400

    job_id = uuid.uuid4().hex[:10]
    STATE['jobs'][job_id] = {
        'status': 'queued',
        'current': 0,
        'total': len(parsed['paragraphs']),
        'filename': f.filename,
        'result': None,
        'error': '',
    }
    threading.Thread(target=run_scan_job, args=(job_id, parsed, f.filename, threshold), daemon=True).start()
    return jsonify({'job_id': job_id, 'total': len(parsed['paragraphs'])})


@app.route('/api/scan_path', methods=['POST'])
def api_scan_path():
    STATE['last_heartbeat'] = time.time()
    data = request.get_json(force=True)
    path = (data.get('path') or '').strip().strip('"')
    threshold = float(data.get('threshold', 30))
    if not path or not os.path.isfile(path):
        return jsonify({'error': f'文件不存在: {path}'}), 400
    parsed = aigc_probe.parse_document(path=path)
    if not parsed['paragraphs']:
        return jsonify({'error': '未提取到有效正文段落'}), 400
    job_id = uuid.uuid4().hex[:10]
    fname = os.path.basename(path)
    STATE['jobs'][job_id] = {
        'status': 'queued',
        'current': 0,
        'total': len(parsed['paragraphs']),
        'filename': fname,
        'result': None,
        'error': '',
    }
    threading.Thread(target=run_scan_job, args=(job_id, parsed, fname, threshold), daemon=True).start()
    return jsonify({'job_id': job_id, 'total': len(parsed['paragraphs'])})


@app.route('/api/scan_text', methods=['POST'])
def api_scan_text():
    STATE['last_heartbeat'] = time.time()
    data = request.get_json(force=True)
    text = (data.get('text') or '').strip()
    threshold = float(data.get('threshold', 30))
    if not text:
        return jsonify({'error': '请输入需要检测的文本'}), 400
    parsed = aigc_probe.parse_document(raw_text=text, filename='pasted.txt')
    if not parsed['paragraphs']:
        return jsonify({'error': '未提取到有效正文段落（注意：单句过短或纯标题会被忽略）'}), 400
    job_id = uuid.uuid4().hex[:10]
    STATE['jobs'][job_id] = {
        'status': 'queued',
        'current': 0,
        'total': len(parsed['paragraphs']),
        'filename': '直接粘贴文本',
        'result': None,
        'error': '',
    }
    threading.Thread(target=run_scan_job, args=(job_id, parsed, '直接粘贴文本', threshold), daemon=True).start()
    return jsonify({'job_id': job_id, 'total': len(parsed['paragraphs'])})


@app.route('/api/job/<job_id>')
def api_job(job_id):
    STATE['last_heartbeat'] = time.time()
    job = STATE['jobs'].get(job_id)
    if not job:
        return jsonify({'error': '任务不存在'}), 404
    return jsonify(job)


@app.route('/api/diagnose', methods=['POST'])
def api_diagnose():
    STATE['last_heartbeat'] = time.time()
    data = request.get_json(force=True)
    text = (data.get('text') or '').strip()
    if not text:
        return jsonify({'error': '空文本'}), 400
    engine = aigc_probe.get_engine(mode='ensemble')
    return jsonify(engine.diagnose_sentences(text, hot_thresh=35.0))


@app.route('/api/loo', methods=['POST'])
def api_loo():
    STATE['last_heartbeat'] = time.time()
    data = request.get_json(force=True)
    text = (data.get('text') or '').strip()
    if not text:
        return jsonify({'error': '空文本'}), 400
    engine = aigc_probe.get_engine(mode='ensemble')
    return jsonify(engine.loo_clauses(text))


@app.route('/api/score', methods=['POST'])
def api_score():
    STATE['last_heartbeat'] = time.time()
    data = request.get_json(force=True)
    text = (data.get('text') or '').strip()
    if not text:
        return jsonify({'error': '空文本'}), 400
    engine = aigc_probe.get_engine(mode='ensemble')
    sc = engine.score_text(text)
    sc['len'] = len(text)
    return jsonify(sc)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>中文论文 AIGC 三家族白盒体检仪</title>
<style>
  :root {
    --bg: #f4f6fb;
    --card: #ffffff;
    --border: #e5eaf3;
    --text: #1e293b;
    --muted: #64748b;
    --primary: #3b5bdb;
    --primary-hover: #2f4bc4;
    --primary-soft: #eef2ff;
    --green: #0ca678;
    --green-bg: #e6fcf5;
    --orange: #e67700;
    --orange-bg: #fff4e6;
    --red: #e03131;
    --red-bg: #fff5f5;
    --purple: #7048e8;
    --purple-bg: #f3f0ff;
    --radius: 14px;
    --shadow: 0 4px 18px rgba(15, 23, 42, 0.05);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Microsoft YaHei UI", "PingFang SC", "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.6;
    min-height: 100vh;
  }
  .topbar {
    position: sticky; top: 0; z-index: 50;
    background: rgba(255,255,255,0.92);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    padding: 12px 28px;
    display: flex; align-items: center; justify-content: space-between;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo {
    width: 36px; height: 36px; border-radius: 10px;
    background: linear-gradient(135deg, #3b5bdb, #15aabf);
    display: flex; align-items: center; justify-content: center;
    color: #fff; font-weight: 800; font-size: 15px;
    box-shadow: 0 4px 12px rgba(59,91,219,0.28);
  }
  .brand h1 { font-size: 17px; font-weight: 700; letter-spacing: 0.3px; }
  .brand small { display: block; font-size: 11px; color: var(--muted); }
  .top-right { display: flex; align-items: center; gap: 12px; }
  .engine-pill {
    display: inline-flex; align-items: center; gap: 7px;
    padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
    background: var(--orange-bg); color: var(--orange);
  }
  .engine-pill.ready { background: var(--green-bg); color: var(--green); }
  .engine-pill.error { background: var(--red-bg); color: var(--red); }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
  .btn {
    border: 1px solid var(--border); background: #fff; color: var(--text);
    padding: 7px 14px; border-radius: 9px; font-size: 13px; font-weight: 600;
    cursor: pointer; transition: all .15s; display: inline-flex; align-items: center; gap: 6px;
  }
  .btn:hover { background: #f8fafc; border-color: #cbd5e1; }
  .btn-primary { background: var(--primary); color: #fff; border-color: var(--primary); }
  .btn-primary:hover { background: var(--primary-hover); border-color: var(--primary-hover); }
  .btn-sm { padding: 4px 10px; font-size: 12px; border-radius: 7px; }
  .btn-danger { color: var(--red); border-color: #ffc9c9; }
  .btn-danger:hover { background: var(--red-bg); }

  .container { max-width: 1220px; margin: 24px auto; padding: 0 22px 60px; }

  .input-grid { display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; }
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: var(--radius); box-shadow: var(--shadow); padding: 22px;
  }
  .card-title { font-size: 15px; font-weight: 700; margin-bottom: 14px; display: flex; align-items: center; justify-content: space-between; }
  .dropzone {
    border: 2px dashed #c5d1e8; border-radius: 12px; padding: 36px 20px;
    text-align: center; background: #fafcff; cursor: pointer; transition: all .2s;
  }
  .dropzone:hover, .dropzone.dragover {
    border-color: var(--primary); background: var(--primary-soft);
  }
  .drop-icon {
    width: 52px; height: 52px; margin: 0 auto 12px; border-radius: 14px;
    background: var(--primary-soft); color: var(--primary);
    display: flex; align-items: center; justify-content: center; font-size: 24px; font-weight: 700;
  }
  .dropzone p { font-size: 14px; font-weight: 600; color: var(--text); }
  .dropzone span { display: block; margin-top: 5px; font-size: 12px; color: var(--muted); }
  textarea.paste-box {
    width: 100%; height: 150px; border: 1px solid var(--border); border-radius: 10px;
    padding: 12px; font-size: 13px; font-family: inherit; resize: vertical; outline: none;
    background: #fcfdff; color: var(--text);
  }
  textarea.paste-box:focus { border-color: var(--primary); background: #fff; }
  .paste-actions { margin-top: 10px; display: flex; align-items: center; justify-content: space-between; }
  .hint { font-size: 12px; color: var(--muted); }

  .progress-card { display: none; margin-top: 18px; }
  .prog-track { width: 100%; height: 10px; background: #e9eef8; border-radius: 99px; overflow: hidden; margin-top: 10px; }
  .prog-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #3b5bdb, #15aabf); transition: width .2s; }

  .dashboard { display: none; margin-top: 18px; }
  .dash-top { display: grid; grid-template-columns: 300px 1fr; gap: 18px; margin-bottom: 18px; }
  .gauge-card { display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; }
  .ring-wrap { position: relative; width: 152px; height: 152px; }
  .ring-wrap svg { transform: rotate(-90deg); width: 152px; height: 152px; }
  .ring-center {
    position: absolute; inset: 0; display: flex; flex-direction: column;
    align-items: center; justify-content: center;
  }
  .ring-num { font-size: 32px; font-weight: 800; line-height: 1.1; }
  .ring-lbl { font-size: 11px; color: var(--muted); margin-top: 3px; }
  .risk-badge {
    margin-top: 12px; padding: 4px 12px; border-radius: 999px; font-size: 12px; font-weight: 700;
  }
  .risk-low { background: var(--green-bg); color: var(--green); }
  .risk-mid { background: var(--orange-bg); color: var(--orange); }
  .risk-high { background: var(--red-bg); color: var(--red); }

  .metrics-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 14px; }
  .metric-box {
    background: #f8fafd; border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px;
  }
  .metric-box .k { font-size: 11px; color: var(--muted); }
  .metric-box .v { font-size: 19px; font-weight: 800; margin-top: 2px; }
  .metric-box .sub { font-size: 11px; color: var(--muted); margin-top: 2px; }

  .dist-bar { display: flex; height: 12px; border-radius: 99px; overflow: hidden; background: #edf2f7; margin: 10px 0 8px; }
  .dist-low { background: #12b886; }
  .dist-mid { background: #fab005; }
  .dist-high { background: #fa5252; }
  .dist-legend { display: flex; gap: 18px; font-size: 12px; color: var(--muted); flex-wrap: wrap; }
  .warn-banner {
    margin-top: 10px; padding: 10px 14px; border-radius: 9px; font-size: 12px;
    background: var(--orange-bg); color: #9c4a00; border: 1px solid #ffd8a8; display: none;
  }
  .overfit-banner {
    margin-top: 10px; padding: 10px 14px; border-radius: 9px; font-size: 12px;
    background: var(--purple-bg); color: #4c1d95; border: 1px solid #d0bfff; display: none;
  }

  .filter-bar {
    display: flex; align-items: center; justify-content: space-between;
    margin: 18px 0 12px; flex-wrap: wrap; gap: 10px;
  }
  .tabs { display: flex; gap: 6px; flex-wrap: wrap; }
  .tab {
    padding: 6px 13px; border-radius: 8px; font-size: 13px; font-weight: 600;
    border: 1px solid var(--border); background: #fff; color: var(--muted); cursor: pointer;
  }
  .tab.active { background: var(--primary); color: #fff; border-color: var(--primary); }

  .para-list { display: flex; flex-direction: column; gap: 12px; }
  .para-card {
    background: var(--card); border: 1px solid var(--border);
    border-left: 5px solid var(--green); border-radius: 12px;
    padding: 16px 18px; box-shadow: 0 2px 10px rgba(15,23,42,0.03);
  }
  .para-card.risk-mid { border-left-color: #f59f00; background: #fffdf8; }
  .para-card.risk-high { border-left-color: #fa5252; background: #fffafa; }
  .para-head {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 10px; flex-wrap: wrap; gap: 8px;
  }
  .para-meta { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
  .tag { font-size: 12px; font-weight: 700; padding: 2px 8px; border-radius: 6px; }
  .tag-idx { background: #edf2ff; color: var(--primary); }
  .tag-len { background: #f1f5f9; color: #475569; font-weight: 600; }
  .tag-overfit { background: var(--purple-bg); color: var(--purple); border: 1px solid #d0bfff; }
  .score-pill { font-size: 11.5px; font-weight: 700; padding: 2px 8px; border-radius: 6px; }
  .score-ok { background: var(--green-bg); color: var(--green); }
  .score-warn { background: var(--orange-bg); color: var(--orange); }
  .score-bad { background: var(--red-bg); color: var(--red); }

  .para-text { font-size: 14px; color: #1e293b; text-align: justify; line-height: 1.75; }
  .para-actions { display: flex; gap: 6px; }

  .drawer {
    margin-top: 12px; padding-top: 12px; border-top: 1px dashed #dce3f0;
    display: none;
  }
  .drawer.open { display: block; }
  .drawer-title { font-size: 12px; font-weight: 700; color: var(--primary); margin-bottom: 8px; display: flex; justify-content: space-between; }
  .sent-row {
    padding: 7px 10px; border-radius: 8px; margin-bottom: 6px; font-size: 13px;
    background: #f8fafc; border: 1px solid #eef2f7; display: flex; gap: 10px; align-items: flex-start;
  }
  .sent-row.hot { background: #fff0f0; border-color: #ffc9c9; }
  .sent-row.trigger { background: #fff3bf; border-color: #ffd43b; }
  .sent-badge {
    flex-shrink: 0; font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 5px;
    min-width: 175px; text-align: center; background: #e9ecef; color: #334155; font-family: Consolas, monospace;
  }
  .sent-row.hot .sent-badge { background: #fa5252; color: #fff; }
  .sent-row.trigger .sent-badge { background: #e67700; color: #fff; }

  .sandbox-area {
    width: 100%; min-height: 110px; border: 1px solid #cbd5e1; border-radius: 9px;
    padding: 10px 12px; font-size: 13.5px; font-family: inherit; line-height: 1.7;
  }
  .sandbox-bar { margin-top: 8px; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
  .toast {
    position: fixed; bottom: 24px; right: 24px; background: #1e293b; color: #fff;
    padding: 10px 18px; border-radius: 10px; font-size: 13px; font-weight: 600;
    box-shadow: 0 8px 24px rgba(0,0,0,0.2); opacity: 0; pointer-events: none; transition: opacity .25s; z-index: 99;
  }
  .toast.show { opacity: 1; }
  @media (max-width: 920px) {
    .input-grid, .dash-top { grid-template-columns: 1fr; }
    .metrics-grid { grid-template-columns: repeat(2, 1fr); }
  }
</style>
</head>
<body>

<div class="topbar">
  <div class="brand">
    <div class="logo">3F</div>
    <div>
      <h1>中文论文 AIGC 三家族白盒体检仪</h1>
      <small>三大独立家族四模型离线集成 (zhv3/short + AnxForever-BERT + 晓语V3.3) · 防单平台过拟合 · 0 费用</small>
    </div>
  </div>
  <div class="top-right">
    <div id="enginePill" class="engine-pill"><span class="dot"></span><span id="engineText">模型加载中...</span></div>
    <button class="btn" id="btnExport" style="display:none" onclick="exportHtmlReport()">导出报告</button>
    <button class="btn btn-danger" onclick="shutdownApp()">退出</button>
  </div>
</div>

<div class="container">
  <div class="input-grid" id="inputPanel">
    <div class="card">
      <div class="card-title">
        <span>1. 拖拽或选择论文文件</span>
        <span class="hint">支持 .docx / .md / .txt</span>
      </div>
      <div class="dropzone" id="dropzone" onclick="document.getElementById('fileInput').click()">
        <div class="drop-icon">↑</div>
        <p>点击选择文件，或将论文直接拖放到此处</p>
        <span>自动跳过封面、关键词与参考文献，逐段运行三家族跨平台门控与过拟合检测</span>
      </div>
      <input type="file" id="fileInput" accept=".docx,.md,.txt" style="display:none" onchange="handleFileSelect(event)" />
    </div>

    <div class="card">
      <div class="card-title">
        <span>2. 或直接粘贴论文段落秒测</span>
        <span class="hint">按空行自动分段</span>
      </div>
      <textarea id="pasteBox" class="paste-box" placeholder="把需要检测或刚改写好的中文段落粘贴到这里（可粘贴多段，按回车分段）..."></textarea>
      <div class="paste-actions">
        <span class="hint">三家族通杀线：家族A&lt;20% 且 Anx&lt;30% 且 晓语&lt;40%</span>
        <button class="btn btn-primary" onclick="startTextScan()">开始三家族体检</button>
      </div>
    </div>
  </div>

  <div class="card progress-card" id="progressCard">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <strong id="progLabel">正在运行三家族四模型扫描...</strong>
      <span id="progCount" style="font-size:13px;color:var(--primary);font-weight:700;">0 / 0</span>
    </div>
    <div class="prog-track"><div class="prog-fill" id="progFill"></div></div>
  </div>

  <div class="dashboard" id="dashboard">
    <div class="dash-top">
      <div class="card gauge-card">
        <div style="font-size:12px;color:var(--muted);margin-bottom:8px;max-width:260px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" id="docName">-</div>
        <div class="ring-wrap">
          <svg viewBox="0 0 120 120">
            <circle cx="60" cy="60" r="50" fill="none" stroke="#e9eef8" stroke-width="11"></circle>
            <circle id="ringArc" cx="60" cy="60" r="50" fill="none" stroke="#0ca678" stroke-width="11"
                    stroke-linecap="round" stroke-dasharray="314.16" stroke-dashoffset="314.16"></circle>
          </svg>
          <div class="ring-center">
            <div class="ring-num" id="ringNum">0.0%</div>
            <div class="ring-lbl">跨平台综合AI风险</div>
          </div>
        </div>
        <div class="risk-badge risk-low" id="riskBadge">低风险 · 三家族稳过</div>
        <div class="hint" id="pmSub" style="margin-top:6px;">单家族(类PaperMomo): -</div>
      </div>

      <div class="card">
        <div class="card-title">
          <span>三家族独立指标与结构体检</span>
          <span class="hint">三家族全绿才算跨平台安全，杜绝单平台过拟合</span>
        </div>
        <div class="metrics-grid">
          <div class="metric-box">
            <div class="k">家族 A · zhv3 / short</div>
            <div class="v" id="mFamA">-</div>
            <div class="sub">MPU-RoBERTa (类PaperMomo)</div>
          </div>
          <div class="metric-box">
            <div class="k">家族 B · AnxForever</div>
            <div class="v" id="mFamB">-</div>
            <div class="sub">独立BERT (含Gemini/DS语料)</div>
          </div>
          <div class="metric-box">
            <div class="k">家族 C · 晓语 V3.3</div>
            <div class="v" id="mFamC">-</div>
            <div class="sub">严格RoBERTa (类PaperYY趋势)</div>
          </div>
          <div class="metric-box">
            <div class="k">三家族全绿 / 正文字数</div>
            <div class="v" id="mPass">-</div>
            <div class="sub" id="mMeta">-</div>
          </div>
        </div>

        <div class="dist-bar">
          <div class="dist-low" id="barLow" style="width:100%"></div>
          <div class="dist-mid" id="barMid" style="width:0%"></div>
          <div class="dist-high" id="barHigh" style="width:0%"></div>
        </div>
        <div class="dist-legend" id="distLegend"></div>
        <div class="overfit-banner" id="overfitBanner"></div>
        <div class="warn-banner" id="warnBanner"></div>
      </div>
    </div>

    <div class="filter-bar">
      <div class="tabs">
        <button class="tab active" data-filter="all" onclick="setFilter('all', this)">全部段落</button>
        <button class="tab" data-filter="fail" onclick="setFilter('fail', this)">未过三家族门控</button>
        <button class="tab" data-filter="overfit" onclick="setFilter('overfit', this)">过拟合隐患段</button>
        <button class="tab" data-filter="high" onclick="setFilter('high', this)">跨平台高危段</button>
        <button class="tab" data-filter="pass" onclick="setFilter('pass', this)">三家族全绿</button>
      </div>
      <div style="display:flex;gap:8px;">
        <button class="btn btn-sm" onclick="copyFailedParas()">一键复制未达标段落</button>
      </div>
    </div>

    <div class="para-list" id="paraList"></div>
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
let CURRENT_REPORT = null;
let CURRENT_FILTER = 'all';

function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2400);
}

function esc(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function scoreClass(val, okMax, badMin) {
  if (val >= badMin) return 'score-bad';
  if (val >= okMax) return 'score-warn';
  return 'score-ok';
}

async function pollStatus() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    const pill = document.getElementById('enginePill');
    const txt = document.getElementById('engineText');
    if (d.engine_status === 'ready') {
      pill.className = 'engine-pill ready';
      txt.textContent = d.engine_progress || '三家族四模型已就绪 (离线)';
      if (d.initial_file && !window.__initTriggered) {
        window.__initTriggered = true;
        startPathScan(d.initial_file);
      }
    } else if (d.engine_status === 'error') {
      pill.className = 'engine-pill error';
      txt.textContent = '模型加载失败';
      showToast('模型加载失败: ' + d.engine_error);
    } else {
      txt.textContent = d.engine_progress || '正在加载三家族模型...';
      setTimeout(pollStatus, 500);
    }
  } catch (e) {
    setTimeout(pollStatus, 900);
  }
}

let __shuttingDown = false;
let __evtSource = null;
let __disconnectTimer = null;

function formatNetError(prefix, e) {
  const s = String(e || '');
  if (s.includes('Failed to fetch') || s.includes('NetworkError')) {
    return '本地检测引擎连接已断开，请关闭此窗口后重新双击启动';
  }
  return prefix + ': ' + s;
}

function connectEvents() {
  if (__shuttingDown) return;
  try {
    if (__evtSource) { __evtSource.close(); }
    const es = new EventSource('/api/events');
    __evtSource = es;
    es.onopen = () => {
      if (__disconnectTimer) { clearTimeout(__disconnectTimer); __disconnectTimer = null; }
      const pill = document.getElementById('enginePill');
      if (pill && pill.classList.contains('error') && !__shuttingDown) {
        pollStatus();
      }
    };
    es.onerror = () => {
      if (__shuttingDown) return;
      if (!__disconnectTimer) {
        __disconnectTimer = setTimeout(() => {
          if (__shuttingDown) return;
          fetch('/api/status').then(r => {
            if (r.ok) { __disconnectTimer = null; }
          }).catch(() => {
            const pill = document.getElementById('enginePill');
            const txt = document.getElementById('engineText');
            if (pill && txt) {
              pill.className = 'engine-pill error';
              txt.textContent = '后端连接已断开，请关闭重开';
            }
          });
        }, 5000);
      }
    };
  } catch (e) {}
}

connectEvents();
setInterval(() => {
  if (!__shuttingDown) fetch('/api/heartbeat', { method: 'POST' }).catch(() => {});
}, 10000);
document.addEventListener('visibilitychange', () => {
  if (!document.hidden && !__shuttingDown) {
    fetch('/api/heartbeat', { method: 'POST' }).catch(() => {});
  }
});

async function shutdownApp() {
  __shuttingDown = true;
  if (__evtSource) { try { __evtSource.close(); } catch (e) {} }
  try { await fetch('/api/shutdown', { method: 'POST' }); } catch (e) {}
  window.close();
  document.body.innerHTML = '<div style="padding:80px;text-align:center;color:#64748b;font-size:15px;">后台引擎已安全退出，可直接关闭此窗口。</div>';
}

const dz = document.getElementById('dropzone');
['dragenter','dragover'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add('dragover'); }));
['dragleave','drop'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove('dragover'); }));
dz.addEventListener('drop', e => { const f = e.dataTransfer.files[0]; if (f) uploadFile(f); });

function handleFileSelect(ev) {
  const f = ev.target.files[0];
  if (f) uploadFile(f);
  ev.target.value = '';
}

async function uploadFile(file) {
  const fd = new FormData();
  fd.append('file', file);
  fd.append('threshold', '30');
  showProgress('正在解析并运行三家族四模型扫描：' + file.name);
  try {
    const r = await fetch('/api/scan_file', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) { hideProgress(); showToast(d.error || '上传失败'); return; }
    pollJob(d.job_id);
  } catch (e) { hideProgress(); showToast(formatNetError('请求失败', e)); }
}

async function startPathScan(path) {
  showProgress('正在扫描拖入文件：' + path);
  try {
    const r = await fetch('/api/scan_path', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ path, threshold: 30 })
    });
    const d = await r.json();
    if (!r.ok) { hideProgress(); showToast(d.error || '读取失败'); return; }
    pollJob(d.job_id);
  } catch (e) { hideProgress(); showToast(formatNetError('读取失败', e)); }
}

async function startTextScan() {
  const text = document.getElementById('pasteBox').value.trim();
  if (!text) { showToast('请先粘贴需要检测的中文段落'); return; }
  showProgress('正在对粘贴文本运行三家族四模型白盒扫描...');
  try {
    const r = await fetch('/api/scan_text', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ text, threshold: 30 })
    });
    const d = await r.json();
    if (!r.ok) { hideProgress(); showToast(d.error || '扫描失败'); return; }
    pollJob(d.job_id);
  } catch (e) { hideProgress(); showToast(formatNetError('请求失败', e)); }
}

function showProgress(label) {
  document.getElementById('progressCard').style.display = 'block';
  document.getElementById('progLabel').textContent = label;
  document.getElementById('progCount').textContent = '准备中...';
  document.getElementById('progFill').style.width = '5%';
}
function hideProgress() { document.getElementById('progressCard').style.display = 'none'; }

async function pollJob(jobId) {
  try {
    const r = await fetch('/api/job/' + jobId);
    const j = await r.json();
    if (j.status === 'error') { hideProgress(); showToast('检测出错：' + j.error); return; }
    const total = Math.max(1, j.total || 1);
    const cur = j.current || 0;
    const pct = Math.max(6, Math.round(cur * 100 / total));
    document.getElementById('progCount').textContent = `${cur} / ${total} 段`;
    document.getElementById('progFill').style.width = pct + '%';

    if (j.status === 'done') {
      hideProgress();
      CURRENT_REPORT = j.result;
      renderReport(j.result);
    } else {
      setTimeout(() => pollJob(jobId), 300);
    }
  } catch (e) { hideProgress(); showToast('轮询异常: ' + e); }
}

function renderReport(rep) {
  const s = rep.summary;
  document.getElementById('dashboard').style.display = 'block';
  document.getElementById('btnExport').style.display = 'inline-flex';
  document.getElementById('docName').textContent = rep.filename || '检测结果';

  const est = s.estimated_cross_platform_rate;
  const circ = 314.16;
  const arc = document.getElementById('ringArc');
  arc.style.strokeDashoffset = circ * (1 - Math.min(100, est) / 100);
  const badge = document.getElementById('riskBadge');
  const numEl = document.getElementById('ringNum');
  numEl.textContent = est.toFixed(1) + '%';
  document.getElementById('pmSub').textContent = `单家族(类PaperMomo)预估: ~${s.estimated_papermomo_rate.toFixed(1)}%`;

  if (est <= 15) {
    arc.style.stroke = '#0ca678'; numEl.style.color = '#0ca678';
    badge.className = 'risk-badge risk-low'; badge.textContent = '低风险 · 三家族跨平台稳过';
  } else if (est <= 35) {
    arc.style.stroke = '#f59f00'; numEl.style.color = '#e67700';
    badge.className = 'risk-badge risk-mid'; badge.textContent = '中风险 · 建议精修未达标段';
  } else {
    arc.style.stroke = '#fa5252'; numEl.style.color = '#e03131';
    badge.className = 'risk-badge risk-high'; badge.textContent = '高风险 · 跨平台极易超标';
  }

  document.getElementById('mFamA').textContent = `${s.weighted_zhv3.toFixed(1)}% / ${s.weighted_short.toFixed(1)}%`;
  document.getElementById('mFamB').textContent = `${s.weighted_anx.toFixed(1)}%`;
  document.getElementById('mFamC').textContent = `${s.weighted_xiaoyu.toFixed(1)}%`;
  document.getElementById('mPass').textContent = `${s.pass_count} / ${s.para_count}`;
  const citTxt = s.citations.length ? `引用${s.citations.length}处(${s.citations_strict?'顺次对':'乱序!'})` : '无角标';
  document.getElementById('mMeta').textContent = `纯中文 ${s.pure_zh_chars.toLocaleString()} 字 · ${citTxt}`;

  const tot = Math.max(1, s.para_count);
  document.getElementById('barLow').style.width = (s.low_count * 100 / tot) + '%';
  document.getElementById('barMid').style.width = (s.mid_count * 100 / tot) + '%';
  document.getElementById('barHigh').style.width = (s.high_count * 100 / tot) + '%';
  document.getElementById('distLegend').innerHTML = `
    <span><strong style="color:#0ca678">● 三家族全绿：</strong>${s.low_count} 段</span>
    <span><strong style="color:#e67700">● 橙标警戒：</strong>${s.mid_count} 段</span>
    <span><strong style="color:#e03131">● 红标高危：</strong>${s.high_count} 段</span>
    <span><strong style="color:#7048e8">● 单家族过拟合隐患：</strong>${s.overfit_count} 段</span>
  `;

  const ob = document.getElementById('overfitBanner');
  if (s.overfit_count > 0) {
    ob.style.display = 'block';
    ob.innerHTML = `<strong>⚠ 单家族过拟合告警：</strong>检测到 <b>${s.overfit_count}</b> 个段落骗过了家族A (zhv3/PaperMomo &lt;20%)，但被独立现代检测器 (AnxForever / 晓语V3.3) 判为 ≥60% 高危！常见诱因为“大模型科普口语腔/比喻金句”，请切换至「过拟合隐患段」改写为平实学术叙述。`;
  } else {
    ob.style.display = 'none';
  }

  const wb = document.getElementById('warnBanner');
  if (s.long_headings && s.long_headings.length > 0) {
    wb.style.display = 'block';
    wb.innerHTML = `<strong>⚠ 长标题风险提示：</strong>检测到 ${s.long_headings.length} 个 ≥15 字的内文章节标题（建议精简到 14 字以内自动免检）：`
      + s.long_headings.map(h => `「${esc(h.text)}」(${h.len}字)`).join('、');
  } else {
    wb.style.display = 'none';
  }

  renderParaList();
}

function setFilter(f, btn) {
  CURRENT_FILTER = f;
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderParaList();
}

function renderParaList() {
  if (!CURRENT_REPORT) return;
  const list = document.getElementById('paraList');
  const paras = CURRENT_REPORT.paragraphs.filter(p => {
    if (CURRENT_FILTER === 'fail') return !p.passed;
    if (CURRENT_FILTER === 'overfit') return p.overfit_warn;
    if (CURRENT_FILTER === 'high') return p.risk === 'high';
    if (CURRENT_FILTER === 'pass') return p.passed;
    return true;
  });

  if (!paras.length) {
    list.innerHTML = '<div class="card" style="text-align:center;color:var(--muted);">当前筛选条件下没有段落。</div>';
    return;
  }

  list.innerHTML = paras.map(p => `
    <div class="para-card risk-${p.risk}" id="pcard-${p.idx}">
      <div class="para-head">
        <div class="para-meta">
          <span class="tag tag-idx">B${String(p.idx).padStart(2,'0')}</span>
          <span class="tag tag-len">${p.len} 字</span>
          <span class="score-pill ${scoreClass(p.zhv3, 20, 60)}">zhv3: ${p.zhv3.toFixed(1)}%</span>
          <span class="score-pill ${scoreClass(p.short, 20, 60)}">short: ${p.short.toFixed(1)}%</span>
          <span class="score-pill ${scoreClass(p.anx, 30, 60)}">Anx: ${p.anx.toFixed(1)}%</span>
          <span class="score-pill ${scoreClass(p.xiaoyu, 40, 80)}">晓语: ${p.xiaoyu.toFixed(1)}%</span>
          ${p.overfit_warn ? '<span class="tag tag-overfit">过拟合隐患</span>' : ''}
        </div>
        <div class="para-actions">
          <button class="btn btn-sm" onclick="runDiagnose(${p.idx})">句级诊断</button>
          <button class="btn btn-sm" onclick="runLOO(${p.idx})">三家族 LOO</button>
          <button class="btn btn-sm" onclick="openSandbox(${p.idx})">改写试测</button>
        </div>
      </div>
      <div class="para-text">${esc(p.display)}</div>
      <div class="drawer" id="drawer-${p.idx}"></div>
    </div>
  `).join('');
}

function getPara(idx) { return CURRENT_REPORT.paragraphs.find(x => x.idx === idx); }

async function runDiagnose(idx) {
  const p = getPara(idx);
  const dr = document.getElementById('drawer-' + idx);
  dr.classList.add('open');
  dr.innerHTML = '<div class="hint">正在跑三家族四模型句级热点诊断...</div>';
  try {
    const r = await fetch('/api/diagnose', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ text: p.text })
    });
    const d = await r.json();
    dr.innerHTML = `
      <div class="drawer-title">
        <span>句级三家族白盒热点诊断（格式：v3 / sh / Anx / 晓语；红色 = 任意家族高热病灶句）</span>
        <a href="javascript:void(0)" onclick="closeDrawer(${idx})" style="color:var(--muted)">收起</a>
      </div>
      ${d.sentences.map(s => `
        <div class="sent-row ${s.hot ? 'hot' : ''}">
          <span class="sent-badge">S${s.idx} ${s.zhv3.toFixed(0)}/${s.short.toFixed(0)}/${s.anx.toFixed(0)}/${s.xiaoyu.toFixed(0)}</span>
          <div>${esc(s.text)}</div>
        </div>
      `).join('')}
    `;
  } catch (e) { dr.innerHTML = '<div class="hint">诊断失败: ' + e + '</div>'; }
}

async function runLOO(idx) {
  const p = getPara(idx);
  const dr = document.getElementById('drawer-' + idx);
  dr.classList.add('open');
  dr.innerHTML = '<div class="hint">正在执行三家族分句级 Leave-One-Out 遮蔽归因（需 3–6 秒）...</div>';
  try {
    const r = await fetch('/api/loo', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ text: p.text })
    });
    const d = await r.json();
    dr.innerHTML = `
      <div class="drawer-title">
        <span>三家族分句 LOO 归因（删后分：v3 / sh / Anx / 晓；黄色 = 触发任意家族的强拉高短语）</span>
        <a href="javascript:void(0)" onclick="closeDrawer(${idx})" style="color:var(--muted)">收起</a>
      </div>
      ${d.clauses.map(c => `
        <div class="sent-row ${c.trigger ? 'trigger' : ''}">
          <span class="sent-badge">${c.after_zhv3.toFixed(0)}/${c.after_short.toFixed(0)}/${c.after_anx.toFixed(0)}/${c.after_xiaoyu.toFixed(0)}</span>
          <div>${esc(c.clause)} ${c.trigger ? `<strong style="color:#d9480f;font-size:12px;">（Δlogit ${c.impact_score>=0?'+':''}${c.impact_score.toFixed(2)} | Anx降${c.drop_anx.toFixed(1)}% 晓语降${c.drop_xiaoyu.toFixed(1)}%）</strong>` : ''}</div>
        </div>
      `).join('')}
    `;
  } catch (e) { dr.innerHTML = '<div class="hint">LOO 失败: ' + e + '</div>'; }
}

function openSandbox(idx) {
  const p = getPara(idx);
  const dr = document.getElementById('drawer-' + idx);
  dr.classList.add('open');
  dr.innerHTML = `
    <div class="drawer-title">
      <span>沙盒改写秒测（同时验证三大独立家族，既去官话名物化也去自媒体口语比喻，约 0.8 秒出新分）</span>
      <a href="javascript:void(0)" onclick="closeDrawer(${idx})" style="color:var(--muted)">收起</a>
    </div>
    <textarea class="sandbox-area" id="sb-${idx}">${esc(p.text)}</textarea>
    <div class="sandbox-bar">
      <div id="sb-res-${idx}" class="hint">原分：v3 ${p.zhv3.toFixed(1)}% | sh ${p.short.toFixed(1)}% | Anx ${p.anx.toFixed(1)}% | 晓语 ${p.xiaoyu.toFixed(1)}%</div>
      <div style="display:flex;gap:8px;">
        <button class="btn btn-sm" onclick="copySandbox(${idx})">复制改后文本</button>
        <button class="btn btn-sm btn-primary" onclick="testSandbox(${idx})">立即三家族重测</button>
      </div>
    </div>
  `;
}

async function testSandbox(idx) {
  const p = getPara(idx);
  const txt = document.getElementById('sb-' + idx).value.trim();
  const resEl = document.getElementById('sb-res-' + idx);
  resEl.innerHTML = '三家族测算中...';
  try {
    const r = await fetch('/api/score', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ text: txt })
    });
    const d = await r.json();
    resEl.innerHTML = `
      新分：
      <span class="score-pill ${scoreClass(d.zhv3,20,60)}">v3: ${d.zhv3.toFixed(1)}%</span>
      <span class="score-pill ${scoreClass(d.short,20,60)}">sh: ${d.short.toFixed(1)}%</span>
      <span class="score-pill ${scoreClass(d.anx,30,60)}">Anx: ${d.anx.toFixed(1)}%</span>
      <span class="score-pill ${scoreClass(d.xiaoyu,40,80)}">晓语: ${d.xiaoyu.toFixed(1)}%</span>
      ${d.overfit_warn ? '<span class="tag tag-overfit">仍过拟合</span>' : ''}
      <span class="hint" style="margin-left:4px;">${d.len} 字</span>
    `;
  } catch (e) { resEl.textContent = '测算失败: ' + e; }
}

function copySandbox(idx) {
  navigator.clipboard.writeText(document.getElementById('sb-' + idx).value).then(() => showToast('已复制改写后段落'));
}
function closeDrawer(idx) { document.getElementById('drawer-' + idx).classList.remove('open'); }

function copyFailedParas() {
  if (!CURRENT_REPORT) return;
  const fails = CURRENT_REPORT.paragraphs.filter(p => !p.passed);
  if (!fails.length) { showToast('全篇已通过三家族门控！'); return; }
  const out = fails.map(p => `[B${String(p.idx).padStart(2,'0')} | v3:${p.zhv3.toFixed(1)}% sh:${p.short.toFixed(1)}% Anx:${p.anx.toFixed(1)}% 晓语:${p.xiaoyu.toFixed(1)}%]\n${p.text}`).join('\n\n');
  navigator.clipboard.writeText(out).then(() => showToast(`已复制 ${fails.length} 个未达标段落`));
}

function exportHtmlReport() {
  if (!CURRENT_REPORT) return;
  const s = CURRENT_REPORT.summary;
  const rows = CURRENT_REPORT.paragraphs.map(p => `
    <div style="border-left:4px solid ${p.risk==='high'?'#e03131':p.risk==='mid'?'#f59f00':'#0ca678'};padding:10px 14px;margin:10px 0;background:#fff;border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,.05)">
      <div style="font-size:12px;color:#555;margin-bottom:5px;"><strong>B${String(p.idx).padStart(2,'0')}</strong> · ${p.len}字 · zhv3: <b>${p.zhv3.toFixed(1)}%</b> · short: <b>${p.short.toFixed(1)}%</b> · Anx: <b>${p.anx.toFixed(1)}%</b> · 晓语: <b>${p.xiaoyu.toFixed(1)}%</b> ${p.overfit_warn?'<span style="color:#7048e8;font-weight:700">[过拟合隐患]</span>':''}</div>
      <div style="font-size:14px;line-height:1.7;">${esc(p.display)}</div>
    </div>`).join('');
  const html = `<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8"><title>三家族AIGC体检报告 - ${esc(CURRENT_REPORT.filename)}</title></head><body style="font-family:'Microsoft YaHei',sans-serif;max-width:980px;margin:24px auto;background:#f5f7fb;padding:0 16px;"><h2>中文论文 AIGC 三家族白盒体检报告</h2><p>文件：${esc(CURRENT_REPORT.filename)} ｜ 纯中文：${s.pure_zh_chars}字 ｜ zhv3：<b>${s.weighted_zhv3}%</b> ｜ short：<b>${s.weighted_short}%</b> ｜ Anx：<b>${s.weighted_anx}%</b> ｜ 晓语：<b>${s.weighted_xiaoyu}%</b> ｜ 跨平台综合风险：<b>${s.estimated_cross_platform_rate}%</b> ｜ 三家族全绿：${s.pass_count}/${s.para_count}（过拟合隐患：${s.overfit_count}段）</p>${rows}</body></html>`;
  const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `AIGC三家族白盒报告_${(CURRENT_REPORT.filename || 'report').replace(/\.[^.]+$/, '')}.html`;
  a.click();
  showToast('已导出独立 HTML 报告');
}

pollStatus();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=18923)
    parser.add_argument('--file', default='')
    parser.add_argument('--no-watchdog', action='store_true')
    args = parser.parse_args()

    if args.file and os.path.isfile(args.file):
        STATE['initial_file'] = os.path.abspath(args.file)

    # Start Flask FIRST so the desktop window renders immediately (<0.4s);
    # defer heavy PyTorch + 4-model loading until right after the HTTP server is up.
    threading.Timer(0.6, ensure_engine_loading).start()
    if not args.no_watchdog:
        threading.Thread(target=watchdog_loop, daemon=True).start()

    import logging
    logging.getLogger('werkzeug').setLevel(logging.ERROR)
    app.run(host='127.0.0.1', port=args.port, debug=False, use_reloader=False, threaded=True)


if __name__ == '__main__':
    main()
