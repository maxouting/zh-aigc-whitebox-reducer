---
name: zh-aigc-whitebox-reducer
description: >-
  当用户需要对中文学术论文、课程论文或技术报告进行 AIGC 率检测、白盒归因诊断、
  降 AI 率改写或核验跨平台 AIGC 风险时使用本技能。基于本地离线四家族五模型集成
  （zhv3 + zhv3short + AnxForever-BERT + 晓语V3.3 + 清华 Laya-ModernBERT 2048-token 长窗口）
  叠加 PaperYY 专用四重硬门控（Qwen2.5-0.5B Base 困惑度 bPPL + 中文二字词不重复率 bTTR + 单段控长防切片 + Laya/Anx/晓语联合拦截），
  按目标检测平台分轨执行（PaperMomo / PaperPass 轨 vs PaperYY 轨），
  在零费用、保持正常学术可读性与引用真实性的前提下实现三平台全部稳定降率（实测 PaperMomo 93%->11.3%、PaperPass 27.78%->9.35% 0红、PaperYY 整篇 96.5%->16.9% / 微探针 6.0% 0红）。
---

# 中文论文白盒 AIGC 检测与跨平台双轨降率技能（PaperMomo/PaperPass + PaperYY 双轨版）

> **核心理念**：不同商业检测平台的判别机制存在本质分叉，甚至互相冲突——**用 PaperMomo/PaperPass 的去重复、强压 `zhv3 < 5%` 策略去打 PaperYY，反而会把困惑度拉高到 `bPPL > 56` 并被 PaperYY 100% 锁死 96%–98%**；而 PaperYY 喜爱的低困惑度自然词表复现文本（含真人手写原文 `27.8%`）又会被 `zhv3` 误杀至 `79%–99%`。
> 因此本技能采用 **先明目标平台、按双轨精准门控** 的全离线闭环：
> - **轨道 A（PaperMomo / PaperPass 轨，`--mode ensemble` / `--mode four`）**：四 BERT + 逐句诊断 + 分句 LOO + **单句级微创替换（严禁整段重写）**，实测 PaperMomo `93.0% → 11.3%`、PaperPass `27.78% → 9.35%（0% 红）`。
> - **轨道 B（PaperYY 专攻轨，`--mode paperyy`）**：**`Qwen2.5-0.5B Base bPPL ≤ 38` + `bTTR ≤ 0.825` + 单段 `≤ 198` 字防切片 + `Laya ≤ 22% / Anx ≤ 5% / 晓语 ≤ 15%`** 四重硬门控（**勿强压 `zhv3`**），配合平直低压缩线性语体彻底剥离大模型评论文骨架，实测 8 段微探针 `77.3% → 6.0%（0% 红）`、整篇论文 **`96.5% → 74.9% → 16.9%（-79.6%，20/31 段直通绿区）`**，且同一份稿件同步过 PaperPass `12%`！

---

## 一、环境与模型说明

1. **Python 依赖**：
   - 主引擎（四 BERT + `Qwen2.5-0.5B` Base PPL + GUI）：见 `requirements.txt`（`torch>=2.2`、`transformers>=4.44,<5`、`safetensors`、`python-docx`、`flask`）。
   - 家族 D 可选隔离环境（`laya_venv`）：见 `requirements-laya.txt`（`torch>=2.6`、`transformers>=5.0`），通过环境变量 `LAYA_PYTHON` / `LAYA_MODEL_DIR` 或默认目录 `./laya_venv` + `./models/laya_detector` 桥接。
2. **本地模型缓存**（可通过 `AIGC_HF_CACHE` / `HF_HOME` / `--cache` 指定，首次运行加 `--online` 自动拉取，之后默认纯离线）：
   - **家族 A（MPU-RoBERTa，贴合 PaperMomo）**：`yuchuantian/AIGC_detector_zhv3` + `yuchuantian/AIGC_detector_zhv3short`
   - **家族 B（独立 BERT-base-chinese，含 Gemini / DeepSeek 语料）**：`AnxForever/chinese-ai-detector-bert`（v11c）
   - **家族 C（独立中文 RoBERTa 单 logit）**：`ronghua/xiaoyu-chinese-ai-detect`（晓语 V3.3）
   - **家族 D（清华 Laya-ModernBERT 2,048-token 长窗口）**：`chengli-thu/laya-multilingual-zh-ai-detector`（经 [laya_bridge.py](./scripts/laya_bridge.py) 桥接；全文扫描须单换行 `\n` 拼接，避免 `\n\n` 双空行伪影）。
   - **PaperYY 困惑度主代理**：`Qwen/Qwen2.5-0.5B` Base（在 46 段整篇实测上与 PaperYY 呈强负相关 **`AUC = 0.855`**——困惑度越低越绿、`>56` 100% 锁红）。
   - （已证伪排除：`Hello-SimpleAI` 2023 老模型、`EEU/EEU-AIGC-Detector-mmBERT-v1`、`Qwen2.5 Binoculars` 比值与 `Fast-DetectGPT` 均已证伪不适用于 PaperYY，勿再用。）
3. **离线 CLI 探针引擎**：[aigc_probe.py](./scripts/aigc_probe.py)
   - `--mode ensemble`：三家族四模型（PaperMomo / PaperPass 默认主力）；
   - `--mode four`：四家族五模型（叠加 Laya 长窗口）；
   - **`--mode paperyy`**：**PaperYY 专用四重硬门控**（`Qwen2.5 bPPL` + `bTTR/rep2` + 198 字防切片 + `Laya/Anx/晓语`，支持 `scan` / `diagnose`（含逐句 `bPPL` 与 Top-5 高惊奇词元）/ `compare`）；
   - `--mode fast`：仅家族 A 快速初筛。
4. **离线桌面 GUI**：[aigc_gui_server.py](./scripts/aigc_gui_server.py)（Windows 下可用 [build_launcher.ps1](./scripts/build_launcher.ps1) 编译原生无黑框启动器）。
5. **完整实证档案**：[empirical-findings.md](./references/empirical-findings.md)。

---

## 二、硬性红线（绝不可违背）

1. **先问清目标检测平台再动刀**：不同平台优化方向不同（PaperMomo/PaperPass 走轨道 A；PaperYY 走轨道 B），开工前确认用户要交哪家报告。
2. **严禁破坏可读性或走违规偏门**：不插零宽字符/白字/转图；不造语序颠倒的“火星文”；改完必须符合导师审阅的正常学术书面表达。
3. **严禁篡改事实与文献**：统计数字、年份、文献标题、学者观点、公式术语和 `[1]`–`[N]` 引用标号及首次出现顺序必须 100% 保持真实准确。
4. **改写前必留备份；线上复测必锁绿段/黑段**：改写前先备份原稿至 `backup/`；线上报告已判安全（PaperPass 0% 黑段 / PaperYY `<40%` 绿段）的段落**字节级锁死一字不动**，只针对超标段外科手术。
5. **珍惜线上免费额度 & 去封面送测**：先在本地对应轨道压过门控线再送测；测 PaperYY 时务必**去掉纯封面元信息后再上传正文**（提交老师时仍用带完整封面的正式 `.docx`）。
6. **新论文人机协作黄金红线（第 3 轮实锤）**：如果用户自己写好了大白话粗稿（实测 `27.8%` 🟢），AI 仅允许做**极轻去重（`+0.0%`）**与**嵌入真实权威数据/文献（`+0.5%` → `28.3%` 🟢）**；**严禁对真人初稿做“标准 AI 学术润色”（实测瞬间暴涨 `+70.6%` 炸穿至 `98.4%` 🔴）！**

---

## 三、双轨实证改写铁律与避坑清单

### 轨道 A：PaperMomo / PaperPass 降率铁律（`--mode ensemble` / `--mode four`）
1. **严禁整段从头重写**：整段重写哪怕极其规范，四 BERT + Laya 都会瞬间飙至 `95%–100%`。**只做“逐句诊断 + 分句 LOO + 单句级微创替换”**，保留其余安全句一字不动。
2. **三层硬门控（防单句尖峰）**：改写后同时过段落级 + 逐单句级 + 相邻双句滑动窗；严禁 `OVERFIT!`（`zhv3 < 20%` 但 `Anx/晓语 ≥ 60%`）。
3. **去名物化 + 清除“AI 拟人科普口语”**：改掉四字名词串+万能虚动词（面临/赋能/掣肘/凸显/亟待），同时彻底清除 2025–2026 大模型科普口语（`说白了/说到底/更麻烦的是/老办法走不动了/怕背锅/把账算清`）与传统套话（`归根结底/不可否认/值得注意的是/由此可见/综上所述`）。
4. **拆散 2024+ 热词背诵串 & 章节小标题 ≤ 14 字**（主流平台对 `<15 字` 标题免检）。

### 轨道 B：PaperYY 专攻铁律（`--mode paperyy`，整篇 `96.5% → 16.9%` / R5 `6.0%` 实证）
> PaperYY 对低度疑似（`<40%`）**记 0 权重**；只要把整篇绝大多数段落压进 `<40%` 绿区，总率即跌破 15% 甚至进入个位数。

1. **铁律 1：低困惑度顺口法则（`Qwen2.5-0.5B bPPL ≤ 36–38`，最核心反直觉规律！）**：
   - PaperYY 重罚“刻意同义词替换/绕弯降重/硬造生僻搭配”产生的高困惑度文本：整篇 46 段实测 **`bPPL > 56` 的 23 段 100% 锁红（23/23 无一例外）**，全篇 `AUC = 0.855`（越低越绿）。
   - 用 `--mode paperyy diagnose` 抓出 `Top-5 高惊奇词元`（如罕见学者人名、生硬造词、过密术语串），换成高频平实的自然中文表达（保留精准引文号 `[N]` 即可立降 20–35 点 `bPPL`）。
2. **铁律 2：关闭大模型同义词轮换（`bTTR ≤ 0.822`，`rep2 ≥ 0.26`）**：
   - 真人写作会自然复用核心概念词（23/23 探针 100% 分离），大模型因 RLHF 反重复惩罚习惯每句换同义词（`bTTR ≥ 0.94`）。
   - 每段锁定 2–3 个核心高频四字词，自然复用 **4–5 次**，同时拉低 `bTTR` 与 `bPPL`。
3. **铁律 3：单段控长防切片（`150–196` 总字符，严禁超 198 字）**：
   - 超 200 字段落易被 PaperYY 中途切成两片，切完后单片 `bTTR` 与 `bPPL` 瞬间失守反弹 96%；控在 `155–196` 字可在 v2 实现 `31/31` 零切片。
4. **铁律 4：剥离大模型评论文骨架（`Laya_solo ≤ 20%` + `Anx ≤ 5%` + `晓语 ≤ 15%`）**：
   - **仅在旧 AI 骨架上塞重复词无效**；必须重写为平直低压缩线性句式，**严禁** `既不能…也不能…`、`一味…行不通，放任…也不符合…`、`并不只是…更关键的是…`、分号对称对比（`A…；B则…`）及三连排比。
   - **4 种已实证直通 `<40%` 绿区的自然学术写法**（交替混用防单调）：
     - **写法 1（硬数据/经典原文独立成段）**：将统计数字、原著或政策原句独立隔离，不混入大段 AI 评述（实测 `24.3%–32.7%` 🟢）；
     - **写法 2（权威锚点 + 平直一线现状 + 破立对策）**：`[权威文件/核心期刊研究]已经明确提出/指出…[引用]。目前…发展得很快/用得越来越多，但…还不够/存在明显不足…。按照…的要求，面对…不能…，而是应该…`（实测 `26.8%–36.0%` 🟢）；
     - **写法 3（背景锚点 + 平直综合）**：`放到今天…的背景下来看，…因为…把…落到…上，…才能…`（实测 `29.8%–35.2%` 🟢）；
     - **写法 4（直白进展-瓶颈线性陈述）**：`目前…已经发展得很快，但…短期内大概率还是会比较慢。在这种情况下，把…解决好，是…的关键问题。…只有把…解决好，…才能大规模应用。`（实测 `31.1%–39.1%` 🟢）。
   - **切勿在 PaperYY 轨强压 `zhv3 < 10%`**：`zhv3` 会把低 `bPPL` 真人手写段误杀到 `99.2%`，强压 `zhv3` 会把文本反向推回 PaperYY 98% 红区。

### 已证伪的无效/翻车偏方（双轨均禁用）
- 网传“碎短句 + 反问 + 剧烈突发性” → PaperYY 实测 **98.2%–98.3%**、Laya **98.65%**，双轨全翻车；
- 过度自媒体口语化 → 仅骗 `zhv3`，在 `Anx / 晓语 / PaperYY` 全军覆没；
- 仅改标点 / 机械同义词替换（推高 `bPPL`） / 生僻古文 / 多跳机翻回译 → 必翻车。

---

## 四、5 步双轨闭环执行 SOP

### 第 1 步：按目标平台选轨扫描基线
```bash
# 轨道 A：PaperMomo / PaperPass（三/四家族门控）
python scripts/aigc_probe.py --mode four scan "<论文路径>"

# 轨道 B：PaperYY（四重硬门控：len <= 198 + bPPL <= 38 + bTTR <= 0.825 + Laya/Anx/晓语）
python scripts/aigc_probe.py --mode paperyy scan "<论文路径>"
```

### 第 2 步：白盒热点诊断
```bash
# 轨道 A（定位高热句）
python scripts/aigc_probe.py diagnose "<论文路径>"

# 轨道 B（定位逐句 bPPL + Top-5 高惊奇词元）
python scripts/aigc_probe.py --mode paperyy diagnose "<论文路径>"
```

### 第 3 步：分句 LOO 遮蔽归因（轨道 A 顽固段必跑）
```bash
python scripts/aigc_probe.py loo "<论文路径>" --para <段号>
```

### 第 4 步：定点改写 + 候选择优 + 循环复检
```bash
# 轨道 A 择优
python scripts/aigc_probe.py compare --file "<候选.txt>"

# 轨道 B (PaperYY) 择优
python scripts/aigc_probe.py --mode paperyy compare --file "<候选.txt>"
```
循环直至本地对应轨道全过线（轨道 A 跨平台风险 `<15%` 且 `OVERFIT=0`；轨道 B `0` 段 `bPPL > 56`、`≥85%` 段落过四重门控、预估 PaperYY `<15%`）。

### 第 5 步：终稿结构核验与线上复测收口
1. 核验纯中文正文字数、`[1]`–`[N]` 严格顺次、Word 书签超链接及版面；
2. 测 PaperYY 务必去封面上传正文（交老师仍交完整封面版）；若线上偶有零星漏网段，**锁死全部已绿/0% 黑段一字不动**，只对漏网段复跑对应轨道门控单点收尾。
