# zh-aigc-whitebox-reducer

**中文学术论文全离线白盒 AIGC 检测、归因诊断与跨平台双轨降率工具箱（CLI + 桌面 GUI + AI Agent Skill）**

基于本地离线 **四家族五检测模型集成** + **PaperYY 专用 `Qwen2.5-0.5B` 困惑度/词表/长度四重硬门控**，在 **零费用、100% 离线隐私保护、保持正常学术可读性与引用真实性** 的前提下，面向 PaperMomo、PaperPass 与 PaperYY 实现白盒定位与稳定降率。

---

## 实测跨平台降率结果

在同一篇 7,000 字中文硕士课程论文（真实文献 `[1]`–`[15]` 严格顺次、无零宽字符/隐藏字符等违规手段）上的跨平台实测数据（完整消融与 5 轮黑盒逆向档案见 [references/empirical-findings.md](./references/empirical-findings.md)）：

| 检测平台 | 优化轨道 | 改前基线 | 改后实测 | 说明 |
| --- | --- | :---: | :---: | --- |
| **PaperMomo** | 轨道 A（`--mode ensemble`） | `93.0%` | **`11.3%`** | 10/10 探针命中率 100% |
| **PaperPass** | 轨道 A（`--mode ensemble`） | `27.78%` | **`9.35%`**（加权 `5.38%`） | **0% 高度疑似**，29/32 段全黑 |
| **PaperYY（8 段纯 AI 微探针）** | 轨道 B（`--mode paperyy`） | `77.3%` | **`6.0%`** | **0% 高度疑似**，6/8 直通绿区（最低 `27.2%`） |
| **PaperYY（整篇实战 v2）** | 轨道 B（`--mode paperyy`） | `96.5%` | **`16.9%`**（**-79.6%**） | 31/31 零切片，20/31 绿区；**同稿测 PaperPass 仅 `12%`** |

---

## 核心架构与白盒发现

不同商业平台的判别机制存在本质分叉，甚至互相冲突——**用强压 `zhv3`、频繁换同义词的传统降 AI 策略去打 PaperYY，会把困惑度拉高到 `bPPL > 56` 并导致 PaperYY 100% 锁死 96%–98%**。本工具箱通过 **双轨分治** 解决这一矛盾：

### 1. 四家族五模型本地检测引擎
- **家族 A（MPU-RoBERTa，贴合 PaperMomo）**：`yuchuantian/AIGC_detector_zhv3` + `yuchuantian/AIGC_detector_zhv3short`
- **家族 B（独立 BERT-base-chinese，含 Gemini / DeepSeek 语料）**：`AnxForever/chinese-ai-detector-bert`（v11c）
- **家族 C（独立中文 RoBERTa 单 logit）**：`ronghua/xiaoyu-chinese-ai-detect`（晓语 V3.3）
- **家族 D（清华 Laya-ModernBERT 2,048-token 三头长窗口，可选隔离环境）**：`chengli-thu/laya-multilingual-zh-ai-detector`

### 2. PaperYY 专用四重硬门控（`--mode paperyy`）
经 5 轮控制变量探针 + 46 段整篇特征扫描验证：
1. **逆向困惑度门控（`Qwen/Qwen2.5-0.5B` Base，`bPPL ≤ 38.0`，全篇 `AUC = 0.855`）**：困惑度越低越绿；`bPPL > 56` 在实测中 `23/23 = 100%` 锁红。`diagnose` 子命令可直接标出逐句 `bPPL` 与 Top-5 高惊奇词元。
2. **中文二字词不重复率门控（`bTTR ≤ 0.825`）**：关闭大模型 RLHF 同义词轮换，自然复用核心概念词。
3. **单段控长防切片门控（`≤ 198` 总字符）**：避免 PaperYY 中途切段导致单片指标反弹。
4. **AI 骨架拦截（`Laya_solo ≤ 22%` & `Anx ≤ 5%` & `晓语 ≤ 15%`）**：彻底剥离评论文模板句式（且不强压易误杀真人的 `zhv3`）。

---

## 目录结构

```text
zh-aigc-whitebox-reducer/
├── SKILL.md                        # AI Agent Skill 定义（可直接装入 Antigravity / Claude Code / Codex / Cursor）
├── README.md
├── requirements.txt                # 主环境依赖（4-BERT + Qwen2.5-0.5B + Flask GUI）
├── requirements-laya.txt           # 可选：家族 D（Laya-ModernBERT）隔离环境依赖
├── LICENSE                         # MIT License
├── references/
│   └── empirical-findings.md       # 完整跨平台消融实验与 5 轮 PaperYY 黑盒逆向档案
├── resources/
│   └── app.ico                     # Windows 桌面端图标
└── scripts/
    ├── aigc_probe.py               # 核心 CLI 探针引擎（scan / diagnose / loo / compare）
    ├── aigc_gui_server.py          # 离线桌面 GUI 后端与内嵌前端（Flask）
    ├── laya_bridge.py              # 家族 D（Laya-ModernBERT）独立进程桥接脚本
    ├── launcher.cs                 # Windows 原生无黑框 Edge --app 启动器源码
    └── build_launcher.ps1          # 一键编译 launcher.cs 为 Windows .exe（无需 VS）
```

---

## 快速开始

### 1. 安装依赖

推荐使用 Python 3.10–3.12：

```bash
git clone https://github.com/maxouting/zh-aigc-whitebox-reducer.git
cd zh-aigc-whitebox-reducer
pip install -r requirements.txt
```

> 若网络访问 HuggingFace 较慢，可在首次下载模型前设置镜像环境变量：
> ```powershell
> $env:HF_ENDPOINT = "https://hf-mirror.com"
> ```
> 如需自定义模型缓存目录（避免占用系统盘），设置 `AIGC_HF_CACHE` 或 `HF_HOME` 即可：
> ```powershell
> $env:AIGC_HF_CACHE = "D:\hf_cache"
> ```

### 2. 首次运行（自动拉取模型，后续默认纯离线）

首次运行带上 `--online` 会自动从 HuggingFace 拉取所需模型权重并缓存在本地，后续运行不加 `--online` 即 100% 离线运行：

```bash
# 轨道 A：PaperMomo / PaperPass 三家族四模型扫描
python scripts/aigc_probe.py --online --mode ensemble scan paper.docx

# 轨道 B：PaperYY 四重硬门控扫描（首次会同时缓存 Qwen/Qwen2.5-0.5B Base）
python scripts/aigc_probe.py --online --mode paperyy scan paper.docx
```

### 3. （可选）配置家族 D：清华 Laya-ModernBERT 2048-token 长窗口

由于 `chengli-thu/laya-multilingual-zh-ai-detector` 需要 `transformers>=5.0` 与 `torch>=2.6`，建议装在项目根目录的独立虚拟环境 `./laya_venv`，以免与主环境 `transformers 4.x` 冲突：

```bash
python -m venv laya_venv
# Windows: laya_venv\Scripts\pip install -r requirements-laya.txt
# Linux/macOS: laya_venv/bin/pip install -r requirements-laya.txt
```

将 `chengli-thu/laya-multilingual-zh-ai-detector` 仓库克隆/下载至 `./models/laya_detector`（或通过 `LAYA_MODEL_DIR`、`LAYA_PYTHON` 指定路径），`--mode four` 与 `--mode paperyy` 会自动启用家族 D 桥接；未安装时会自动降级跳过，不影响主流程。

---

## CLI 常用命令

支持 `.docx` / `.md` / `.txt` 文件：

```bash
# 1. 全篇扫描
python scripts/aigc_probe.py --mode ensemble scan paper.docx   # PaperMomo / PaperPass 轨
python scripts/aigc_probe.py --mode four scan paper.docx       # 四家族五模型（+Laya）
python scripts/aigc_probe.py --mode paperyy scan paper.docx    # PaperYY 四重硬门控

# 2. 白盒热点诊断（定位超标段落中的高热句；paperyy 模式下输出逐句 bPPL + Top-5 高惊奇词元）
python scripts/aigc_probe.py diagnose paper.docx
python scripts/aigc_probe.py --mode paperyy diagnose paper.docx --paras 1,14,20

# 3. 分句级 Leave-One-Out (LOO) 遮蔽归因（定位触发任意家族的元凶短语）
python scripts/aigc_probe.py loo paper.docx --para 14

# 4. 多个改写候选一键按目标轨道排序择优（候选文件用空行分隔）
python scripts/aigc_probe.py compare --file candidates.txt
python scripts/aigc_probe.py --mode paperyy compare --file candidates.txt
```

---

## 离线桌面 GUI 使用

### 方式一：直接启动本地 Web / 桌面服务

```bash
python scripts/aigc_gui_server.py --port 18899
```

在浏览器访问 `http://127.0.0.1:18899/` 即可使用拖拽上传、实时进度条、句级热点高亮、分句 LOO 归因、沙盒改写秒测与离线 HTML 报告导出。

### 方式二（Windows）：一键编译独立无黑框 `.exe` 启动器

利用 Windows 自带 `.NET Framework 4.0 csc.exe`（无需安装 Visual Studio）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build_launcher.ps1
```

将在项目根目录生成 `ZhAigcDetector.exe`，双击即以独立 Edge App 窗口启动，关闭窗口自动回收后台 Python 进程。支持环境变量 `AIGC_PYTHON`、`AIGC_HF_CACHE`、`AIGC_GUI_PROFILE`。

---

## 作为 AI Agent Skill 使用

本仓库根目录自带标准 `SKILL.md`（遵循 Agent Skills 规范），可直接复制到你的工作区或全局 skills 目录（如 `.agents/skills/zh-aigc-whitebox-reducer/`），即可在支持 Skills 的编程/科研智能体中自动按双轨闭环 SOP 执行检测、归因与降 AI 率改写。

---

## 声明与学术规范

- 本项目仅用于**中文学术写作的文本风格诊断、语言表达优化与 AIGC 误判排查研究**。
- 严禁使用本工具从事学术不端行为；项目明确反对并禁止插入零宽字符、隐形白字、图片转文字、编造虚假参考文献等违规绕检手段。
- 本项目依赖的各预训练检测模型与基础模型归其原作者与发布机构所有，请遵守对应模型许可证。

## License

[MIT](./LICENSE)
