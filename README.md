# Home Audio Brain

个人全天候信息收集与 AI 自动化分析管线。

> 在 AI 时代，决定个人 AI 助手上限的不是模型能力，而是**高保真、持续沉淀的个人上下文**。
> 本项目用「轻量物理录音硬件 + 零商业订阅的自建开源后端」实现日常沟通的无感采集、
> 声纹分离、结构化提炼与本地知识库沉淀。

---

## 状态

**当前阶段：阶段一（链路开发中）**

- [x] 配置系统（`.env` 驱动，所有路径 `pathlib` 化，跨平台）
- [x] SQLite 任务状态机（MD5 去重、原子领取、断点恢复）
- [x] 声学预处理（高通 + loudnorm 两遍、32-bit float 兼容）
- [x] 音频切片边界保护（padding 重叠防丢字）
- [x] 双模 LLM 路由（私密关键词强制本地）
- [x] Markdown 生成（YAML frontmatter + 转写折叠）
- [x] inbox 监听（watchdog + 轮询兜底 + 文件稳定性检测）
- [ ] ASR + 声纹推理（`asr_diarize.py`，依赖模型权重）
- [ ] USB 自动拉取（`usb_auto_pull.py`）
- [ ] Docker 编排
- [ ] 推送通知

**41 个单元测试通过，纯 CPU 环境可开发验证，无需 GPU。**

---

## 快速开始

### 1. 安装系统依赖

```bash
# Linux (Ubuntu/Debian)
sudo apt install -y ffmpeg python3-venv

# Windows
winget install ffmpeg
```

### 2. 安装 Python 依赖

```bash
git clone <your-repo-url> home-audio-brain
cd home-audio-brain
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"        # 纯开发/测试，不含 torch
```

> ASR 推理需要额外安装 `pip install -e ".[asr]"`（含 torch/funasr，约 2GB）。

### 3. 配置

```bash
cp .env.example .env
# 编辑 .env，至少填入 CLOUD_API_KEY（或设 LLM_PROVIDER=local 走 Ollama）
```

### 4. 验证链路

```bash
# 跑测试
pytest -q

# 检查环境（ffmpeg / 配置 / 目录）
python -m core.cli doctor

# 手动处理一个音频文件
python -m core.cli process ./sample.wav --dry-run
```

---

## 数据流

```
[输入]
  ├── 路径 A：DJI Mic 发射器插 USB ──▶ usb_auto_pull 自动拷贝
  └── 路径 B：手机录音 / 应急 ──────▶ Syncthing 静默同步
                    │
                    ▼
            data/inbox/  (SSD 热区)
                    │
                    ▼  watchdog + SQLite 状态机（MD5 防重）
[1] 预处理：85Hz 高通 → loudnorm → 16kHz 单声道 WAV + Opus/FLAC 归档
                    ▼
[2] 切片 + ASR + 声纹：Silero VAD → SenseVoice → CAM++
                    ▼
[3] 提炼：Map-Reduce → 云端 API / 本地 Ollama
                    ▼
[4] 沉淀：带 frontmatter 的 Markdown → Obsidian/Logseq
```

---

## 相对原始方案的技术修正

开发过程中发现并修正了以下问题，记录在此便于回溯：

| 问题 | 原始方案 | 修正 | 原因 |
|---|---|---|---|
| 响度均衡 | `dynaudnorm` | `loudnorm` 两遍（默认） | dynaudnorm 的泵动效应会损害 ASR 准确率 |
| 32-bit float WAV | 直接读 | 显式 `-f wav` 并保留 codec 探测 | DJI 内录是 IEEE float，非 int32 PCM，误判会解析出静音 |
| 启动识别 | `psutil` 轮询盘符 | `pyudev`（规划中）+ 轮询兜底 | Linux 挂载点因发行版而异，udev 事件更可靠 |
| 声纹锚定 | 「精准锁定」 | 三段判定 `[我]` / `[UNKNOWN]` / `[他人]` | 多人插话、移动佩戴会污染声纹，硬猜会错标 |
| VAD 切片 | 无重叠 | `padding_ms` 前后各留 250ms + 重叠合并 | 词中间切断会丢字 |
| 隐私 | 未涉及 | 阶段一即实现私密关键词 → 强制本地模型 | 后期补代价高，且涉及他人对话的法律风险 |

---

## 项目结构

```
home-audio-brain/
├── core/
│   ├── settings.py       # 配置集中加载与校验
│   ├── state.py          # SQLite 状态机（去重/原子领取/恢复）
│   ├── preprocessor.py   # FFmpeg 预处理与冷热分层
│   ├── audio_utils.py    # 切片、padding、重叠合并
│   ├── summarizer.py     # 双模路由 + Map-Reduce + Markdown
│   └── watcher.py        # inbox 监听与稳定性检测
├── tests/                # 41 个单元测试
├── data/                 # 运行时数据（已 gitignore）
├── docs/                 # 设计与决策记录
├── .env.example          # 配置模板
└── pyproject.toml
```

---

## 开发原则

1. **跨平台优先**：所有路径 `pathlib`，禁止硬编码 `D:\` 或 `/home/`
2. **设备自动降级**：`resolve_device()` 无 CUDA 自动回落 CPU
3. **换行符统一**：`.gitattributes` 锁定 LF
4. **密钥与权重隔离**：`.env`、`models/`、`data/` 全部 gitignore
5. **幂等**：同一音频重复投递不会重复处理（MD5 唯一键）

---

## 测试

```bash
pytest -q                    # 全部测试
pytest --cov=core -q         # 带覆盖率
pytest tests/test_state.py -v # 单文件
```

---

## 路线图

- [x] **阶段一**：核心链路模块 + 单元测试（进行中）
- [ ] **阶段二**：ASR/声纹推理接入、USB 自动拉取、声纹注册
- [ ] **阶段三**：Docker 化、Syncthing 编排、显存懒加载
- [ ] **阶段四**：部署到常驻服务器、每日定时汇总、推送

> 部署建议：常驻机选低功耗小主机（N100/N305 + 16G）；笔记本适合开发不适合 7×24。

---

## 隐私说明

- 录音涉及他人对话，请遵守当地法律（中国为「一方同意」原则，但仍建议告知）。
- 默认策略：私密关键词命中即强制本地模型，数据不出机器。
- `ENCRYPT_SENSITIVE=true` 可对敏感内容加密归档（待实现）。

## License

MIT
