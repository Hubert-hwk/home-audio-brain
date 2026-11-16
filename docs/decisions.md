# 技术决策记录（ADR）

## ADR-001：响度均衡用 loudnorm 而非 dynaudnorm

**背景**：原始方案指定 `dynaudnorm` 拉平「佩戴者近、对话人远」的音量差异。

**问题**：`dynaudnorm` 是自适应滑动窗口归一化，会在语音段与静音段之间来回调整增益，
产生「泵动（pumping）」效应——听感上音量忽大忽小。对 ASR 而言，这会破坏
模型的声学特征分布，实测降低识别率，尤其在低信噪比段落。

**决策**：默认使用 `loudnorm`（EBU R128 标准），并采用**两遍扫描**：
1. 第一遍 `print_format=json` 测量 `input_i/input_tp/input_lra/input_thresh`
2. 第二遍带 `measured_*` 参数做 linear 归一化，精度显著高于单遍

**备选**：`gain`（启用 `dynaudnorm=g=5:f=250:s=1` 的温和模式）保留为
`LOUDNESS_MODE=gain` 选项，供 AB 测试对比。`none` 用于只要高通、不做音量处理的场景。

**验证方法**：同一段含远近对话的录音，分别用三种模式处理，跑 ASR 对比字错率（CER）。

---

## ADR-002：32-bit float WAV 必须显式声明格式

**背景**：DJI Mic 系列内录为 32-bit float（IEEE 754），FFmpeg 编码标识 `pcm_f32le`。

**问题**：若不加处理，FFmpeg 的自动探测在部分文件上会把 float 数据误按
32-bit int PCM（`pcm_s32le`）解释，导致：
- 数值被当作极大整数 → 削波成方波或爆音
- 或幅度被压缩到近乎静音

这类问题很难从听感上立刻发现，会导致整批录音转写为空。

**决策**：
1. `.wav` 输入显式加 `-f wav`，让 FFmpeg 按 WAV 容器规则解析（容器内 codec 仍由
   `fmt ` chunk 决定，从而正确识别 `pcm_f32le`）
2. 输出到 ASR 时统一转 `pcm_s16le`（16-bit int），这是 SenseVoice 等模型的标准输入
3. 归档文件保留 float 动态范围（FLAC 24-bit 或 Opus）

**待验证**：拿到真实 DJI Mic 录音后，用 `ffprobe -show_streams` 确认
`codec_name=pcm_f32le`、`bits_per_raw_sample=32`，再跑一遍完整链路。

---

## ADR-003：声纹三态判定而非二元锚定

**背景**：原始方案称 CAM++ 余弦相似度超阈值「精准锁定 [我]」。

**问题**：实际场景中声纹会漂移：
- 麦克风位置变化（衣领左右、距离）
- 感冒、疲劳导致音色改变
- 多人插话时切分边界可能包含他人语音
- 环境噪声污染

二元判定（超阈值=我，否则=他人）会在相似度处于模糊区间（如 0.55–0.72）时
**错误标注**，而这种错误对「个人上下文」是致命的——把别人的话记成自己说的。

**决策**：三态判定
```
sim >= VOICEPRINT_THRESHOLD (默认 0.72)      → [我]
VOICEPRINT_UNKNOWN_FLOOR <= sim < THRESHOLD  → [UNKNOWN]
sim <  VOICEPRINT_UNKNOWN_FLOOR (默认 0.55)  → [他人]
```
`[UNKNOWN]` 保留原文不做归属，交给后续 LLM 从上下文推断（或人工复核）。

**配置校验**：`0 <= UNKNOWN_FLOOR <= THRESHOLD <= 1` 在 `settings.py` 强制检查。

---

## ADR-004：VAD 切片必须加边界 padding

**背景**：Silero VAD 按语音概率切分长音频。

**问题**：VAD 边界常落在词中间的爆破音或擦音上。直接按 VAD 边界切会让首尾音素
被切断，ASR 在每段开头/结尾丢字。一小时录音切 200 段，丢字累积可观。

**决策**：
1. 每段前后各扩 `VAD_PADDING_MS`（默认 250ms）
2. 扩展后若相邻段重叠，则**合并**为一段（`merge_overlapping`），避免同一内容重复推理
3. 超长段按 `VAD_MAX_CHUNK_SEC`（默认 30s）等分，防止内存/显存溢出

**代价**：少量重复音频被多次推理，成本上升约 5–8%，换取不丢字。

---

## ADR-005：USB 检测双策略（udev + 轮询）

**背景**：原始方案用 `psutil` 轮询盘符，声称「跨平台 100% 通用」。

**问题**：
- Linux 挂载点因发行版/桌面环境而异：`/media/$USER/LABEL`、`/run/media/$USER/LABEL`、
  `/mnt/...`，以及无桌面环境时根本不自动挂载
- `psutil.disk_partitions()` 只能看到**已挂载**的分区，DJI Mic 需要在内录有文件时才
  以 UMS 模式挂载，空设备不可见
- 轮询间隔期间插入拔出可能错过

**决策**：
- **Linux**：用 `pyudev` 监听 `usb` + `block` 子系统的 `add` 事件，事件驱动、零延迟
- **Windows**：保留 `psutil` 轮询（Windows 无 udev 等价物）
- 统一抽象为 `UsbDetector` 接口，运行时按 `sys.platform` 选择实现
- 无论哪种，都配合**文件稳定性检测**（大小连续两次不变）才开始拷贝

**状态**：阶段二实现。

---

## ADR-006：隐私在阶段一就做，不是后期补

**背景**：录音会捕获家人、同事、客户的对话。

**法律与伦理**：中国《民法典》与《个人信息保护法》对他人语音属敏感个人信息，
虽然「一方同意」在录音取证场景有讨论空间，但**长期无感录制他人**存在实质风险。
欧美 GDPR/两方同意州（如加州）要求更严。

**决策**（阶段一即落地）：
1. `PRIVATE_KEYWORDS` 命中 → 强制本地 Ollama，数据不出机器
2. Markdown frontmatter 记录 `private: true/false`，便于审计
3. `ENCRYPT_SENSITIVE` 预留（待实现）：敏感纪要 age/gpg 加密
4. README 明确告知义务与「一方同意」原则

**未做但应做**：录音时的可见指示（LED/提示音）、定期提醒用户回顾录制范围。

---

## ADR-007：状态机以文件 MD5 为唯一键

**决策**：`tasks.file_md5` 为 UNIQUE。

**理由**：
- 同一文件被改名、移动目录、被 Syncthing 重复同步时不会重复推理
- 相比路径主键，能识别「内容相同」而非「路径相同」
- MD5 分块计算（1MB chunk），1 小时 690MB WAV 约耗时 1.5s，可接受

**代价**：入队时需完整读一遍文件。若未来文件极大（>10GB），可改用
「大小 + 首尾各 1MB 哈希」的弱指纹。

**安全性说明**：MD5 在此仅作内容去重标识，不用于任何密码学用途（无碰撞攻击动机）。

---

## ADR-008：不在此开发机验证 GPU 相关逻辑

**背景**：开发机为 i5-12450H + Intel 核显，无 NVIDIA GPU。

**决策**：
- `resolve_device("auto")` 无 CUDA 时回落 `cpu`，所有测试在 CPU 下跑通
- `model_manager.py` 的显存懒加载逻辑**不在开发机验证**，标记为「部署环境待验」
- 性能基准测试（实时率 RTF）不在开发机做，数据无参考价值

**理由**：在无 GPU 机器上调试显存释放是无效工作，且容易写出「只在 CPU 路径正确」
的假象。宁可留空并明确标注，也不写未验证的代码。
