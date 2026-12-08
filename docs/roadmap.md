# 实施路线图

## 阶段一：核心链路模块（当前）

**目标**：不依赖模型权重，把「音频文件 → 结构化 Markdown」全链路的
**编排逻辑**用可测试的方式写完。

**验收标准**
- [x] `.env` 驱动的配置系统，非法值加载即报错
- [x] SQLite 状态机：幂等入队、原子领取、失败重试、卡死恢复
- [x] FFmpeg 预处理：高通 + loudnorm 两遍 + 双产物（ASR WAV / 归档）
- [x] 切片工具：padding 扩展、重叠合并、超长切分
- [x] 双模 LLM 路由：私密关键词强制本地、Map-Reduce 长文本
- [x] Markdown 生成：YAML frontmatter、转写折叠、安全文件名
- [x] inbox 监听：watchdog + 轮询兜底 + 稳定性检测
- [x] CLI：doctor / scan / status / process / watch
- [x] **41 个单元测试全部通过**（CPU 环境）
- [ ] 真实音频端到端验证（需 ffmpeg + 一段测试录音）

**本阶段刻意不做**
- ASR/声纹真实推理（依赖 torch + 模型权重，体积大，放到阶段二）
- USB 检测（需要真实设备）
- Docker 构建验证（需装 Docker）

---

## 阶段二：ASR 与声纹接入（已完成软件实现）

**目标**：把「预处理产物 → 带说话人标签的转写文本」跑通。

**任务**
- [x] `core/asr_diarize.py`：Silero VAD → SenseVoice → CAM++ 声纹三态判定
- [x] `core/model_manager.py`：懒加载 + 闲置卸载
- [x] 声纹注册脚本：`scripts/register_voiceprint.py` + `register-voice` 子命令
- [x] `core/usb_auto_pull.py`：只拷不删 + MD5 去重 + 原子 `.part` 落盘
- [x] `core/pipeline.py` + `worker` / `watch --with-worker` 子命令：串起 claim → 预处理 → ASR → 提炼 → mark_done

**验收标准**
- 1 小时中文录音能输出带 `[我]` / `[他人]` / `[UNKNOWN]` 标记的转写
- 中断进程后重启，PROCESSING 任务能自动恢复并完成
- 重复投递同一文件不产生二次处理

**风险**
- SenseVoice 在 CPU 上处理 1 小时音频可能需 8–20 分钟（需实测 RTF）
- CAM++ 首次下载权重需访问 ModelScope，网络不稳会失败（需重试机制）

---

## 阶段三：Docker 化与同步

**目标**：一条 `docker compose up -d` 在任意机器跑起来。

**任务**
- [ ] Dockerfile 构建验证（CPU 版 torch）
- [ ] docker-compose：worker + syncthing + ollama 三 profile
- [ ] Syncthing 与手机配对，验证录音自动落 inbox
- [ ] 卷挂载测试：SSD 热区 / HDD 冷区分层
- [ ] 日志轮转与健康检查

**验收标准**
- 全新机器上 `git clone` + `cp .env.example .env` + 填 Key + `up -d` 即可工作
- 手机录音 5 分钟内出现在 vault

---

## 阶段四：部署与日常运营

**目标**：7×24 稳定运行，每日自动汇总。

**任务**
- [ ] 每日 22:30 定时汇总（合并当天纪要 → 单日简报）
- [ ] 推送接入（飞书 / Bark / Telegram）
- [ ] 冷热分层自动化（30 天清理热区原件）
- [ ] 监控与告警（磁盘水位、任务堆积、连续失败）
- [ ] 备份策略（vault 增量备份到异地）

**部署机建议**
| 方案 | 成本 | 说明 |
|---|---|---|
| N100/N305 小主机 | ¥400–600 | 纯 CPU，够跑 SenseVoice，功耗 10W |
| 二手带 RTX 3060 台机 | ¥2000+ | 推理快 10 倍，可跑本地 7B |
| 现役笔记本 | ¥0 | **不推荐 7×24**：电池老化、WiFi 断连、休眠风险 |

---

## 里程碑

| 时间 | 目标 |
|---|---|
| 第 1 周 | 阶段一完成，真实音频跑通预处理 |
| 第 2 周 | 阶段二完成，ASR + 声纹可用 |
| 第 3 周 | 阶段三完成，Docker 一键部署 |
| 第 4 周 | 阶段四完成，日常使用 |
