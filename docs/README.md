# 架构与设计决策记录

本目录记录关键技术决策及其理由，便于未来回溯「为什么这么做」。

| 文档 | 内容 |
|---|---|
| [decisions.md](decisions.md) | 技术选型的取舍与踩坑修正 |
| [roadmap.md](roadmap.md) | 分阶段实施计划与验收标准 |

## 一句话架构

**单机高内聚、事件驱动、零人工干预**：一个常驻 worker 监听 `data/inbox/`，
文件落盘即触发「预处理 → 切片 → ASR/声纹 → 提炼 → Markdown 沉淀」流水线，
状态由 SQLite 状态机持久化，崩溃可恢复，重复投递自动幂等。

## 数据流

```
硬件/手机 ──▶ data/inbox/ ──▶ [状态机] ──▶ 预处理 ──▶ ASR ──▶ LLM ──▶ vault/*.md
                   │                                    │
                   └── archive/（Opus/FLAC 冷归档）      └── 推送（飞书/Bark/TG）
```

## 分层职责

| 模块 | 单一职责 | 不做什么 |
|---|---|---|
| `settings.py` | 读 `.env`、校验、解析路径 | 不含业务逻辑 |
| `state.py` | 任务状态持久化与并发控制 | 不碰音频 |
| `preprocessor.py` | FFmpeg 调用与冷热分层 | 不碰模型 |
| `audio_utils.py` | 纯 numpy 切片运算 | 不做 IO 决策 |
| `summarizer.py` | LLM 路由与 Markdown 生成 | 不碰音频 |
| `watcher.py` | 目录监听与稳定性检测 | 不执行处理 |

**关键约定**：每个模块只依赖 `settings` 的数据类，不互相 import 业务函数，
便于单独测试与替换（例如把 FFmpeg 换成 sox，或把 SenseVoice 换成 Whisper）。
