"""命令行入口.

子命令：
- doctor         : 检查运行环境（ffmpeg / 配置 / 目录 / 依赖 / 声纹 / 记忆库）
- process        : 手动处理单个音频文件（支持场景分流、--no-summary 或 --preprocess-only）
- scan           : 扫描 inbox 并把稳定文件入队
- status         : 查看任务状态统计
- watch          : 持续监听 inbox（可加 --with-worker / --with-usb 一体化运行）
- worker         : 从状态机领取任务并执行端到端处理（预处理 + ASR/声纹 + 场景分流 + LLM）
- register-voice : 注册本人或家人/朋友/同事的 CAM++ 声纹（--name）
- pull-usb       : 从 DJI Mic Mini 2S 等 USB 录音设备自动拷贝新音频
- search         : 全文检索个人语音记忆（支持中文关键词 / 场景 / 日期 / 人物 / --json）
- day            : 获取某一天的完整语音记忆时间线与日记（支持 --json）
- daily          : 汇总某一天的全部语音记录，生成《每日语音日记》
- web            : 启动本地电子日记日历 Web 看板与 REST API
- setup-agent    : 生成多 Agent（Claude Code/Codex/Cursor/Antigravity/Pi）接入配置与安装 Skill
- mcp            : 启动本地 stdio MCP Server，供本机其他 Agent 调用个人记忆
"""

from __future__ import annotations

import argparse
import logging
import platform
import shutil
import signal
import sys
import tempfile
import threading
from datetime import datetime
from pathlib import Path

from core import __version__
from core.scenes import SCENE_LABELS_ZH, SceneType
from core.settings import ConfigError, PathsConfig, load_config, resolve_device
from core.state import TaskState, TaskStore

logger = logging.getLogger("core.cli")

_EXIT_OK = 0
_EXIT_ERROR = 1
_EXIT_CONFIG = 2


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _install_shutdown_signals(stop_event: threading.Event) -> None:
    """注册 SIGINT / SIGTERM 处理器，确保 Ubuntu systemd / Docker / Windows Ctrl+C 都能优雅退出."""

    def _handle(_signum: int, _frame: object) -> None:
        stop_event.set()

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle)
            except (ValueError, OSError):
                # 非主线程时忽略
                pass


def cmd_doctor(args: argparse.Namespace) -> int:
    """环境自检."""
    from core.asr_diarize import load_voiceprint_gallery
    from core.memory import MemoryStore

    print(f"Home Audio Brain v{__version__}")
    print(f"运行环境：{platform.system()} {platform.release()} / Python {platform.python_version()}")
    print("=" * 50)
    ok = True

    # ffmpeg
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg and ffprobe:
        print(f"[OK]   ffmpeg:  {ffmpeg}")
    else:
        print(
            "[FAIL] ffmpeg 未安装 —— Windows: winget install Gyan.FFmpeg / "
            "Linux: sudo apt install ffmpeg"
        )
        ok = False

    # 配置
    try:
        config = load_config()
        print(f"[OK]   配置加载成功，根目录：{config.paths.inbox.parent.parent}")
    except ConfigError as exc:
        print(f"[FAIL] 配置错误：{exc}")
        return _EXIT_CONFIG

    # 目录
    config.paths.ensure_dirs()
    for label, path in (
        ("inbox", config.paths.inbox),
        ("archive", config.paths.archive),
        ("vault", config.paths.vault),
    ):
        print(f"[OK]   {label}: {path}")

    # 推理设备
    device = resolve_device(config.asr.device)
    print(
        f"[INFO] 推理设备：{device}"
        + ("（无 GPU，CPU 模式）" if device == "cpu" else "（CUDA GPU 可用）")
    )

    # 声纹库状态（支持本人 + 熟人）
    gallery = load_voiceprint_gallery(config.asr.voiceprint_path)
    if gallery:
        print(f"[OK]   声纹库已注册 {len(gallery)} 人：{', '.join(gallery)}")
    else:
        print(
            f"[INFO] 声纹库为空（{config.asr.voiceprint_path}），"
            "转写暂标 [UNKNOWN]，可用 register-voice 注册自己或家人朋友"
        )

    # 可选依赖
    for module, extra, pkg in (
        ("torch", "asr", "torch"),
        ("funasr", "asr", "funasr"),
        ("modelscope", "asr", "modelscope"),
        ("silero_vad", "可选 VAD", "silero-vad"),
        ("soundfile", "基础", "soundfile"),
        ("openai", "基础", "openai"),
        ("watchdog", "基础", "watchdog"),
        ("psutil", "基础", "psutil"),
    ):
        try:
            __import__(module)
            print(f"[OK]   {module} 已安装")
        except ImportError:
            hint = (
                f'pip install -e ".[{extra}]"'
                if extra == "asr"
                else f"pip install {pkg}"
            )
            print(f"[WARN] {module} 缺失（{hint}）")
            if extra == "基础":
                ok = False

    # 桌面实时采音可选依赖
    for module in ("sounddevice", "pyaudiowpatch"):
        if module == "pyaudiowpatch" and sys.platform != "win32":
            continue
        try:
            __import__(module)
            print(f"[OK]   {module} 已安装（桌面伴随收音可用）")
        except ImportError:
            print(f"[INFO] {module} 未安装（如需 PC 麦/会议双轨收音，可执行 pip install -e \".[desktop]\"）")

    # Linux 额外检查 pyudev（可选，缺省会自动回退 psutil 轮询）
    if sys.platform.startswith("linux"):
        try:
            __import__("pyudev")
            print("[OK]   pyudev 已安装（Linux USB 事件驱动）")
        except ImportError:
            print("[INFO] pyudev 未安装（可选 pip install pyudev，当前自动使用 psutil 轮询）")

    # LLM 配置
    if config.llm.provider == "cloud" and not config.llm.cloud_api_key:
        print("[WARN] CLOUD_API_KEY 未配置，云端提炼不可用（可先用 --no-summary 测 ASR）")
    if config.llm.private_keywords:
        print(f"[INFO] 私密关键词 {len(config.llm.private_keywords)} 个 → 命中走本地")

    # 状态库 & 记忆库
    store = TaskStore(config.paths.db)
    counts = store.count_by_state()
    summary = " / ".join(f"{k.value}={v}" for k, v in counts.items() if v)
    print(f"[OK]   状态库：{config.paths.db}  {summary or '空'}")

    mem_store = MemoryStore(config.paths.memory_db)
    mstats = mem_store.stats()
    print(
        f"[OK]   记忆库：{config.paths.memory_db}  "
        f"{mstats['total_memories']} 条记忆（累计 {mstats['total_duration_sec']:.0f}s）"
    )

    print("=" * 50)
    print("环境正常" if ok else "存在必须解决的问题（见 FAIL）")
    return _EXIT_OK if ok else _EXIT_ERROR


def cmd_scan(args: argparse.Namespace) -> int:
    """扫描一次 inbox."""
    from core.watcher import InboxWatcher

    config = load_config()
    store = TaskStore(config.paths.db)
    watcher = InboxWatcher(config, store)
    found = []
    for _ in range(3):
        found = watcher.scan_once()
        if found:
            break
    if not found:
        print("没有新文件（或文件仍在写入中）")
        return _EXIT_OK
    for record in found:
        print(f"入队 id={record.id}  {record.source_path.name}")
    return _EXIT_OK


def cmd_status(args: argparse.Namespace) -> int:
    """查看任务状态与记忆库统计."""
    import json

    from core.asr_diarize import load_voiceprint_gallery
    from core.memory import MemoryStore

    config = load_config()
    store = TaskStore(config.paths.db)
    counts = store.count_by_state()
    records = store.list_recent(limit=args.limit)

    if getattr(args, "json_output", False):
        mem_store = MemoryStore(config.paths.memory_db)
        gallery = load_voiceprint_gallery(config.asr.voiceprint_path)
        payload = {
            "tasks": {state.value: count for state, count in counts.items()},
            "recent_tasks": [
                {
                    "id": r.id,
                    "state": r.state.value,
                    "attempts": r.attempts,
                    "source": r.source_path.name,
                    "summary_path": str(r.summary_path) if r.summary_path else None,
                    "last_error": r.last_error,
                }
                for r in records
            ],
            "memory": mem_store.stats(),
            "registered_voiceprints": sorted(gallery.keys()),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return _EXIT_OK

    print("任务统计：")
    for state, count in counts.items():
        print(f"  {state.value:<12} {count}")
    mem_stats = MemoryStore(config.paths.memory_db).stats()
    pending_cnt = int(mem_stats.get("pending_summary_count", 0))
    if pending_cnt > 0:
        print(f"\n待补摘要记忆：{pending_cnt} 条（可用 import-analysis 回写）")
    print("\n最近任务：")
    if not records:
        print("  （无）")
    for record in records:
        print(
            f"  #{record.id:<4} {record.state.value:<11} "
            f"attempts={record.attempts} {record.source_path.name}"
        )
        if record.summary_path:
            print(f"        输出：{record.summary_path}")
        if record.last_error:
            print(f"        错误：{record.last_error[:120]}")
    return _EXIT_OK


def cmd_process(args: argparse.Namespace) -> int:
    """手动处理单个音频文件."""
    from core.asr_diarize import DiarizeError
    from core.model_manager import ModelLoadError
    from core.pipeline import process_audio_file
    from core.preprocessor import PreprocessError, preprocess
    from core.summarizer import SummarizeError

    config = load_config()
    source = Path(args.audio).expanduser().resolve()
    if not source.is_file():
        print(f"文件不存在：{source}")
        return _EXIT_ERROR

    if args.dry_run:
        print(f"[dry-run] 会处理：{source}")
        print(f"[dry-run] 滤镜模式：{config.audio.loudness_mode}")
        print(f"[dry-run] 归档格式：{config.storage.archive_format}")
        print(f"[dry-run] 场景模式：{args.scene}")
        print(f"[dry-run] 仅预处理：{args.preprocess_only}")
        print(f"[dry-run] 跳过 LLM：{args.no_summary}")
        print(f"[dry-run] 推理设备：{resolve_device(config.asr.device)}")
        return _EXIT_OK

    if args.preprocess_only:
        try:
            prep = preprocess(
                source,
                audio=config.audio,
                storage=config.storage,
                paths=config.paths,
            )
        except PreprocessError as exc:
            print(f"预处理失败：{exc}")
            return _EXIT_ERROR

        print(f"ASR WAV : {prep.asr_wav}")
        print(f"归档    : {prep.archive_file}")
        print(f"时长    : {prep.duration_sec:.1f}s")
        if not args.keep_wav:
            prep.asr_wav.unlink(missing_ok=True)
            print("已删除中间 WAV")
        return _EXIT_OK

    try:
        result = process_audio_file(
            source,
            config=config,
            skip_summary=args.no_summary,
            keep_wav=args.keep_wav,
            language=args.language,
            scene_override=args.scene,
        )
    except (PreprocessError, ModelLoadError, DiarizeError, SummarizeError) as exc:
        print(f"处理失败：{exc}")
        return _EXIT_ERROR

    print(f"归档    : {result.archive_file}")
    print(f"时长    : {result.duration_sec:.1f}s")
    print(f"场景    : {SCENE_LABELS_ZH[result.scene]} ({result.scene.value})")
    print(
        f"人声段数: {result.utterance_count}"
        f"（声纹={'开' if result.voiceprint_enabled else '关'}，口头标记={len(result.bookmarks)}）"
    )
    print(f"提炼路由: {result.provider} / {result.model}")
    print(f"Markdown: {result.summary_path}")
    return _EXIT_OK


def cmd_worker(args: argparse.Namespace) -> int:
    """从状态机领取任务并执行端到端处理."""
    from core.pipeline import AudioWorker

    config = load_config()
    store = TaskStore(config.paths.db)
    worker = AudioWorker(
        config,
        store,
        skip_summary=args.no_summary,
        keep_wav=args.keep_wav,
        language=args.language,
    )

    try:
        if args.once:
            recovered = store.recover_stale(older_than_sec=3600)
            if recovered:
                print(f"已恢复 {recovered} 个卡住的 PROCESSING 任务")
            records = worker.drain()
            if not records:
                print("当前没有待处理的 PENDING 任务")
                return _EXIT_OK
            done_n = sum(1 for r in records if r.state is TaskState.DONE)
            fail_n = sum(1 for r in records if r.state is TaskState.FAILED)
            print(f"处理完成：成功 {done_n}，失败 {fail_n}")
            for rec in records:
                detail = (
                    str(rec.summary_path)
                    if rec.summary_path
                    else (rec.last_error or "")
                )
                print(f"  #{rec.id} [{rec.state.value}] {rec.source_path.name} -> {detail}")
            return _EXIT_OK if fail_n == 0 else _EXIT_ERROR

        print(
            f"Worker 启动中（设备={worker.manager.device}，"
            f"LLM={'跳过' if args.no_summary else config.llm.provider}，Ctrl+C 退出）"
        )
        stop_event = threading.Event()
        _install_shutdown_signals(stop_event)
        worker.run_forever(
            poll_interval_sec=args.poll_interval, stop_event=stop_event
        )
        return _EXIT_OK
    except KeyboardInterrupt:
        print("\nWorker 已停止")
        return _EXIT_OK
    finally:
        worker.close()


def cmd_watch(args: argparse.Namespace) -> int:
    """持续监听 inbox（可选同时启动 Worker 与 USB 自动拉取）."""
    from core.pipeline import AudioWorker
    from core.usb_auto_pull import UsbPuller
    from core.watcher import InboxWatcher

    config = load_config()
    store = TaskStore(config.paths.db)
    recovered = store.recover_stale(older_than_sec=3600)
    if recovered:
        print(f"恢复了 {recovered} 个卡住的 PROCESSING 任务")

    stop_event = threading.Event()
    _install_shutdown_signals(stop_event)
    watcher = InboxWatcher(config, store)
    watcher.start()

    worker: AudioWorker | None = None
    threads: list[threading.Thread] = []

    if args.with_worker:
        worker = AudioWorker(config, store, skip_summary=args.no_summary)
        t_worker = threading.Thread(
            target=worker.run_forever,
            kwargs={"stop_event": stop_event},
            name="audio-worker",
            daemon=True,
        )
        t_worker.start()
        threads.append(t_worker)

    if args.with_usb:
        puller = UsbPuller(config, store)
        t_usb = threading.Thread(
            target=puller.watch_forever,
            kwargs={"stop_event": stop_event},
            name="usb-puller",
            daemon=True,
        )
        t_usb.start()
        threads.append(t_usb)

    modes = ["inbox监听"]
    if args.with_worker:
        modes.append("Worker处理")
    if args.with_usb:
        modes.append("USB自动拉取")
    print(f"运行中（{' + '.join(modes)}）：{config.paths.inbox}（Ctrl+C 退出）")

    try:
        while not stop_event.is_set():
            stop_event.wait(timeout=1.0)
    except KeyboardInterrupt:
        pass
    finally:
        print("\n正在停止...")
        stop_event.set()
        watcher.stop()
        for t in threads:
            t.join(timeout=5)
        if worker is not None:
            worker.close()
    return _EXIT_OK


def cmd_register_voice(args: argparse.Namespace) -> int:
    """注册本人或熟人的声纹向量（CAM++）."""
    from core.asr_diarize import DiarizeError, register_owner_voiceprint
    from core.model_manager import ModelLoadError, ModelManager
    from core.preprocessor import PreprocessError, preprocess

    config = load_config()
    audio_files = [Path(p) for p in args.audio]
    try:
        with tempfile.TemporaryDirectory(prefix="hab_vp_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            tmp_paths = PathsConfig(
                inbox=tmp_root / "inbox",
                archive=tmp_root / "archive",
                vault=tmp_root / "vault",
                db=tmp_root / "tasks.db",
                models=config.paths.models,
            )

            def _prep(src: Path) -> Path:
                return preprocess(
                    src,
                    audio=config.audio,
                    storage=config.storage,
                    paths=tmp_paths,
                ).asr_wav

            with ModelManager(config.asr, model_dir=config.paths.models) as manager:
                saved, count, consistency = register_owner_voiceprint(
                    audio_files,
                    vad_config=config.vad,
                    asr_config=config.asr,
                    output_path=args.output,
                    speaker_name=args.name,
                    manager=manager,
                    preprocess_fn=None if args.no_preprocess else _prep,
                    merge_existing=args.merge,
                    ignored=bool(getattr(args, "ignore", False)),
                )
    except (
        FileNotFoundError,
        ValueError,
        PreprocessError,
        ModelLoadError,
        DiarizeError,
    ) as exc:
        print(f"声纹注册失败：{exc}")
        return _EXIT_ERROR

    who = args.name or "我"
    tag_note = " [环境音/广播屏蔽]" if getattr(args, "ignore", False) else ""
    print(f"声纹注册完成（[{who}]{tag_note}）：{saved}")
    print(f"有效片段数：{count}，段内平均一致性：{consistency:.3f}")
    if consistency < 0.75:
        print("提示：段内一致性偏低，建议在更安静环境重录 15-30 秒单人干声。")
    return _EXIT_OK


def cmd_pull_usb(args: argparse.Namespace) -> int:
    """从挂载的 USB 录音设备自动拷贝新音频到 inbox."""
    from dataclasses import replace

    from core.usb_auto_pull import UsbPuller

    config = load_config()
    if args.raw_archive is not None or args.delete_source:
        usb_cfg = replace(
            config.usb,
            raw_archive_dir=(
                args.raw_archive.expanduser().resolve()
                if args.raw_archive is not None
                else config.usb.raw_archive_dir
            ),
            delete_after_verify=(
                True if args.delete_source else config.usb.delete_after_verify
            ),
        )
        config = replace(config, usb=usb_cfg)
    store = TaskStore(config.paths.db)
    puller = UsbPuller(config, store)

    if args.once:
        results = puller.pull_once()
        if not results:
            print("未检测到匹配的 USB 录音设备")
            return _EXIT_OK
        for res in results:
            print(
                f"设备 {res.volume.label or res.volume.mount_point}："
                f"新增 {len(res.copied)}，跳过 {res.skipped}，失败 {res.failed}"
            )
            for path in res.copied:
                print(f"  + {path.name}")
        return _EXIT_OK

    print(f"USB 监听中（轮询间隔 {config.usb.poll_interval_sec}s，Ctrl+C 退出）")
    stop_event = threading.Event()
    _install_shutdown_signals(stop_event)
    try:
        puller.watch_forever(stop_event=stop_event)
    except KeyboardInterrupt:
        pass
    print("\n停止 USB 监听")
    return _EXIT_OK


def cmd_search(args: argparse.Namespace) -> int:
    """检索个人语音记忆库."""
    import json

    from core.memory import open_memory_store

    config = load_config()
    mem_store = open_memory_store(config)
    items, parsed = mem_store.search_with_parsed(
        args.query,
        scene=args.scene,
        date=args.date,
        date_from=getattr(args, "date_from", None),
        date_to=getattr(args, "date_to", None),
        speaker=args.speaker,
        limit=args.limit,
    )
    if getattr(args, "json_output", False):
        payload = {
            "query": args.query,
            "parsed_filters": parsed.to_filter_dict(),
            "count": len(items),
            "results": [item.to_dict(include_transcript=args.full) for item in items],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return _EXIT_OK

    if not items:
        print("未找到匹配的语音记忆")
        return _EXIT_OK

    print(f"找到 {len(items)} 条相关记忆：\n")
    for item in items:
        t_str = datetime.fromtimestamp(item.created_at).strftime("%H:%M")
        scene_label = (
            SCENE_LABELS_ZH[SceneType(item.scene)]
            if item.scene in {s.value for s in SceneType}
            else item.scene
        )
        spk = "、".join(item.speakers) if item.speakers else "未知"
        print(
            f"- [{item.recorded_date} {t_str}] [{scene_label}] "
            f"{item.source_name}（{item.duration_sec:.0f}s，说话人：{spk}）"
        )
        print(f"  文件：{item.markdown_path}")
        if item.bookmarks:
            print(f"  标记：{item.bookmarks[0]}")
        preview = (item.summary or item.transcript).strip().splitlines()
        if preview:
            snippet = " ".join(line.strip() for line in preview[:3])
            print(f"  摘要：{snippet[:140]}")
        if args.full and item.transcript:
            print("  原文：")
            for line in item.transcript.splitlines():
                print(f"    {line}")
        print()
    return _EXIT_OK


def cmd_day(args: argparse.Namespace) -> int:
    """拉取某一天的完整语音时间线与每日日记（支持 --json 供 Pi / CLI Agent 调用）."""
    import json

    from core.memory import MemoryStore
    from core.web_server import MemoryWebApp

    config = load_config()
    date_str = args.date or datetime.now().strftime("%Y-%m-%d")
    store = MemoryStore(config.paths.memory_db)
    app = MemoryWebApp(store, config)
    try:
        day = app.get_day(date_str)
    except ValueError as exc:
        print(f"参数错误：{exc}", file=sys.stderr)
        return _EXIT_ERROR

    if getattr(args, "json_output", False):
        print(json.dumps(day, ensure_ascii=False, indent=2))
        return _EXIT_OK

    print(f"# {day['date']}（共 {day['count']} 段，有效时长 {day['total_duration_sec']:.0f}s）")
    if day["speakers"]:
        print(f"人物：{', '.join(day['speakers'])}")
    if day["daily_journal"]:
        print("\n" + day["daily_journal"])
    for item in day["memories"]:
        print(f"\n- [{item['time']}] [{item['scene_label']}] {item['source_name']}")
        if item["summary"]:
            print(f"  {item['summary']}")
    return _EXIT_OK


def cmd_setup_agent(args: argparse.Namespace) -> int:
    """生成多 Agent 接入配置，并可选安装通用 SKILL.md."""
    from core.agent_setup import install_agent_skill, render_agent_snippet

    print(render_agent_snippet(args.agent))
    if args.install_skill:
        dest = install_agent_skill(target_dir=args.skill_dir)
        print(f"\n[OK] 已安装通用 Agent Skill：{dest}")
    return _EXIT_OK


def cmd_daily(args: argparse.Namespace) -> int:
    """生成某一天的《每日语音日记》，并支持可选推送与定时守护."""
    from core.memory import MemoryStore, generate_daily_journal
    from core.notifier import DailyDigestScheduler, Notifier, build_daily_digest_message
    from core.summarizer import SummarizeError

    config = load_config()
    mem_store = MemoryStore(config.paths.memory_db)

    if getattr(args, "schedule", False):
        stop_event = threading.Event()
        _install_shutdown_signals(stop_event)
        scheduler = DailyDigestScheduler(
            config,
            store=mem_store,
            use_llm=not args.no_llm,
        )
        print(
            f"每日简报定时推送守护已启动（每天 {config.daily_summary_time}，"
            f"渠道={config.notify.channel}，Ctrl+C 退出）"
        )
        scheduler.run_forever(stop_event=stop_event)
        return _EXIT_OK

    raw_date = (args.date or "").strip()
    date_str = (
        datetime.now().strftime("%Y-%m-%d")
        if (not raw_date or raw_date.lower() == "today")
        else raw_date
    )

    try:
        out_path = generate_daily_journal(
            date_str,
            memory_store=mem_store,
            config=config,
            use_llm=not args.no_llm,
        )
    except (ValueError, SummarizeError) as exc:
        print(f"生成每日语音日记失败：{exc}")
        return _EXIT_ERROR

    print(f"每日语音日记已生成：{out_path}")
    if getattr(args, "push", False):
        title, body = build_daily_digest_message(
            date_str,
            store=mem_store,
            daily_path=out_path,
            summary_only=config.notify.summary_only,
        )
        res = Notifier(config.notify).send(title, body, date_str=date_str)
        if res.sent:
            print(f"[OK] 已推送每日简报到 {res.channel}")
        else:
            print(f"[WARN] 推送未发出（{res.channel}）：{res.error}")
    return _EXIT_OK


def cmd_relabel(args: argparse.Namespace) -> int:
    """增量声纹重标注（优先复用缓存向量，跳过 ASR 重跑）."""
    from datetime import date as _date

    from core.memory import open_memory_store
    from core.relabeler import relabel_memories

    config = load_config()
    mem_store = open_memory_store(config)
    target_date: str | None = None
    if not getattr(args, "all", False):
        raw_date = (getattr(args, "date", None) or "today").strip()
        target_date = _date.today().isoformat() if raw_date.lower() == "today" else raw_date

    try:
        results = relabel_memories(
            config,
            mem_store,
            date_str=target_date,
            all_dates=bool(getattr(args, "all", False)),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"声纹重标注失败：{exc}")
        return _EXIT_ERROR

    if not results:
        print("没有找到需要重标注的记忆。")
        return _EXIT_OK

    for r in results:
        mode = "缓存秒级" if r.used_cache else "CAM++补算并缓存"
        print(f"  #{r.memory_id} [{mode}] {r.source_name} -> {r.speaker_counts}")
    print(f"重标注完成，共更新 {len(results)} 条记忆。")
    return _EXIT_OK


def cmd_reindex_vectors(args: argparse.Namespace) -> int:
    """为记忆库中所有记录重建本地语义向量索引."""
    from dataclasses import replace

    from core.embeddings import EmbeddingError
    from core.memory import open_memory_store

    config = load_config()
    if args.provider or args.model:
        emb = replace(
            config.embedding,
            provider=args.provider or config.embedding.provider,
            model=args.model or config.embedding.model,
        )
        config = replace(config, embedding=emb)

    if config.embedding.provider == "none":
        print("请先通过 --provider local（或 .env 设置 EMBEDDING_PROVIDER=local/ollama/openai）启用语义向量。")
        return _EXIT_ERROR

    store = open_memory_store(config)
    try:
        count = store.reindex_embeddings()
    except (ValueError, EmbeddingError) as exc:
        print(f"向量索引构建失败：{exc}")
        return _EXIT_ERROR
    print(f"[OK] 已为 {count} 条记忆构建语义向量索引（{config.embedding.provider}:{config.embedding.model}）")
    return _EXIT_OK


def cmd_web(args: argparse.Namespace) -> int:
    """启动本地个人语音记忆 Web 看板与 REST API."""
    import webbrowser

    from core.memory import open_memory_store
    from core.web_server import create_web_server

    config = load_config()
    store = open_memory_store(config)
    server = create_web_server(store, config, host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"Home Audio Brain Web 看板已启动：{url}（Ctrl+C 退出）")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nWeb 看板已停止")
    finally:
        server.server_close()
    return _EXIT_OK


def cmd_mcp(args: argparse.Namespace) -> int:
    """启动本地 stdio MCP Server，供本机其他 Agent 调用个人语音记忆."""
    from core.mcp_server import serve_stdio
    from core.memory import open_memory_store

    config = load_config()
    store = open_memory_store(config)
    allow_write = bool(getattr(args, "allow_write", False)) or config.mcp_allow_write
    serve_stdio(
        store,
        vault_dir=config.paths.vault,
        allow_write=allow_write,
    )
    return _EXIT_OK


def cmd_import_analysis(args: argparse.Namespace) -> int:
    """从 JSON 文件或 stdin (`-`) 回写外部 Agent 生成的结构化摘要、待办与每日日记."""
    import json

    from core.analysis_import import (
        AnalysisImportError,
        apply_analysis_payload,
        load_analysis_payload_from_source,
    )
    from core.memory import open_memory_store

    config = load_config()
    store = open_memory_store(config)
    try:
        payload = load_analysis_payload_from_source(args.source)
        report = apply_analysis_payload(
            payload,
            store=store,
            vault_dir=config.paths.vault,
            force=bool(args.force),
            dry_run=True if args.dry_run else None,
        )
    except AnalysisImportError as exc:
        if args.json_output:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"导入失败：{exc}")
        return _EXIT_ERROR

    if args.json_output:
        print(json.dumps({"ok": True, **report.to_dict()}, ensure_ascii=False, indent=2))
    else:
        tag = "[dry-run] " if report.dry_run else ""
        print(
            f"{tag}导入完成：更新 {len(report.updated_episodes)} 段，"
            f"跳过 {len(report.skipped_episodes)} 段，"
            f"写入承诺 {report.commitments_written} 条，"
            f"忽略承诺 {report.commitments_dismissed} 条，"
            f"说话人重映射 {report.speakers_remapped} 项"
        )
        if report.daily_journal_path:
            print(f"{tag}每日日记：{report.daily_journal_path}（{report.daily_journal_status}）")
    return _EXIT_OK


def cmd_discover_speakers(args: argparse.Namespace) -> int:
    """聚类发现近期高频未命名说话人候选簇."""
    import json

    from core.asr_diarize import load_ignored_voiceprint_profiles
    from core.memory import open_memory_store
    from core.voiceprint_discovery import discover_unknown_speakers

    config = load_config()
    store = open_memory_store(config)
    clusters = discover_unknown_speakers(
        store,
        config,
        days=args.days,
        min_cluster_size=args.min_samples,
    )
    ignored_profiles = load_ignored_voiceprint_profiles(config.asr.voiceprint_path)
    if args.json_output:
        print(
            json.dumps(
                {
                    "days": args.days,
                    "count": len(clusters),
                    "clusters": [c.to_dict() for c in clusters],
                    "ignored_profiles": ignored_profiles,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return _EXIT_OK

    if not clusters:
        print(f"近 {args.days} 天未发现高频未命名说话人簇（可先运行 relabel 补齐缓存向量）。")
    else:
        print(f"近 {args.days} 天发现 {len(clusters)} 个高频未命名说话人候选簇：")
        for c in clusters:
            print(f"\n  [{c.cluster_id}] 样本数={c.sample_count}，一致性={c.consistency:.3f}")
            for rep in c.representatives:
                print(f"    - ({rep.recorded_date} {rep.start_sec:.1f}s, #{rep.memory_id}) {rep.text[:70]}")
    if ignored_profiles:
        names_str = "、".join(f"{p['name']}({p['sample_count']})" for p in ignored_profiles)
        print(f"\n当前已屏蔽环境音/广播档案：{names_str}")
    return _EXIT_OK


def cmd_maintain(args: argparse.Namespace) -> int:
    """冷热分层存储维护（四重安全互锁，默认 dry-run，需 --apply 才删除）."""
    import json

    from core.maintenance import run_maintenance

    config = load_config()
    try:
        report = run_maintenance(
            config,
            retention_days=args.days,
            apply=bool(args.apply),
            vacuum=bool(args.vacuum),
        )
    except ValueError as exc:
        print(f"参数错误：{exc}")
        return _EXIT_ERROR

    if args.json_output:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return _EXIT_OK

    mode = "已执行清理" if args.apply else "只读预览（dry-run，加 --apply 执行删除）"
    print(f"存储维护 [{mode}]（保留阈值={report.retention_days} 天）")
    print(
        f"  候选文件：{len(report.candidates)} 个，"
        f"{'实际释放' if args.apply else '预计可释放'}：{report.reclaimed_bytes / (1024 * 1024):.2f} MB"
    )
    for cand in report.candidates[:20]:
        print(f"  - [{cand.kind}] {cand.path.name} ({cand.age_days:.1f} 天, {cand.size_bytes / (1024 * 1024):.2f} MB)")
    if len(report.candidates) > 20:
        print(f"  ... 其余 {len(report.candidates) - 20} 个文件已省略")
    if report.wal_checkpointed:
        print("  [OK] 已执行 SQLite WAL checkpoint")
    return _EXIT_OK


def _resolve_backup_password(password_env: str | None, *, confirm: bool = False) -> str:
    """安全获取备份/恢复密码：优先环境变量，否则交互式 getpass（禁止明文 CLI 参数）."""
    import getpass
    import os

    env_name = (password_env or "HAB_BACKUP_PASSWORD").strip()
    from_env = os.getenv(env_name, "").strip()
    if from_env:
        return from_env
    pw = getpass.getpass("请输入备份密码：")
    if confirm:
        pw2 = getpass.getpass("请再次确认密码：")
        if pw != pw2:
            raise ValueError("两次输入的密码不一致")
    return pw


def cmd_backup(args: argparse.Namespace) -> int:
    """一键打包本地大脑快照（SQLite 热备 + Vault + 声纹 + 热词，可选 AES-256-GCM 加密）."""
    import json
    from datetime import datetime as _dt

    from core.backup import BackupError, create_backup

    config = load_config()
    ext = ".hab.enc" if args.encrypt else ".tar.gz"
    out_path = (
        Path(args.output)
        if args.output
        else Path.cwd() / f"home-audio-brain-backup-{_dt.now().strftime('%Y%m%d-%H%M%S')}{ext}"
    )

    try:
        pw = _resolve_backup_password(args.password_env, confirm=True) if args.encrypt else None
        report = create_backup(
            config,
            out_path,
            include_archive=bool(args.include_archive),
            encrypt=bool(args.encrypt),
            password=pw,
        )
    except (BackupError, ValueError) as exc:
        print(f"备份失败：{exc}")
        return _EXIT_ERROR

    if args.json_output:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        enc_label = "AES-256-GCM 加密" if report.encrypted else "标准 .tar.gz"
        print(f"快照备份完成（{enc_label}）：{report.output_path}")
        print(
            f"  包含文件：{report.file_count} 个，"
            f"包体积：{report.archive_bytes / (1024 * 1024):.2f} MB"
            f"（不含 .env 与 inbox 原件）"
        )
    return _EXIT_OK


def cmd_restore(args: argparse.Namespace) -> int:
    """校验 SHA-256 并安全恢复本地快照（支持异机路径重定位）."""
    import json

    from core.backup import BackupError, _is_encrypted_blob, restore_backup

    config = load_config()
    src = Path(args.backup_file)
    try:
        pw = (
            _resolve_backup_password(args.password_env, confirm=False)
            if src.is_file() and _is_encrypted_blob(src)
            else None
        )
        report = restore_backup(
            src,
            config,
            password=pw,
            force=bool(args.force),
            dry_run=bool(args.dry_run),
        )
    except (BackupError, ValueError) as exc:
        print(f"恢复失败：{exc}")
        return _EXIT_ERROR

    if args.json_output:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        tag = "[dry-run] " if report.dry_run else ""
        print(
            f"{tag}快照校验与恢复完成：{report.file_count} 个文件（SHA-256 全量通过）"
        )
        if report.relocated_markdown_paths:
            print(f"  已自动重定位 {report.relocated_markdown_paths} 条跨机 Markdown 路径")
    return _EXIT_OK


def cmd_demo(args: argparse.Namespace) -> int:
    """启动零硬件交互式 Demo 沙盒（100% 隔离临时目录，绝不触碰真实 data/）."""
    import gc
    import json
    import os
    import webbrowser

    from core.demo import DemoSandboxError, build_demo_config, seed_trilingual_demo_sandbox
    from core.memory import MemoryStore
    from core.web_server import create_web_server

    auto_cleanup = args.keep_dir is None and not args.seed_only
    if args.keep_dir:
        sandbox_dir = Path(args.keep_dir).expanduser().resolve()
    else:
        sandbox_dir = Path(tempfile.mkdtemp(prefix="hab-demo-"))

    try:
        report, demo_locales = seed_trilingual_demo_sandbox(sandbox_dir)
    except DemoSandboxError as exc:
        if auto_cleanup:
            shutil.rmtree(sandbox_dir, ignore_errors=True)
        print(f"Demo 沙盒初始化失败：{exc}", file=sys.stderr)
        return _EXIT_ERROR

    if args.seed_only:
        if args.json_output:
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(f"Demo 沙盒已生成：{report.sandbox_dir}")
            print(
                f"  记忆：{report.memories_count} 段 | 音频：{report.audio_files_count} 个 WAV | "
                f"承诺：{report.commitments_count} 条 | 预置声纹：{', '.join(report.registered_voiceprints)} | "
                f"待发现未知声纹簇：{report.unknown_clusters_expected} 个"
            )
        return _EXIT_OK

    config = build_demo_config(sandbox_dir)
    store = MemoryStore(config.paths.memory_db)

    requested_port = args.port
    default_demo_port = int(os.getenv("PORT", "8766")) if os.getenv("PORT", "").isdigit() else 8766
    read_only = bool(getattr(args, "read_only", False))
    try:
        if requested_port is not None:
            server = create_web_server(
                store,
                config,
                host=args.host,
                port=requested_port,
                demo_mode=True,
                read_only=read_only,
                demo_locales=demo_locales,
            )
        else:
            try:
                server = create_web_server(
                    store,
                    config,
                    host=args.host,
                    port=default_demo_port,
                    demo_mode=True,
                    read_only=read_only,
                    demo_locales=demo_locales,
                )
            except OSError:
                server = create_web_server(
                    store,
                    config,
                    host=args.host,
                    port=0,
                    demo_mode=True,
                    read_only=read_only,
                    demo_locales=demo_locales,
                )
    except OSError as exc:
        if auto_cleanup:
            shutil.rmtree(sandbox_dir, ignore_errors=True)
        print(f"无法监听端口 {args.host}:{requested_port or default_demo_port}：{exc}", file=sys.stderr)
        return _EXIT_ERROR

    actual_port = int(server.server_address[1])
    url = f"http://{args.host}:{actual_port}"
    print("=" * 60)
    print(f"Home Audio Brain · 零硬件交互式 Demo 沙盒已启动：{url}")
    print(f"隔离目录：{sandbox_dir}（{'退出自动清理' if auto_cleanup else '持久保留'}，绝不触碰真实 data/）")
    print(
        f"示例数据：{report.memories_count} 段记忆 / {report.audio_files_count} 个可回放 WAV / "
        f"{report.unknown_clusters_expected} 个未知声纹簇 / 情绪光谱 & 承诺拖延雷达"
    )
    print("提示：可放心点句听原声、在「发现常客」一键认人、在「周度复盘」看情绪光谱，按 Ctrl+C 退出。")
    print("=" * 60)

    def _on_term(_signum: int, _frame: object) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    sigterm = getattr(signal, "SIGTERM", None)
    if sigterm is not None:
        try:
            signal.signal(sigterm, _on_term)
        except (ValueError, OSError):
            pass

    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDemo 沙盒已停止")
    finally:
        server.server_close()
        del store
        gc.collect()
        if auto_cleanup:
            shutil.rmtree(sandbox_dir, ignore_errors=True)
            print("已自动清理临时沙盒目录。")
    return _EXIT_OK


def cmd_pack(args: argparse.Namespace) -> int:
    """按主题、人物或时间窗口打包遵守 Token 预算且默认隔离私密的 Agent 上下文包."""
    import json

    from core.asr_diarize import load_effective_ignored_speakers
    from core.context_pack import build_context_pack
    from core.memory import open_memory_store

    config = load_config()
    store = open_memory_store(config)
    try:
        pack = build_context_pack(
            store,
            query=args.query or "",
            person=args.person,
            scene=args.scene,
            date=args.date,
            date_from=args.date_from,
            date_to=args.date_to,
            days=args.days,
            max_tokens=args.max_tokens,
            output_format=args.format,
            include_private=bool(args.include_private),
            include_quotes=not bool(args.no_quotes),
            ignored_speakers=load_effective_ignored_speakers(config.asr),
        )
    except ValueError as exc:
        print(f"打包参数错误：{exc}", file=sys.stderr)
        return _EXIT_ERROR

    if args.output:
        out_path = Path(args.output).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(pack.rendered_text + "\n", encoding="utf-8")
        if not args.json_output:
            print(
                f"[OK] 上下文包已写入：{out_path}（格式={pack.format}，"
                f"估算 {pack.estimated_tokens}/{pack.max_tokens} tokens，"
                f"记忆 {len(pack.episodes)} 段，承诺 {len(pack.commitments)} 条）"
            )
            return _EXIT_OK

    if args.json_output:
        print(json.dumps(pack.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(pack.rendered_text)
    return _EXIT_OK


def cmd_export(args: argparse.Namespace) -> int:
    """导出可分享的 Markdown / JSONL / TXT 归档（支持 PII 脱敏与说话人代号化）."""
    import json

    from core.exporter import export_memories, validate_export_output_path
    from core.memory import open_memory_store

    config = load_config()
    store = open_memory_store(config)

    # `--redact` 开启 PII 脱敏；若用户显式传 `--no-redact` 则关闭
    redact_enabled = bool(args.redact) and not bool(args.no_redact)
    if not args.redact and not args.no_redact:
        # 默认开启脱敏护栏，避免意外明文导出敏感信息
        redact_enabled = True

    try:
        result = export_memories(
            store,
            query=args.query or "",
            person=args.person,
            scene=args.scene,
            date=args.date,
            date_from=args.date_from,
            date_to=args.date_to,
            days=args.days,
            output_format=args.format,
            redact=redact_enabled,
            alias_speakers=bool(args.alias_speakers),
            redact_terms=args.redact_terms,
            summary_only=bool(args.summary_only),
            include_private=bool(args.include_private),
            limit=args.limit,
        )
    except ValueError as exc:
        print(f"导出参数错误：{exc}", file=sys.stderr)
        return _EXIT_ERROR

    if args.output:
        try:
            out_path = validate_export_output_path(
                Path(args.output),
                protected_paths=(config.paths.memory_db, config.paths.db),
            )
        except ValueError as exc:
            print(f"导出路径错误：{exc}", file=sys.stderr)
            return _EXIT_ERROR
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(result.rendered_text, encoding="utf-8")
        if args.json_output:
            payload = result.to_dict(include_text=False)
            payload["output_path"] = str(out_path)
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(
                f"[OK] 已导出至：{out_path}（格式={result.format}，"
                f"记忆 {result.episodes_count} 段，承诺 {result.commitments_count} 条，"
                f"脱敏 {result.total_redactions} 处，屏蔽私密 {result.withheld_private_memories} 段）"
            )
        return _EXIT_OK

    if args.json_output:
        print(json.dumps(result.to_dict(include_text=True), ensure_ascii=False, indent=2))
    else:
        print(result.rendered_text, end="")
    return _EXIT_OK


def cmd_digest(args: argparse.Namespace) -> int:
    """生成周度/周期复盘、语音情绪光谱与承诺拖延雷达."""
    import json

    from core.digest import build_digest, render_digest_markdown, save_digest_markdown
    from core.memory import open_memory_store

    config = load_config()
    store = open_memory_store(config)
    try:
        digest = build_digest(
            store,
            config,
            week=args.week if args.days is None else None,
            days=args.days,
            stale_days=args.stale_days,
        )
    except ValueError as exc:
        print(f"生成复盘失败：{exc}")
        return _EXIT_ERROR

    saved_path: Path | None = None
    if args.save:
        saved_path = save_digest_markdown(digest, config.paths.vault)

    if args.json_output:
        payload = {**digest, "saved_path": str(saved_path) if saved_path else None}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return _EXIT_OK

    print(render_digest_markdown(digest))
    if saved_path:
        print(f"已保存周报：{saved_path}")
    return _EXIT_OK


def cmd_commitments(args: argparse.Namespace) -> int:
    """查看或更新口头承诺/待办闭环状态."""
    import json

    from core.memory import MemoryStore

    config = load_config()
    store = MemoryStore(config.paths.memory_db)
    action = args.comm_action

    if action == "list":
        items = store.list_commitments(
            status=args.status,
            person=args.person,
            limit=args.limit,
        )
        if getattr(args, "json_output", False):
            print(
                json.dumps(
                    {
                        "count": len(items),
                        "commitments": [c.to_dict() for c in items],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return _EXIT_OK
        if not items:
            print("暂无符合条件的口头承诺")
            return _EXIT_OK
        for c in items:
            due = f"（{c.due_date or c.due_hint}）" if (c.due_date or c.due_hint) else ""
            cp = f" -> {c.counterparty}" if c.counterparty else ""
            print(f"#{c.id} [{c.status}] [{c.owner}{cp}] {c.content}{due}")
        return _EXIT_OK

    new_status = {"done": "done", "dismiss": "dismissed", "reopen": "open"}[action]
    updated = store.update_commitment_status(args.id, new_status)
    if updated is None:
        print(f"未找到承诺 #{args.id}", file=sys.stderr)
        return _EXIT_ERROR
    if getattr(args, "json_output", False):
        print(json.dumps(updated.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"[OK] 承诺 #{updated.id} 已标记为 {updated.status}：{updated.content}")
    return _EXIT_OK


def cmd_person(args: argparse.Namespace) -> int:
    """查看某位联系人的互动档案与未闭环承诺."""
    import json

    from core.memory import MemoryStore

    config = load_config()
    store = MemoryStore(config.paths.memory_db)
    try:
        profile = store.get_person_profile(args.name, limit=args.limit)
    except ValueError as exc:
        print(f"参数错误：{exc}", file=sys.stderr)
        return _EXIT_ERROR

    if getattr(args, "json_output", False):
        print(json.dumps(profile, ensure_ascii=False, indent=2))
        return _EXIT_OK

    print(
        f"# 人物档案：{profile['name']}（互动 {profile['interaction_count']} 次，"
        f"最近 {profile['last_seen'] or '无'}）"
    )
    if profile["open_commitments"]:
        print("\n未闭环承诺：")
        for c in profile["open_commitments"]:
            print(f"- #{c['id']} [{c['owner']}] {c['content']}")
    if profile["recent_memories"]:
        print("\n最近对话：")
        for m in profile["recent_memories"]:
            print(f"- [{m['date']} {m['time']}] {m['summary'] or m['source_name']}")
    return _EXIT_OK


def cmd_hotwords(args: argparse.Namespace) -> int:
    """管理个人热词词典或回刷历史同音错词."""
    import json

    from core.hotwords import (
        HotwordGlossary,
        apply_hotwords_to_history,
        parse_aliases_input,
        remove_hotword,
        upsert_hotword,
    )
    from core.memory import open_memory_store

    config = load_config()
    hw_path = config.paths.effective_hotwords_path
    action = args.hw_action

    if action == "list":
        glossary = HotwordGlossary.from_file(hw_path)
        items = [e.to_dict() for e in glossary.entries]
        if getattr(args, "json_output", False):
            print(
                json.dumps(
                    {"path": str(hw_path), "count": len(items), "entries": items},
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return _EXIT_OK
        if not items:
            print(f"热词表为空（路径：{hw_path}）")
            return _EXIT_OK
        for item in items:
            al = f" <= {', '.join(item['aliases'])}" if item["aliases"] else ""
            print(f"- {item['canonical']}{al}")
        return _EXIT_OK

    if action == "remove":
        try:
            removed = remove_hotword(hw_path, args.canonical)
        except ValueError as exc:
            print(f"参数错误：{exc}", file=sys.stderr)
            return _EXIT_ERROR
        if getattr(args, "json_output", False):
            print(
                json.dumps(
                    {"path": str(hw_path), "canonical": args.canonical.strip(), "removed": removed},
                    ensure_ascii=False,
                    indent=2,
                )
            )
        elif removed:
            print(f"[OK] 已删除热词：{args.canonical.strip()}")
        else:
            print(f"未找到热词：{args.canonical.strip()}", file=sys.stderr)
            return _EXIT_ERROR
        return _EXIT_OK

    if action == "apply-history":
        store = open_memory_store(config)
        report = apply_hotwords_to_history(
            store,
            config,
            dry_run=not bool(args.apply),
            days=max(0, int(args.days or 0)),
        )
        if getattr(args, "json_output", False):
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
            return _EXIT_OK
        tag = "[dry-run 预览，加 --apply 正式写入] " if report.dry_run else "[已正式回刷] "
        print(
            f"{tag}扫描 {report.scanned_memories} 段记忆，"
            f"命中 {report.affected_memories} 段（共替换 {report.total_replacements} 处，"
            f"承诺 {report.commitments_updated} 条，Episode MD {report.episode_files_updated} 篇，"
            f"每日日记 {report.daily_files_updated} 篇）"
        )
        for p in report.previews[:10]:
            print(f"  - #{p.memory_id} ({p.recorded_date} {p.source_name}, {p.replacements} 处)")
            print(f"      前: {p.sample_before}")
            print(f"      后: {p.sample_after}")
        return _EXIT_OK

    # action == "add"
    try:
        aliases = parse_aliases_input(args.alias)
        entry = upsert_hotword(
            hw_path,
            args.canonical,
            aliases,
            replace_aliases=bool(getattr(args, "replace", False)),
        )
    except ValueError as exc:
        print(f"热词校验失败：{exc}", file=sys.stderr)
        return _EXIT_ERROR

    backfill_dict: dict[str, object] | None = None
    if getattr(args, "apply_history", False):
        store = open_memory_store(config)
        bf_report = apply_hotwords_to_history(store, config, dry_run=False)
        backfill_dict = bf_report.to_dict()

    if getattr(args, "json_output", False):
        payload: dict[str, object] = {
            "path": str(hw_path),
            "canonical": entry.canonical,
            "aliases": list(entry.aliases),
        }
        if backfill_dict is not None:
            payload["backfill"] = backfill_dict
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"[OK] 已写入热词：{entry.canonical}（路径：{hw_path}）")
        if backfill_dict is not None:
            print(
                f"[OK] 已同步回刷历史记忆：替换 {backfill_dict['total_replacements']} 处"
                f"（影响 {backfill_dict['affected_memories']} 段记忆）"
            )
    return _EXIT_OK


def cmd_listen(args: argparse.Namespace) -> int:
    """启动桌面端伴随收音（solo 防外放独白模式 / meeting 会议双轨模式）."""
    from core.desktop_capture import (
        DesktopCaptureUnavailable,
        DualTrackMeetingSession,
        LoopbackPlaybackMonitor,
        SoloCaptureSession,
        SoundDeviceMicSource,
        WasapiLoopbackSource,
    )
    from core.speech_segmenter import SegmentPolicy

    config = load_config()
    config.paths.ensure_dirs()
    stop_event = threading.Event()
    _install_shutdown_signals(stop_event)

    device = int(args.device) if args.device and args.device.isdigit() else args.device
    policy = SegmentPolicy(skip_high_playback=not args.no_playback_filter)

    playback_monitor: LoopbackPlaybackMonitor | None = None
    try:
        mic = SoundDeviceMicSource(device=device, stop_event=stop_event)
        if args.mode == "meeting":
            loopback = WasapiLoopbackSource(stop_event=stop_event)
            session = DualTrackMeetingSession(
                config.paths.inbox,
                policy=policy,
                on_saved=lambda p: print(f"[OK] 已保存会议片段：{p.name}"),
            )
            print("桌面会议双轨收音已启动（Ctrl+C 停止）…")
            session.run_paired(mic, loopback)
        else:
            playback_cb = None
            if not args.no_playback_filter and sys.platform == "win32":
                try:
                    __import__("pyaudiowpatch")
                    playback_monitor = LoopbackPlaybackMonitor(
                        WasapiLoopbackSource(stop_event=stop_event),
                        stop_event=stop_event,
                    )
                    playback_monitor.start()
                    playback_cb = playback_monitor.is_active
                    print("已启用 WASAPI 系统外放过滤。")
                except ImportError:
                    print("[INFO] 未安装 pyaudiowpatch，solo 模式暂不启用外放检测。")
            solo = SoloCaptureSession(
                config.paths.inbox,
                policy=policy,
                on_saved=lambda p: print(f"[OK] 已保存桌面片段：{p.name}"),
            )
            print("桌面伴随收音已启动（Ctrl+C 停止）…")
            solo.run(mic, is_playback_active=playback_cb)
    except DesktopCaptureUnavailable as exc:
        print(f"桌面收音不可用：{exc}", file=sys.stderr)
        return _EXIT_ERROR
    finally:
        if playback_monitor is not None:
            playback_monitor.stop()
    return _EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audio-brain",
        description="个人全天候语音记忆与 AI 自动化分析管线",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("-v", "--verbose", action="store_true", help="详细日志")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doctor = sub.add_parser("doctor", help="环境与记忆库自检")
    p_doctor.set_defaults(func=cmd_doctor)

    p_scan = sub.add_parser("scan", help="扫描 inbox 并入队")
    p_scan.set_defaults(func=cmd_scan)

    p_status = sub.add_parser("status", help="查看任务状态")
    p_status.add_argument("--limit", type=int, default=15, help="最近任务条数")
    p_status.add_argument("--json", dest="json_output", action="store_true", help="输出机器可读 JSON")
    p_status.set_defaults(func=cmd_status)

    p_process = sub.add_parser("process", help="处理单个音频文件")
    p_process.add_argument("audio", help="音频文件路径")
    p_process.add_argument("--dry-run", action="store_true", help="只打印计划")
    p_process.add_argument(
        "--preprocess-only", action="store_true", help="只跑 FFmpeg 预处理，不做 ASR"
    )
    p_process.add_argument(
        "--no-summary",
        action="store_true",
        help="跑完 ASR/声纹后跳过 LLM，直接输出纯转写 Markdown 并入记忆库",
    )
    p_process.add_argument("--keep-wav", action="store_true", help="保留中间 ASR WAV")
    p_process.add_argument(
        "--language", default="auto", help="ASR 语言（默认 auto，可选 zh/en 等）"
    )
    p_process.add_argument(
        "--scene",
        default="auto",
        choices=["auto", "monologue", "social", "meeting", "ambient"],
        help="场景类型（默认 auto 自动分流）",
    )
    p_process.set_defaults(func=cmd_process)

    p_worker = sub.add_parser("worker", help="从状态机领取任务并执行完整处理")
    p_worker.add_argument(
        "--once", action="store_true", help="处理完当前所有待办任务后退出"
    )
    p_worker.add_argument("--no-summary", action="store_true", help="跳过 LLM 提炼")
    p_worker.add_argument("--keep-wav", action="store_true", help="保留中间 ASR WAV")
    p_worker.add_argument("--language", default="auto", help="ASR 语言（默认 auto）")
    p_worker.add_argument(
        "--poll-interval", type=float, default=2.0, help="空闲轮询间隔秒数"
    )
    p_worker.set_defaults(func=cmd_worker)

    p_watch = sub.add_parser("watch", help="持续监听 inbox")
    p_watch.add_argument(
        "--with-worker", action="store_true", help="同时启动 Worker 自动消费队列"
    )
    p_watch.add_argument(
        "--with-usb", action="store_true", help="同时监听 USB 录音设备自动拷贝"
    )
    p_watch.add_argument(
        "--no-summary", action="store_true", help="配合 --with-worker 跳过 LLM 提炼"
    )
    p_watch.set_defaults(func=cmd_watch)

    p_reg = sub.add_parser("register-voice", help="注册本人或熟人的 CAM++ 声纹")
    p_reg.add_argument("audio", nargs="+", help="干声音频路径（建议 15-30 秒）")
    p_reg.add_argument(
        "--name",
        default=None,
        help="说话人姓名（不填注册为本人 [我]；填姓名如 老王 则存入多人声纹库）",
    )
    p_reg.add_argument("-o", "--output", type=Path, default=None, help="自定义 .npy 路径")
    p_reg.add_argument("--no-preprocess", action="store_true", help="跳过 FFmpeg 预处理")
    p_reg.add_argument(
        "--merge",
        action="store_true",
        help="增量校准：若已有声纹则按多姿态原型融合，而非覆盖",
    )
    p_reg.add_argument(
        "--ignore",
        action="store_true",
        help="标记为环境音/广播屏蔽档案（需配合 --name，转写流自动折叠且不计入人物图谱）",
    )
    p_reg.set_defaults(func=cmd_register_voice)

    p_usb = sub.add_parser("pull-usb", help="从 USB 录音设备拷贝新音频到 inbox")
    p_usb.add_argument("--once", action="store_true", help="扫描一次后退出")
    p_usb.add_argument(
        "--raw-archive",
        type=Path,
        default=None,
        help="同步保存无损原始 WAV 的冷归档目录（如 D:\\VoiceArchive\\raw）",
    )
    p_usb.add_argument(
        "--delete-source",
        action="store_true",
        help="仅在 100%% MD5 校验通过后安全删除 USB 源文件（释放录音笔空间）",
    )
    p_usb.set_defaults(func=cmd_pull_usb)

    p_search = sub.add_parser("search", help="全文检索个人语音记忆")
    p_search.add_argument("query", nargs="?", default="", help="搜索关键词（中英文均可）")
    p_search.add_argument(
        "--scene",
        default=None,
        choices=["monologue", "social", "meeting", "ambient"],
        help="按场景过滤",
    )
    p_search.add_argument("--date", default=None, help="按日期过滤（YYYY-MM-DD）")
    p_search.add_argument("--date-from", default=None, help="起始日期（YYYY-MM-DD）")
    p_search.add_argument("--date-to", default=None, help="结束日期（YYYY-MM-DD）")
    p_search.add_argument("--speaker", default=None, help="按说话人过滤（如 我 / 老王）")
    p_search.add_argument("--limit", type=int, default=10, help="最多返回条数")
    p_search.add_argument("--full", action="store_true", help="同时打印原始转写")
    p_search.add_argument("--json", dest="json_output", action="store_true", help="输出机器可读 JSON（适配 Pi / CLI Agent）")
    p_search.set_defaults(func=cmd_search)

    p_day = sub.add_parser("day", help="拉取某一天的完整语音记忆时间线与日记")
    p_day.add_argument("date", nargs="?", default=None, help="日期 YYYY-MM-DD（默认今天）")
    p_day.add_argument("--json", dest="json_output", action="store_true", help="输出机器可读 JSON")
    p_day.set_defaults(func=cmd_day)

    p_setup = sub.add_parser(
        "setup-agent",
        help="生成 Claude Code / Codex / Cursor / Antigravity / Pi 接入配置并可选安装 Skill",
    )
    p_setup.add_argument(
        "agent",
        nargs="?",
        default="all",
        choices=["claude-code", "codex", "cursor", "antigravity", "pi", "all"],
        help="目标 Agent（默认 all）",
    )
    p_setup.add_argument(
        "--install-skill",
        action="store_true",
        help="自动将带本机路径的 SKILL.md 安装到 ~/.agents/skills/home-audio-brain/",
    )
    p_setup.add_argument(
        "--skill-dir",
        type=Path,
        default=None,
        help="自定义 Skill 安装目录（默认 ~/.agents/skills/home-audio-brain）",
    )
    p_setup.set_defaults(func=cmd_setup_agent)

    p_daily = sub.add_parser("daily", help="生成某一天的《每日语音日记》并可选推送")
    p_daily.add_argument(
        "--date", default=None, help="日期 YYYY-MM-DD 或 today（默认今天）"
    )
    p_daily.add_argument(
        "--no-llm",
        action="store_true",
        help="不调用 LLM，直接按时间线 + 口头标记生成离线版每日日记",
    )
    p_daily.add_argument(
        "--push",
        action="store_true",
        help="生成后按 NOTIFY_CHANNEL 推送简报",
    )
    p_daily.add_argument(
        "--schedule",
        action="store_true",
        help="常驻按 DAILY_SUMMARY_TIME 每天定时自动汇总并推送",
    )
    p_daily.set_defaults(func=cmd_daily)

    p_relabel = sub.add_parser(
        "relabel",
        help="增量声纹重标注（优先复用缓存向量，跳过 ASR）",
    )
    p_relabel.add_argument(
        "--date", default="today", help="目标日期 YYYY-MM-DD 或 today（默认 today）"
    )
    p_relabel.add_argument(
        "--all", action="store_true", help="重标注全部历史记忆"
    )
    p_relabel.set_defaults(func=cmd_relabel)

    p_reindex = sub.add_parser(
        "reindex-vectors", help="为全部历史记忆构建本地语义向量索引（单文件 SQLite）"
    )
    p_reindex.add_argument(
        "--provider",
        default=None,
        choices=["local", "ollama", "openai"],
        help="覆盖 .env 中的 EMBEDDING_PROVIDER",
    )
    p_reindex.add_argument(
        "--model",
        default=None,
        help="覆盖 .env 中的 EMBEDDING_MODEL（如 BAAI/bge-small-zh-v1.5）",
    )
    p_reindex.set_defaults(func=cmd_reindex_vectors)

    p_web = sub.add_parser(
        "web", help="启动本地电子日记日历 Web 看板与 REST API"
    )
    p_web.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    p_web.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")
    p_web.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    p_web.set_defaults(func=cmd_web)

    p_mcp = sub.add_parser(
        "mcp", help="启动本地 stdio MCP Server（供本机其他 Agent 调用个人记忆）"
    )
    p_mcp.add_argument(
        "--allow-write",
        action="store_true",
        help="显式启用 MCP 写工具（import_memory_analysis / write_daily_journal / update_commitment_status）",
    )
    p_mcp.set_defaults(func=cmd_mcp)

    p_import = sub.add_parser(
        "import-analysis",
        help="从 JSON 文件或 stdin (-) 回写外部 Agent 的结构化摘要、待办与每日日记",
    )
    p_import.add_argument(
        "source",
        help="JSON 文件路径，或 '-' 从 stdin 读取",
    )
    p_import.add_argument(
        "--dry-run", action="store_true", help="仅校验并预览变更，不写入数据库或文件"
    )
    p_import.add_argument(
        "--force", action="store_true", help="允许覆盖已有摘要与已有每日日记"
    )
    p_import.add_argument(
        "--json", dest="json_output", action="store_true", help="输出 JSON"
    )
    p_import.set_defaults(func=cmd_import_analysis)

    p_discover = sub.add_parser(
        "discover-speakers",
        help="基于缓存的 192 维向量聚类发现高频未命名熟人",
    )
    p_discover.add_argument("--days", type=int, default=14, help="扫描近 N 天（0 表示全部，默认 14）")
    p_discover.add_argument("--min-samples", type=int, default=3, help="最小成簇片段数（默认 3）")
    p_discover.add_argument("--json", dest="json_output", action="store_true", help="输出 JSON")
    p_discover.set_defaults(func=cmd_discover_speakers)

    p_maint = sub.add_parser(
        "maintain",
        help="冷热分层清理超期热区原件与孤立临时文件（默认 dry-run，加 --apply 执行）",
    )
    p_maint.add_argument("--days", type=int, default=None, help="覆盖 HOT_RETENTION_DAYS（至少 1 天）")
    p_maint.add_argument("--apply", action="store_true", help="真正执行删除（不加则仅预览）")
    p_maint.add_argument("--vacuum", action="store_true", help="清理后顺便对 SQLite 执行 WAL checkpoint")
    p_maint.add_argument("--json", dest="json_output", action="store_true", help="输出 JSON")
    p_maint.set_defaults(func=cmd_maintain)

    p_backup = sub.add_parser(
        "backup",
        help="一键打包本地大脑快照（SQLite 热备 + Vault + 声纹 + 热词，可选加密）",
    )
    p_backup.add_argument("-o", "--output", default=None, help="输出快照路径（.tar.gz 或 .hab.enc）")
    p_backup.add_argument("--include-archive", action="store_true", help="一并打包 archive/ 压缩音频")
    p_backup.add_argument("--encrypt", action="store_true", help="使用 AES-256-GCM 密码加密快照")
    p_backup.add_argument(
        "--password-env",
        default="HAB_BACKUP_PASSWORD",
        help="读取密码的环境变量名（默认 HAB_BACKUP_PASSWORD，未设置则交互输入）",
    )
    p_backup.add_argument("--json", dest="json_output", action="store_true", help="输出 JSON")
    p_backup.set_defaults(func=cmd_backup)

    p_restore = sub.add_parser(
        "restore",
        help="校验 SHA-256 并安全恢复本地快照（支持异机恢复与 dry-run）",
    )
    p_restore.add_argument("backup_file", help="快照文件路径（.tar.gz 或 .hab.enc）")
    p_restore.add_argument("--dry-run", action="store_true", help="仅解密并校验 SHA-256，不写入目标目录")
    p_restore.add_argument("--force", action="store_true", help="允许覆盖目标目录已有记忆库")
    p_restore.add_argument(
        "--password-env",
        default="HAB_BACKUP_PASSWORD",
        help="读取解密密码的环境变量名（默认 HAB_BACKUP_PASSWORD）",
    )
    p_restore.add_argument("--json", dest="json_output", action="store_true", help="输出 JSON")
    p_restore.set_defaults(func=cmd_restore)

    p_demo = sub.add_parser(
        "demo",
        help="启动零硬件交互式 Demo 沙盒（100%% 隔离临时目录，30 秒体验全部核心功能）",
    )
    p_demo.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    p_demo.add_argument(
        "--port",
        type=int,
        default=None,
        help="监听端口（默认 8766，被占用时自动回退空闲端口）",
    )
    p_demo.add_argument("--open", action="store_true", help="启动后自动用默认浏览器打开")
    p_demo.add_argument(
        "--keep-dir",
        default=None,
        help="将沙盒数据持久化到指定目录（退出时不删除；严禁指向真实 data/models）",
    )
    p_demo.add_argument(
        "--seed-only",
        action="store_true",
        help="仅生成沙盒数据并退出，不启动 Web Server",
    )
    p_demo.add_argument(
        "--read-only",
        action="store_true",
        help="公网只读演示模式（允许试听原声、AI 打包与脱敏导出，拦截全部写入/删除接口）",
    )
    p_demo.add_argument("--json", dest="json_output", action="store_true", help="输出 JSON（配合 --seed-only）")
    p_demo.set_defaults(func=cmd_demo)

    p_pack = sub.add_parser(
        "pack",
        help="生成遵守 Token 预算且自动隔离私密记忆的 AI Agent 上下文包（支持 Markdown / Claude XML / JSON）",
    )
    p_pack.add_argument("query", nargs="?", default="", help="可选检索主题或自然语言查询（留空默认打包近 7 天）")
    p_pack.add_argument("--person", default=None, help="按说话人或承诺相关人物过滤")
    p_pack.add_argument(
        "--scene",
        default=None,
        choices=["monologue", "social", "meeting", "ambient"],
        help="按场景过滤",
    )
    p_pack.add_argument("--date", default=None, help="指定单日（YYYY-MM-DD）")
    p_pack.add_argument("--date-from", default=None, help="起始日期（YYYY-MM-DD）")
    p_pack.add_argument("--date-to", default=None, help="结束日期（YYYY-MM-DD）")
    p_pack.add_argument("--days", type=int, default=None, help="打包最近 N 天")
    p_pack.add_argument("--max-tokens", type=int, default=2400, help="Token 预算上限（250~32000，默认 2400）")
    p_pack.add_argument(
        "--format",
        default="markdown",
        choices=["markdown", "xml", "json"],
        help="输出格式：markdown（通用）/ xml（Claude 友好）/ json",
    )
    p_pack.add_argument("--no-quotes", action="store_true", help="仅打包摘要与承诺，不附带原声原句")
    p_pack.add_argument("--include-private", action="store_true", help="显式允许包含 private 私密记忆与关联承诺")
    p_pack.add_argument("-o", "--output", default=None, help="将上下文包写入文件而非打印到终端")
    p_pack.add_argument("--json", dest="json_output", action="store_true", help="输出包含元数据的完整 JSON")
    p_pack.set_defaults(func=cmd_pack)

    p_export = sub.add_parser(
        "export",
        help="隐私脱敏导出语音记忆与承诺（默认剔除私密记忆与本机路径，支持手机号/邮箱/证件/卡号/密钥与说话人代号脱敏）",
    )
    p_export.add_argument("query", nargs="?", default="", help="可选检索主题（留空默认导出近 30 天）")
    p_export.add_argument("--person", default=None, help="按说话人或承诺相关人物过滤")
    p_export.add_argument(
        "--scene",
        default=None,
        choices=["monologue", "social", "meeting", "ambient"],
        help="按场景过滤",
    )
    p_export.add_argument("--date", default=None, help="指定单日（YYYY-MM-DD）")
    p_export.add_argument("--date-from", default=None, help="起始日期（YYYY-MM-DD）")
    p_export.add_argument("--date-to", default=None, help="结束日期（YYYY-MM-DD）")
    p_export.add_argument("--days", type=int, default=None, help="导出最近 N 天")
    p_export.add_argument("--limit", type=int, default=200, help="最多导出记忆段数（默认 200）")
    p_export.add_argument(
        "--format",
        default="markdown",
        choices=["markdown", "jsonl", "txt"],
        help="导出格式：markdown（默认）/ jsonl / txt",
    )
    p_export.add_argument(
        "--redact",
        action="store_true",
        help="启用确定性 PII 敏感信息脱敏（手机号/邮箱/身份证/银行卡/API Key/IP，默认已开启）",
    )
    p_export.add_argument(
        "--no-redact",
        action="store_true",
        help="显式关闭 PII 敏感信息正则脱敏",
    )
    p_export.add_argument(
        "--alias-speakers",
        action="store_true",
        help="将说话人姓名全字段匿名代号化（本人 -> [ME]，他人 -> [PERSON_A]/[PERSON_B]…）",
    )
    p_export.add_argument(
        "--redact-terms",
        default="",
        help="额外自定义敏感词（逗号分隔，如 内部项目,某客户，统一脱敏为 [TERM_N]）",
    )
    p_export.add_argument(
        "--summary-only",
        action="store_true",
        help="仅导出摘要、口头标记与承诺，不包含原始对话全文",
    )
    p_export.add_argument(
        "--include-private",
        action="store_true",
        help="显式允许包含 private 私密记忆与连带承诺",
    )
    p_export.add_argument("-o", "--output", default=None, help="导出文件路径（自动校验不覆盖核心数据库与 .env）")
    p_export.add_argument("--json", dest="json_output", action="store_true", help="输出结构化导出结果 JSON")
    p_export.set_defaults(func=cmd_export)

    p_digest = sub.add_parser(
        "digest",
        help="生成周度/周期复盘、语音情绪光谱与承诺拖延雷达",
    )
    p_digest.add_argument(
        "--week",
        default="current",
        help="目标 ISO 周：current / last / YYYY-Www（默认 current）",
    )
    p_digest.add_argument("--days", type=int, default=None, help="改为统计近 N 天（覆盖 --week）")
    p_digest.add_argument("--stale-days", type=int, default=7, help="拖延承诺判定天数阈值（默认 7）")
    p_digest.add_argument("--save", action="store_true", help="将周报 Markdown 写入 vault/weekly/")
    p_digest.add_argument("--json", dest="json_output", action="store_true", help="输出 JSON")
    p_digest.set_defaults(func=cmd_digest)

    p_comm = sub.add_parser("commitments", help="查看与管理口头承诺闭环状态")
    comm_sub = p_comm.add_subparsers(dest="comm_action", required=True)
    p_comm_list = comm_sub.add_parser("list", help="列出承诺待办")
    p_comm_list.add_argument("--person", default=None, help="按相关人物过滤")
    p_comm_list.add_argument(
        "--status",
        default="open",
        choices=["open", "done", "dismissed", "all"],
        help="按状态过滤（默认 open）",
    )
    p_comm_list.add_argument("--limit", type=int, default=30, help="最多返回条数")
    p_comm_list.add_argument("--json", dest="json_output", action="store_true", help="输出 JSON")
    p_comm_list.set_defaults(func=cmd_commitments)

    for act, help_text in (
        ("done", "标记承诺已完成"),
        ("dismiss", "忽略该承诺"),
        ("reopen", "重新打开承诺"),
    ):
        p_act = comm_sub.add_parser(act, help=help_text)
        p_act.add_argument("id", type=int, help="承诺 ID")
        p_act.add_argument("--json", dest="json_output", action="store_true", help="输出 JSON")
        p_act.set_defaults(func=cmd_commitments)

    p_person = sub.add_parser("person", help="查看人物互动档案与未闭环承诺")
    p_person.add_argument("name", help="说话人或联系人姓名")
    p_person.add_argument("--limit", type=int, default=15, help="最近对话条数")
    p_person.add_argument("--json", dest="json_output", action="store_true", help="输出 JSON")
    p_person.set_defaults(func=cmd_person)

    p_hw = sub.add_parser("hotwords", help="管理个人专有名词热词词典与历史同音错词回刷")
    hw_sub = p_hw.add_subparsers(dest="hw_action", required=True)
    p_hw_list = hw_sub.add_parser("list", help="列出当前热词表")
    p_hw_list.add_argument("--json", dest="json_output", action="store_true", help="输出 JSON")
    p_hw_list.set_defaults(func=cmd_hotwords)

    p_hw_add = hw_sub.add_parser("add", help="新增或更新一条热词")
    p_hw_add.add_argument("canonical", help="规范词（如 Antigravity 或 任务TODO表）")
    p_hw_add.add_argument("--alias", default="", help="常见同音错词，逗号分隔（如 TODO表,图度表）")
    p_hw_add.add_argument("--replace", action="store_true", help="用新别名列表覆盖旧别名（默认合并）")
    p_hw_add.add_argument("--apply-history", action="store_true", help="保存后立即回刷全部历史记忆与日记")
    p_hw_add.add_argument("--json", dest="json_output", action="store_true", help="输出 JSON")
    p_hw_add.set_defaults(func=cmd_hotwords)

    p_hw_rm = hw_sub.add_parser("remove", help="删除一条热词")
    p_hw_rm.add_argument("canonical", help="要删除的规范词")
    p_hw_rm.add_argument("--json", dest="json_output", action="store_true", help="输出 JSON")
    p_hw_rm.set_defaults(func=cmd_hotwords)

    p_hw_apply = hw_sub.add_parser(
        "apply-history",
        help="将当前热词表回刷到历史记忆、待办承诺与 Markdown 日记（默认 dry-run 预览）",
    )
    p_hw_apply.add_argument("--days", type=int, default=0, help="仅回刷近 N 天（0 表示全部历史，默认 0）")
    p_hw_apply.add_argument("--apply", action="store_true", help="正式落盘写入（不加则仅预览影响范围）")
    p_hw_apply.add_argument("--json", dest="json_output", action="store_true", help="输出 JSON")
    p_hw_apply.set_defaults(func=cmd_hotwords)

    p_listen = sub.add_parser("listen", help="桌面实时伴随收音（solo 独白防外放 / meeting 会议双轨）")
    p_listen.add_argument(
        "--mode",
        default="solo",
        choices=["solo", "meeting"],
        help="收音模式：solo（独白防外放）或 meeting（WASAPI 会议双轨）",
    )
    p_listen.add_argument("--device", default=None, help="指定输入设备序号或名称")
    p_listen.add_argument(
        "--no-playback-filter",
        action="store_true",
        help="关闭外放污染抑制（solo 模式）",
    )
    p_listen.set_defaults(func=cmd_listen)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return _EXIT_CONFIG
    except KeyboardInterrupt:
        return _EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
