"""命令行入口.

子命令：
- doctor  : 检查运行环境（ffmpeg / 配置 / 目录 / 依赖）
- process : 手动处理单个音频文件
- scan    : 扫描 inbox 并把稳定文件入队
- status  : 查看任务状态统计
- watch   : 持续监听 inbox
- worker  : 从状态机取任务并执行（阶段二接入 ASR 后启用）
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

from core import __version__
from core.settings import ConfigError, load_config, resolve_device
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


def cmd_doctor(args: argparse.Namespace) -> int:
    """环境自检."""
    print(f"Home Audio Brain v{__version__}")
    print("=" * 50)
    ok = True

    # ffmpeg
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg and ffprobe:
        print(f"[OK]   ffmpeg:  {ffmpeg}")
    else:
        print("[FAIL] ffmpeg 未安装 —— Linux: sudo apt install ffmpeg")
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
    print(f"[INFO] 推理设备：{device}" + ("（无 GPU，CPU 模式）" if device == "cpu" else ""))

    # 可选依赖
    for module, extra in (
        ("torch", "asr"),
        ("funasr", "asr"),
        ("soundfile", "基础"),
        ("openai", "基础"),
        ("watchdog", "基础"),
    ):
        try:
            __import__(module)
            print(f"[OK]   {module} 已安装")
        except ImportError:
            print(f"[WARN] {module} 缺失（pip install -e \".[{extra}]\"）")
            if extra == "基础":
                ok = False

    # LLM 配置
    if config.llm.provider == "cloud" and not config.llm.cloud_api_key:
        print("[WARN] CLOUD_API_KEY 未配置，云端提炼不可用")
    if config.llm.private_keywords:
        print(f"[INFO] 私密关键词 {len(config.llm.private_keywords)} 个 → 命中走本地")

    # 状态库
    store = TaskStore(config.paths.db)
    counts = store.count_by_state()
    summary = " / ".join(f"{k.value}={v}" for k, v in counts.items() if v)
    print(f"[OK]   状态库：{config.paths.db}  {summary or '空'}")

    print("=" * 50)
    print("环境正常" if ok else "存在必须解决的问题（见 FAIL）")
    return _EXIT_OK if ok else _EXIT_ERROR


def cmd_scan(args: argparse.Namespace) -> int:
    """扫描一次 inbox."""
    from core.watcher import InboxWatcher

    config = load_config()
    store = TaskStore(config.paths.db)
    watcher = InboxWatcher(config, store)
    # 连续扫描多次以通过稳定性检测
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
    """查看任务状态."""
    config = load_config()
    store = TaskStore(config.paths.db)
    counts = store.count_by_state()
    print("任务统计：")
    for state, count in counts.items():
        print(f"  {state.value:<12} {count}")
    print("\n最近任务：")
    records = store.list_recent(limit=args.limit)
    if not records:
        print("  （无）")
    for record in records:
        print(
            f"  #{record.id:<4} {record.state.value:<11} "
            f"attempts={record.attempts} {record.source_path.name}"
        )
        if record.last_error:
            print(f"        错误：{record.last_error[:100]}")
    return _EXIT_OK


def cmd_process(args: argparse.Namespace) -> int:
    """手动处理单个音频文件."""
    from core.preprocessor import PreprocessError, preprocess

    config = load_config()
    source = Path(args.audio).expanduser().resolve()
    if not source.is_file():
        print(f"文件不存在：{source}")
        return _EXIT_ERROR

    if args.dry_run:
        print(f"[dry-run] 会处理：{source}")
        print(f"[dry-run] 滤镜模式：{config.audio.loudness_mode}")
        print(f"[dry-run] 归档格式：{config.storage.archive_format}")
        return _EXIT_OK

    try:
        result = preprocess(
            source,
            audio=config.audio,
            storage=config.storage,
            paths=config.paths,
        )
    except PreprocessError as exc:
        print(f"预处理失败：{exc}")
        return _EXIT_ERROR

    print(f"ASR WAV : {result.asr_wav}")
    print(f"归档    : {result.archive_file}")
    print(f"时长    : {result.duration_sec:.1f}s")
    if not args.keep_wav:
        result.asr_wav.unlink(missing_ok=True)
        print("已删除中间 WAV")
    return _EXIT_OK


def cmd_watch(args: argparse.Namespace) -> int:
    """持续监听 inbox."""
    import time

    from core.watcher import InboxWatcher

    config = load_config()
    store = TaskStore(config.paths.db)
    recovered = store.recover_stale(older_than_sec=3600)
    if recovered:
        print(f"恢复了 {recovered} 个卡住的 PROCESSING 任务")

    watcher = InboxWatcher(config, store)
    watcher.start()
    print(f"监听中：{config.paths.inbox}（Ctrl+C 退出）")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n停止监听")
        watcher.stop()
    return _EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audio-brain",
        description="个人音频信息收集与 AI 分析管线",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("-v", "--verbose", action="store_true", help="详细日志")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doctor = sub.add_parser("doctor", help="环境自检")
    p_doctor.set_defaults(func=cmd_doctor)

    p_scan = sub.add_parser("scan", help="扫描 inbox 并入队")
    p_scan.set_defaults(func=cmd_scan)

    p_status = sub.add_parser("status", help="查看任务状态")
    p_status.add_argument("--limit", type=int, default=15, help="最近任务条数")
    p_status.set_defaults(func=cmd_status)

    p_process = sub.add_parser("process", help="处理单个音频文件")
    p_process.add_argument("audio", help="音频文件路径")
    p_process.add_argument("--dry-run", action="store_true", help="只打印计划")
    p_process.add_argument(
        "--keep-wav", action="store_true", help="保留中间 ASR WAV"
    )
    p_process.set_defaults(func=cmd_process)

    p_watch = sub.add_parser("watch", help="持续监听 inbox")
    p_watch.set_defaults(func=cmd_watch)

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
