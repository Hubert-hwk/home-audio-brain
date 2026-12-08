"""个人声纹注册脚本（CAM++）.

用法：
  python scripts/register_voiceprint.py ./my_voice_20s.wav
  python scripts/register_voiceprint.py ./clip1.wav ./clip2.m4a --output ./models/owner_voiceprint.npy

建议：
- 录制 15–30 秒正常语速的个人干声（安静环境、无他人插话）。
- 等 DJI Mic Mini 2S 到货后，建议用实际佩戴在衣领上的 2S 重录一次，
  避免跨麦克风声纹漂移影响余弦相似度。
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

# 允许直接 `python scripts/register_voiceprint.py` 运行
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from core.asr_diarize import register_owner_voiceprint  # noqa: E402
from core.model_manager import ModelManager  # noqa: E402
from core.preprocessor import preprocess  # noqa: E402
from core.settings import Config, PathsConfig, load_config  # noqa: E402


def register_voiceprint(
    audio_files: list[Path],
    *,
    config: Config,
    output_path: Path | None = None,
    manager: ModelManager | None = None,
    use_preprocess: bool = True,
) -> tuple[Path, int, float]:
    """预处理并注册个人声纹向量."""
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
            res = preprocess(
                src,
                audio=config.audio,
                storage=config.storage,
                paths=tmp_paths,
            )
            return res.asr_wav

        return register_owner_voiceprint(
            audio_files,
            vad_config=config.vad,
            asr_config=config.asr,
            output_path=output_path,
            manager=manager,
            preprocess_fn=_prep if use_preprocess else None,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="register-voiceprint",
        description="从 15-30 秒个人干声注册 CAM++ 声纹向量 (.npy)",
    )
    parser.add_argument("audio", nargs="+", help="个人干声音频文件（支持多个）")
    parser.add_argument(
        "-o", "--output", type=Path, default=None, help="自定义输出 .npy 路径"
    )
    parser.add_argument(
        "--no-preprocess",
        action="store_true",
        help="跳过 FFmpeg 预处理（仅当输入已是 16kHz 单声道 WAV 时使用）",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    config = load_config()
    saved, count, consistency = register_voiceprint(
        [Path(p) for p in args.audio],
        config=config,
        output_path=args.output,
        use_preprocess=not args.no_preprocess,
    )
    print(f"声纹注册完成：{saved}")
    print(f"有效片段数：{count}，段内平均一致性：{consistency:.3f}")
    if consistency < 0.75:
        print("提示：段内一致性偏低，建议在更安静环境重录一段 15-30 秒单人干声。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
