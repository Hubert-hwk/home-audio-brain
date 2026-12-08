# scripts/

辅助脚本目录：

- `register_voiceprint.py`：从 15–30 秒干声提取 CAM++ 声纹向量（`.npy`）。
  ```bash
  # 注册本人声纹（输出到 models/owner_voiceprint.npy，识别为 [我]）
  python scripts/register_voiceprint.py ./my_voice_20s.wav

  # 也可直接通过统一 CLI 注册本人或熟人（存入 models/voiceprints/<姓名>.npy）
  python -m core.cli register-voice ./my_voice_20s.wav
  python -m core.cli register-voice ./friend.m4a --name 老王
  ```
