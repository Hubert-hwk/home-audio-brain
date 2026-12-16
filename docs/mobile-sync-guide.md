# 手机轻量补位指南（免装重型 App）

当你出门没带 DJI Mic 录音笔时，用手机自带录音机录下想法或对话，可以通过以下两种零维护方式 5 分钟内自动同步到 Home Audio Brain 记忆库：

---

## 方案一：Web 局域网 / Tailscale 一键上传（最快捷）

1. 在电脑/家庭主机启动后台服务与 Web 看板：
   ```bash
   python -m core.cli watch --with-worker
   python -m core.cli web --host 0.0.0.0 --port 8765
   ```
   > 在外网使用时建议配合 **Tailscale** 或 WireGuard 访问内网 `http://<主机Tailscale-IP>:8765`。
2. 手机浏览器打开看板页面，点击左上角 **上传图标** 选择录音文件即可。
3. **iOS 快捷指令（Shortcuts）一键投递**：
   - 新建快捷指令：`录制音频` → `获取 URL 内容`
   - URL：`http://<主机IP>:8765/api/upload?filename=PHONE_UPLOAD.m4a`
   - 方法：`POST`，请求体：`文件`（选中上一步录音输出）
   - 绑定到 iPhone 动作按钮或锁屏小组件，随口录完自动入队转写。

---

## 方案二：Syncthing 无感目录同步

1. 在电脑端和手机端安装 **Syncthing**。
2. 将手机系统录音目录（如 `Recordings/` 或语音备忘录导出目录）同步到主机的 `INBOX_DIR`（默认 `./data/inbox`）。
3. 将文件前缀命名为 `PHONE_`（可选），系统会自动识别为 `phone_sync` 来源；`InboxWatcher` 在文件大小连续两次采样稳定后自动入队，绝不读到半成品。
