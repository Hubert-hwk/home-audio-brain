"""场景分流与口头打标测试."""

from __future__ import annotations

from core.scenes import (
    SceneType,
    classify_scene,
    extract_voice_bookmarks,
    get_system_prompt,
    parse_speakers,
)


def test_classify_monologue_when_only_owner_speaks() -> None:
    transcript = (
        "[00:00] [我] 今天晚上出来散步，突然想到个人记忆最重要不是完美分类，\n"
        "[00:08] [我] 记一下：未来人的语言输入比打字效率高得多，要把每天随想沉淀下来。"
    )
    res = classify_scene(transcript, duration_sec=35.0)
    assert res.scene is SceneType.MONOLOGUE
    assert res.speakers == ("我",)
    assert len(res.bookmarks) == 1
    assert "记一下" in res.bookmarks[0]


def test_classify_social_when_friends_chat() -> None:
    transcript = (
        "[00:00] [我] 这家火锅味道真不错，周末我们再去爬山或者看电影吧。\n"
        "[00:07] [老王] 可以啊，顺便把上次推荐的那家咖啡馆也去逛一下。"
    )
    res = classify_scene(transcript, duration_sec=60.0)
    assert res.scene is SceneType.SOCIAL
    assert res.speakers == ("我", "老王")


def test_classify_meeting_when_work_keywords_hit() -> None:
    transcript = (
        "[00:00] [我] 我们今天把新架构的接口方案评审一下，确定下周上线的排期。\n"
        "[00:10] [他人] 好的，需求和里程碑对齐之后我就发给客户确认预算。"
    )
    res = classify_scene(transcript, duration_sec=120.0)
    assert res.scene is SceneType.MEETING


def test_classify_ambient_for_very_short_chatter() -> None:
    transcript = "[00:00] [UNKNOWN] 嗯，好的，谢谢啊。"
    res = classify_scene(transcript, duration_sec=4.0)
    assert res.scene is SceneType.AMBIENT


def test_classify_manual_override() -> None:
    res = classify_scene("[00:00] [我] 嗯", override="social")
    assert res.scene is SceneType.SOCIAL


def test_parse_speakers_and_bookmarks() -> None:
    transcript = (
        "[00:00] [我] 灵光一闪，做个每日语音日记。\n"
        "[00:05] [UNKNOWN] 模糊片段\n"
        "[00:10] [张三] 别忘了明天把麦克风带过来。\n"
        "[00:15] [我] 好的。"
    )
    assert parse_speakers(transcript) == ["我", "张三"]
    bms = extract_voice_bookmarks(transcript)
    assert len(bms) == 2


def test_every_scene_has_distinct_prompt() -> None:
    prompts = {get_system_prompt(s) for s in SceneType}
    assert len(prompts) == len(SceneType)
