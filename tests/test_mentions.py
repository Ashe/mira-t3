"""Bot mention matching — respond to either the configured name or real identity."""

from __future__ import annotations

from mira.platforms.mentions import (
    author_is_filtered,
    command_after_mention,
    has_mention,
    mention_names,
    strip_mentions,
)


def test_mention_names_dedupes_and_includes_aliases():
    assert mention_names("mira", None) == ["mira", "miracodeai"]
    assert mention_names("mira", "mira") == ["mira", "miracodeai"]
    assert mention_names("mira", "project_1_bot_x") == ["mira", "project_1_bot_x", "miracodeai"]
    assert mention_names("custom-bot", "custom-bot") == ["custom-bot", "miracodeai", "mira"]


def test_has_mention_matches_either_and_respects_boundaries():
    names = mention_names("custom-bot", "project_1_bot_x")
    assert has_mention("hey @custom-bot review", names)
    assert has_mention("hey @project_1_bot_x review", names)  # autocompleted real user
    assert has_mention("hey @miracodeai review", names)
    assert has_mention("hey @mira review", names)
    assert has_mention("@MIRA help", names)  # case-insensitive
    assert not has_mention("no mention here", names)
    assert not has_mention("contact user@mirage.com", names)
    assert not has_mention("cc @miranda", names)


def test_strip_mentions_removes_all_forms():
    names = mention_names("custom-bot", "project_1_bot_x")
    assert strip_mentions("@custom-bot review this", names) == "review this"
    assert strip_mentions("@project_1_bot_x review this", names) == "review this"
    assert strip_mentions("@miracodeai reject", names) == "reject"
    assert strip_mentions("@mira reject", names) == "reject"


def test_command_after_mention():
    names = mention_names("custom-bot", "project_1_bot_x")
    assert command_after_mention("@custom-bot review", names) == "review"
    assert command_after_mention("@project_1_bot_x Reject", names) == "reject"
    assert command_after_mention("@miracodeai review", names) == "review"
    assert command_after_mention("@mira", names) == ""  # no command word
    assert command_after_mention("nothing", names) == ""


def test_author_is_filtered_blocked_by_raw_login():
    assert author_is_filtered("alice", [], ["alice"]) is True


def test_author_is_filtered_blocked_by_stripped_bot_suffix():
    assert author_is_filtered("dependabot[bot]", [], ["dependabot"]) is True


def test_author_is_filtered_allowlist_empty_not_filtered():
    assert author_is_filtered("alice", [], []) is False


def test_author_is_filtered_allowlist_set_and_on_list_not_filtered():
    assert author_is_filtered("alice", ["alice"], []) is False


def test_author_is_filtered_allowlist_set_and_off_list_filtered():
    assert author_is_filtered("bob", ["alice"], []) is True


def test_author_is_filtered_blocked_preempts_allowlist():
    assert author_is_filtered("alice", ["alice"], ["alice"]) is True


def test_author_is_filtered_empty_login_not_filtered():
    assert author_is_filtered("", ["alice"], []) is False
