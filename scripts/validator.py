"""Script cleaner and validator for dual-host Chinese podcast scripts."""

from __future__ import annotations

import re
from dataclasses import dataclass

SPEAKER_LINE_RE = re.compile(
    r"^\s*(?:[-*#]+\s*)?(?:\*{1,2})?(?:\[?\s*主播\s*([ABab])\s*\]?)(?:\*{1,2})?\s*[:：]?\s*(.+)$"
)
STAGE_DIR_RE = re.compile(r"（[^）]{1,15}）|\([^)]{1,20}\)")
CHINESE_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


@dataclass
class ValidationResult:
    cleaned_text: str
    total_lines: int
    speaker_a_lines: int
    speaker_b_lines: int
    chinese_chars: int
    errors: list[str]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def clean_and_validate(raw_text: str, min_chars: int = 2200) -> ValidationResult:
    """Normalize speaker tags, strip markdown/stage directions, and validate output."""
    cleaned_lines: list[str] = []
    speaker_a = 0
    speaker_b = 0

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = SPEAKER_LINE_RE.match(line)
        if not match:
            continue

        speaker = match.group(1).upper()
        content = match.group(2).strip()
        # Strip markdown emphasis and inline stage directions like （笑）
        content = content.replace("**", "").replace("__", "").strip()
        content = STAGE_DIR_RE.sub("", content).strip()
        content = re.sub(r"\s{2,}", " ", content)
        if not content:
            continue

        if speaker == "A":
            speaker_a += 1
        else:
            speaker_b += 1

        cleaned_lines.append(f"[主播{speaker}] {content}")

    cleaned_text = "\n".join(cleaned_lines)
    chinese_chars = len(CHINESE_CHAR_RE.findall(cleaned_text))

    errors: list[str] = []
    if len(cleaned_lines) < 20:
        errors.append(f"对话轮次过少（仅 {len(cleaned_lines)} 行，要求 >= 20 行）")
    if speaker_a < 5 or speaker_b < 5:
        errors.append(f"双人分配失衡（A={speaker_a} 行, B={speaker_b} 行）")
    if chinese_chars < min_chars:
        errors.append(f"中文总字数不足（当前 {chinese_chars} 字，要求 >= {min_chars} 字）")

    return ValidationResult(
        cleaned_text=cleaned_text,
        total_lines=len(cleaned_lines),
        speaker_a_lines=speaker_a,
        speaker_b_lines=speaker_b,
        chinese_chars=chinese_chars,
        errors=errors,
    )
