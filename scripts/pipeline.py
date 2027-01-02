"""Automated Arsenal English podcast -> Chinese dual-host script pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from calendar import timegm
from datetime import datetime, timedelta, timezone
from pathlib import Path

import feedparser
import requests
from google import genai
from google.genai import types

from validator import clean_and_validate

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config" / "feeds.json"
GLOSSARY_PATH = ROOT_DIR / "prompts" / "arsenal_glossary.md"
PROMPT_PATH = ROOT_DIR / "prompts" / "script_prompt.md"
STATE_PATH = ROOT_DIR / "state.json"

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
DEFAULT_CANDIDATE_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
]
DEEPSEEK_API_URL = os.environ.get("DEEPSEEK_API_URL", "https://api.deepseek.com/chat/completions")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
TRANSLATION_PROVIDER = os.environ.get("TRANSLATION_PROVIDER", "auto").strip().lower()
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small.en")
PYANNOTE_MODEL = os.environ.get("PYANNOTE_MODEL", "pyannote/speaker-diarization-3.1")
MAX_DIARIZATION_SPEAKERS = int(os.environ.get("MAX_DIARIZATION_SPEAKERS", "6"))
PYANNOTE_TIMEOUT_SEC = int(os.environ.get("PYANNOTE_TIMEOUT_SEC", "7200"))
GEMINI_TIMEOUT_MS = int(os.environ.get("GEMINI_TIMEOUT_MS", "180000"))
CHUNK_TARGET_WORDS = int(os.environ.get("CHUNK_TARGET_WORDS", "1800"))
CHUNK_SLEEP_SEC = float(os.environ.get("CHUNK_SLEEP_SEC", "6"))
MAX_AUDIO_BYTES = 300 * 1024 * 1024
USER_AGENT = "ArsenalCNPodcastBot/1.0 (+personal-use)"


def load_json(path: Path, default: dict) -> dict:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_entry_timestamp(entry: dict) -> float:
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed:
        return float(timegm(parsed))
    return time.time()


def extract_audio_url(entry: dict) -> str | None:
    for enc in entry.get("enclosures", []):
        href = enc.get("href") or enc.get("url")
        enc_type = (enc.get("type") or "").lower()
        if href and ("audio" in enc_type or href.lower().split("?")[0].endswith((".mp3", ".m4a"))):
            return href
    for link in entry.get("links", []):
        if link.get("rel") == "enclosure" and link.get("href"):
            return link["href"]
    return None


def fetch_new_episodes(
    config: dict,
    state: dict,
    force_latest: bool = False,
    feed_id: str | None = None,
    episode_guid: str | None = None,
) -> list[dict]:
    """Scan configured RSS feeds and return candidate episodes not yet processed."""
    processed = set(state.get("processed_guids", []))
    queued_guids = {item["guid"] for item in state.get("queue", [])}
    is_initial_run = len(processed) == 0 and len(queued_guids) == 0

    cutoff_ts = (
        datetime.now(timezone.utc) - timedelta(days=int(config.get("lookback_days", 3)))
    ).timestamp()

    candidates: list[dict] = []
    for feed_cfg in config.get("feeds", []):
        if feed_id and feed_cfg["id"] != feed_id:
            continue
        rss_url = feed_cfg["rss_url"]
        print(f"Fetching RSS: {feed_cfg['name']} ({rss_url})")
        resp = requests.get(rss_url, headers={"User-Agent": USER_AGENT}, timeout=20)
        resp.raise_for_status()
        parsed = feedparser.parse(resp.content)

        entries = parsed.entries or []
        if not entries:
            continue

        # On first run or --force-latest, only consider the newest episode per feed.
        scan_entries = (
            entries[:15]
            if episode_guid
            else (entries[:1] if (is_initial_run or force_latest) else entries[:8])
        )
        for entry in scan_entries:
            guid = entry.get("id") or entry.get("link") or entry.get("title")
            audio_url = extract_audio_url(entry)
            if not guid or not audio_url:
                continue
            if episode_guid and guid != episode_guid:
                continue
            pub_ts = parse_entry_timestamp(entry)
            if not episode_guid and not is_initial_run and not force_latest and pub_ts < cutoff_ts:
                continue
            if not episode_guid and not force_latest and (guid in processed or guid in queued_guids):
                continue

            candidates.append(
                {
                    "guid": guid,
                    "feed_id": feed_cfg["id"],
                    "podcast_name": feed_cfg["name"],
                    "priority": int(feed_cfg.get("priority", 99)),
                    "title": (entry.get("title") or "Untitled Episode").strip(),
                    "published_at": datetime.fromtimestamp(pub_ts, tz=timezone.utc).strftime(
                        "%Y-%m-%d %H:%M UTC"
                    ),
                    "published_ts": pub_ts,
                    "audio_url": audio_url,
                }
            )

    # Sort by feed priority ascending, then newest episode first.
    candidates.sort(key=lambda x: (x["priority"], -x["published_ts"]))
    return candidates


def download_audio(url: str, dest_path: Path) -> None:
    print(f"Downloading audio: {url}")
    with requests.get(url, headers={"User-Agent": USER_AGENT}, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = 0
        with dest_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_AUDIO_BYTES:
                    raise ValueError(f"Audio file exceeds {MAX_AUDIO_BYTES} bytes limit")
                f.write(chunk)
    print(f"Downloaded {total / (1024 * 1024):.1f} MB")


def format_timestamp(seconds: float) -> str:
    total_sec = max(0, int(seconds))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


# --- 防失真措施 1：Whisper 转写提示词（阵容名单） ---
# small.en 曾把 Konsa 听成 cons、Tzolis 听成 solace。转写前喂一份球员名单
# 作 initial_prompt，让模型先「认识」这些名字。Whisper 提示词上限约 224 token，
# 故只放阿森纳一线队全名 + 英超各队前两名球员的姓氏，名单从词典第 5/6 节
# 自动提取，词典更新后提示词自动跟随。可用 WHISPER_INITIAL_PROMPT 环境变量覆盖。

def _parse_glossary_entries(glossary_text: str) -> list[tuple[int, str, str, str]]:
    """Parse '- English -> 中文' lines; return (section_no, subsection, english, chinese)."""
    entries: list[tuple[int, str, str, str]] = []
    section = 0
    subsection = ""
    for line in glossary_text.splitlines():
        m = re.match(r"^##\s+(\d+)", line)
        if m:
            section = int(m.group(1))
            subsection = ""
            continue
        if line.startswith("### "):
            subsection = line[4:].strip()
            continue
        m = re.match(r"^-\s+(.+?)\s*->\s*(.+)$", line.strip())
        if m and section in (5, 6):
            entries.append((section, subsection, m.group(1).strip(), m.group(2).strip()))
    return entries


def build_whisper_initial_prompt(glossary_text: str) -> str:
    override = os.environ.get("WHISPER_INITIAL_PROMPT", "").strip()
    if override:
        return override
    entries = _parse_glossary_entries(glossary_text)
    arsenal_names = [en for sec, _sub, en, _cn in entries if sec == 5]
    # 英超球星姓氏（播客最常提到的对手球员）；运行时与词典第 6 节核对，
    # 词典里没有的自动剔除，词典更新后不会残留已离队球员。
    star_surnames = [
        "Haaland", "Foden", "Donnarumma", "Salah", "Wirtz", "Isak",
        "Palmer", "Fernandes", "Mbeumo", "Cunha", "Son", "Kudus",
        "Watkins", "Rogers", "Mitoma", "Bowen",
        "Pickford", "Semenyo", "Mateta", "Muniz",
        "Wood", "Gibbs-White", "Joao Pedro", "Delap",
    ]
    glossary_surnames = {en.split()[-1] for sec, _s, en, _c in entries if sec == 6}
    pl_surnames: list[str] = []
    for surname in star_surnames:
        if surname.split()[-1] in glossary_surnames and surname not in pl_surnames:
            pl_surnames.append(surname)
    prompt = (
        "Arsenal podcast with Andrew and James. "
        "Arsenal players: " + ", ".join(arsenal_names) + ". "
        "Other Premier League players: " + ", ".join(pl_surnames) + "."
    )
    # 粗估 token（英文约 1.3 token/词），超限从尾部截英超名单，保阿森纳全队
    while len(prompt.split()) > 170 and ", " in prompt:
        prompt = prompt.rsplit(", ", 1)[0] + "."
    return prompt


# --- 防失真措施 2：人名一致性校验 ---
# 黑名单错译（出现即报警并触发该段重译）；可扩展。
NAME_BLACKLIST: dict[str, str] = {
    "索莱尔": "佐利斯",
    "茨奥利斯": "佐利斯",
    "刺奥利斯": "佐利斯",
    "措利斯": "佐利斯",
    "莫斯科拉": "莫斯克拉",
}
# 英文稿听岔变体 -> 应出现的中文译名。英文稿有变体而中文稿无对应译名，
# 说明翻译把人猜错了（如 solace 被译成萨利巴）。
ASR_VARIANT_TO_CN: dict[str, str] = {
    "solace": "佐利斯",
    "solis": "佐利斯",
    "tzolis": "佐利斯",
    "cons": "孔萨",
    "consa": "孔萨",
    "konsa": "孔萨",
    "naza": "埃泽",
    "madawake": "马杜埃凯",
    "hincapie": "因卡皮耶",
    "guimaraes": "吉马良斯",
}
# 常见英文词姓氏，英文稿出现不代表提到该球员，跳过词典一致性检查
_COMMON_WORD_SURNAMES = {
    "white", "rice", "lewis", "anderson", "brown", "green", "king",
    "young", "ward", "wood", "hall", "hill", "long", "best", "ford",
}


def check_name_consistency(
    chinese_text: str,
    english_text: str,
    glossary_text: str = "",
    include_glossary_missing: bool = False,
) -> list[str]:
    """Return name-consistency warnings; empty list means clean.

    三层检查：(a) 黑名单错译；(b) 英文听岔变体残留未还原 / 拉丁变体残留在中文稿；
    (c) 可选：词典中英文稿提到姓氏而中文稿无对应译名（仅作整期警告，易误报，
    不触发重译）。
    """
    warnings: list[str] = []
    for wrong, correct in NAME_BLACKLIST.items():
        if wrong in chinese_text:
            warnings.append(f"黑名单错译「{wrong}」出现 {chinese_text.count(wrong)} 次，应为「{correct}」")
    en_lower = english_text.lower()
    zh_lower = chinese_text.lower()
    for variant, cn_name in ASR_VARIANT_TO_CN.items():
        if re.search(rf"\b{re.escape(variant)}\b", zh_lower):
            warnings.append(f"听岔变体「{variant}」残留在中文稿未翻译，应还原为「{cn_name}」")
        elif re.search(rf"\b{re.escape(variant)}\b", en_lower) and cn_name not in chinese_text:
            warnings.append(
                f"英文稿出现「{variant}」但中文稿无「{cn_name}」，疑似人名猜错"
            )
    if include_glossary_missing and glossary_text:
        seen: set[str] = set()
        for _sec, _sub, en, cn in _parse_glossary_entries(glossary_text):
            surname = en.split()[-1]
            # 中文主译名：去掉括号注释，取「·」后一段（姓氏译名）
            cn_main = re.split(r"[（(]", cn)[0].strip().split("·")[-1].strip()
            if (
                len(surname) < 5
                or surname.lower() in _COMMON_WORD_SURNAMES
                or len(cn_main) < 2
                or surname in seen
            ):
                continue
            seen.add(surname)
            if re.search(rf"\b{re.escape(surname)}\b", english_text, re.IGNORECASE) and cn_main not in chinese_text:
                warnings.append(f"英文稿提到 {en}，中文稿未见词典译名「{cn_main}」")
    return warnings


def transcribe_audio_with_whisper(audio_path: Path) -> tuple[list[dict], int]:
    """Transcribe English podcast audio verbatim with timestamps using faster-whisper on CPU."""
    from faster_whisper import WhisperModel

    print(f"Loading faster-whisper model ({WHISPER_MODEL}, cpu/int8)...")
    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    glossary_text = GLOSSARY_PATH.read_text(encoding="utf-8") if GLOSSARY_PATH.exists() else ""
    initial_prompt = build_whisper_initial_prompt(glossary_text)
    print(f"Whisper initial_prompt ({len(initial_prompt.split())} words): {initial_prompt[:160]}...")
    segments, info = model.transcribe(
        str(audio_path),
        language="en",
        vad_filter=True,
        beam_size=1,
        initial_prompt=initial_prompt or None,
    )
    print(f"Detected audio duration: {format_timestamp(getattr(info, 'duration', 0.0))}")

    seg_items: list[dict] = []
    total_words = 0
    for seg in segments:
        text = (seg.text or "").strip()
        if not text:
            continue
        total_words += len(text.split())
        seg_items.append(
            {
                "start": float(seg.start),
                "end": float(seg.end),
                "text": text,
            }
        )

    if not seg_items:
        raise RuntimeError("faster-whisper produced an empty transcript")

    print(f"Transcription complete: {len(seg_items)} segments, {total_words} words")
    return seg_items, total_words


def _run_pyannote_in_process(wav_path: str, out_json: str) -> int:
    """Worker entrypoint to run PyAnnote diarization in an isolated subprocess."""
    from pyannote.audio import Pipeline

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN not set for internal diarization worker")

    t0 = time.monotonic()
    print(f"Loading PyAnnote pipeline ({PYANNOTE_MODEL})...")
    os.environ["HF_TOKEN"] = hf_token
    os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token
    pipeline = Pipeline.from_pretrained(PYANNOTE_MODEL, use_auth_token=hf_token)
    print(
        f"PyAnnote pipeline loaded in {time.monotonic() - t0:.1f}s; "
        f"running speaker diarization (1-{MAX_DIARIZATION_SPEAKERS} speakers)..."
    )
    t1 = time.monotonic()
    diarization = pipeline(
        wav_path,
        min_speakers=1,
        max_speakers=MAX_DIARIZATION_SPEAKERS,
    )
    turns: list[list] = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        turns.append([float(turn.start), float(turn.end), str(speaker)])
    turns.sort(key=lambda item: item[0])
    Path(out_json).write_text(json.dumps(turns), encoding="utf-8")
    unique_speakers = len({spk for _, _, spk in turns})
    print(
        f"Diarization complete in {time.monotonic() - t1:.1f}s: "
        f"{len(turns)} turns, {unique_speakers} speakers detected"
    )
    return 0


def diarize_audio_with_pyannote(audio_path: Path, hf_token: str) -> list[tuple[float, float, str]]:
    """Run PyAnnote speaker diarization in an isolated subprocess with hard timeout."""
    with tempfile.TemporaryDirectory() as wav_tmp:
        wav_path = Path(wav_tmp) / "audio_16k.wav"
        turns_json = Path(wav_tmp) / "turns.json"
        print("Converting audio to 16kHz mono WAV for PyAnnote...")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(audio_path),
                "-ac",
                "1",
                "-ar",
                "16000",
                str(wav_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        env = os.environ.copy()
        env["HF_TOKEN"] = hf_token
        env["HUGGING_FACE_HUB_TOKEN"] = hf_token
        print(f"Launching PyAnnote worker subprocess (timeout={PYANNOTE_TIMEOUT_SEC}s)...")
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--internal-diarize-wav",
                str(wav_path),
                "--internal-diarize-out",
                str(turns_json),
            ],
            env=env,
            timeout=PYANNOTE_TIMEOUT_SEC,
            check=True,
        )
        raw_turns = json.loads(turns_json.read_text(encoding="utf-8"))

    return [(float(s), float(e), str(spk)) for s, e, spk in raw_turns]


def align_segments_with_speakers(
    segments: list[dict], turns: list[tuple[float, float, str]]
) -> tuple[list[str], bool]:
    """Attach speaker tags to Whisper segments by maximum timestamp overlap."""
    if not turns:
        lines = [f"[{format_timestamp(s['start'])}] {s['text']}" for s in segments]
        return lines, False

    raw_assigned: list[str] = []
    speaker_durations: dict[str, float] = {}
    for seg in segments:
        s_start, s_end = seg["start"], seg["end"]
        overlaps: dict[str, float] = {}
        for t_start, t_end, spk in turns:
            if t_end <= s_start:
                continue
            if t_start >= s_end:
                break
            ov = min(s_end, t_end) - max(s_start, t_start)
            if ov > 0:
                overlaps[spk] = overlaps.get(spk, 0.0) + ov
        if overlaps:
            best_spk = max(overlaps.items(), key=lambda kv: kv[1])[0]
        else:
            mid = (s_start + s_end) / 2.0
            best_spk = min(
                turns,
                key=lambda item: min(abs(item[0] - mid), abs(item[1] - mid)),
            )[2]
        raw_assigned.append(best_spk)
        speaker_durations[best_spk] = speaker_durations.get(best_spk, 0.0) + max(0.0, s_end - s_start)

    # Remap detected speakers by speaking duration descending -> SPEAKER_00 is main host.
    ordered_raw = [
        spk for spk, _ in sorted(speaker_durations.items(), key=lambda kv: -kv[1])
    ]
    spk_map = {raw: f"SPEAKER_{idx:02d}" for idx, raw in enumerate(ordered_raw)}

    lines: list[str] = []
    for seg, raw_spk in zip(segments, raw_assigned):
        lines.append(f"[{format_timestamp(seg['start'])}] [{spk_map[raw_spk]}] {seg['text']}")
    return lines, True


def chunk_transcript_lines(lines: list[str], target_words: int = CHUNK_TARGET_WORDS) -> list[str]:
    """Group timestamped transcript lines into chunks of roughly target_words words."""
    chunks: list[str] = []
    buf: list[str] = []
    word_count = 0
    for line in lines:
        buf.append(line)
        word_count += len(line.split())
        if word_count >= target_words:
            chunks.append("\n".join(buf))
            buf = []
            word_count = 0
    if buf:
        chunks.append("\n".join(buf))
    return chunks


def generate_with_retry(
    client: genai.Client,
    contents: list,
    models: list[str],
    unavailable_models: set[str],
):
    """Call Gemini generate_content with 404 skipping and transient 503/429 backoff."""
    last_exc: Exception | None = None
    for model_name in models:
        if model_name in unavailable_models:
            continue
        for attempt, wait_sec in enumerate((20, 45, 0), start=1):
            try:
                print(f"Calling model {model_name} (attempt {attempt}/3)...")
                resp = client.models.generate_content(model=model_name, contents=contents)
                return resp, model_name
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                if "404" in msg or "NOT_FOUND" in msg:
                    print(f"Model {model_name} unavailable (404), marking unavailable...")
                    unavailable_models.add(model_name)
                    break
                if (
                    any(code in msg for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
                    and wait_sec > 0
                ):
                    print(f"Transient error on {model_name}: {msg[:120]}. Retrying in {wait_sec}s...")
                    time.sleep(wait_sec)
                    continue
                print(f"Failed on {model_name}: {msg[:160]}")
                break
    raise RuntimeError(f"All Gemini models failed. Last error: {last_exc}")


def call_deepseek_with_retry(prompt_text: str, api_key: str) -> tuple[str, str]:
    """Call DeepSeek Chat Completions API with transient 429/5xx backoff."""
    last_exc: Exception | None = None
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": 0.2,
        "max_tokens": 8192,
    }
    for attempt, wait_sec in enumerate((10, 25, 0), start=1):
        try:
            print(f"Calling DeepSeek model {DEEPSEEK_MODEL} (attempt {attempt}/3)...")
            resp = requests.post(
                DEEPSEEK_API_URL,
                headers=headers,
                json=payload,
                timeout=180,
            )
            if resp.status_code in (429, 500, 502, 503, 504) and wait_sec > 0:
                print(f"DeepSeek transient HTTP {resp.status_code}, retrying in {wait_sec}s...")
                time.sleep(wait_sec)
                continue
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return content, f"deepseek:{DEEPSEEK_MODEL}"
        except Exception as exc:
            last_exc = exc
            if wait_sec > 0:
                print(f"DeepSeek error: {str(exc)[:120]}. Retrying in {wait_sec}s...")
                time.sleep(wait_sec)
                continue
            break
    raise RuntimeError(f"DeepSeek API failed. Last error: {last_exc}")


def translate_chunk_text(
    prompt_text: str,
    gemini_client: genai.Client | None,
    candidate_models: list[str],
    unavailable_models: set[str],
    deepseek_key: str,
) -> tuple[str, str]:
    """Translate one chunk using configured provider with Gemini -> DeepSeek fallback."""
    if TRANSLATION_PROVIDER == "deepseek":
        if not deepseek_key:
            raise RuntimeError("TRANSLATION_PROVIDER=deepseek but DEEPSEEK_API_KEY is missing")
        return call_deepseek_with_retry(prompt_text, deepseek_key)

    last_exc: Exception | None = None
    if gemini_client is not None:
        try:
            resp, used_model = generate_with_retry(
                gemini_client, [prompt_text], candidate_models, unavailable_models
            )
            return (resp.text or ""), f"gemini:{used_model}"
        except Exception as exc:
            last_exc = exc
            if TRANSLATION_PROVIDER != "gemini" and deepseek_key:
                print(f"Gemini failed ({str(exc)[:120]}), falling back to DeepSeek API...")
                return call_deepseek_with_retry(prompt_text, deepseek_key)
            raise

    if deepseek_key:
        return call_deepseek_with_retry(prompt_text, deepseek_key)
    raise RuntimeError(f"No translation provider available. Last error: {last_exc}")


def translate_transcript(
    episode: dict, transcript_lines: list[str], total_words: int
) -> tuple[str, dict]:
    """Translate verbatim English transcript chunks 1:1 into Chinese speaker-tagged lines."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    deepseek_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key and not deepseek_key:
        raise RuntimeError("Missing both GEMINI_API_KEY and DEEPSEEK_API_KEY")

    glossary = GLOSSARY_PATH.read_text(encoding="utf-8")
    prompt_rules = PROMPT_PATH.read_text(encoding="utf-8")
    candidate_models = list(dict.fromkeys([MODEL_NAME, *DEFAULT_CANDIDATE_MODELS]))
    unavailable_models: set[str] = set()
    used_models: set[str] = set()

    chunks = chunk_transcript_lines(transcript_lines, target_words=CHUNK_TARGET_WORDS)
    total_chunks = len(chunks)
    print(
        f"Translating {total_chunks} transcript chunks (provider={TRANSLATION_PROVIDER}, "
        f"target ~{CHUNK_TARGET_WORDS} words/chunk)..."
    )

    gemini_client = (
        genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS))
        if api_key
        else None
    )
    all_lines: list[str] = []
    previous_tail = ""

    for idx, chunk_text in enumerate(chunks, start=1):
        tail_section = ""
        if previous_tail:
            tail_section = (
                "【上一段末尾 5 句（仅用于保持 [主播A-F] 说话人连续性，禁止重复翻译）】：\n"
                f"{previous_tail}\n\n"
            )

        chunk_prompt = (
            f"{prompt_rules}\n\n"
            f"---\n{glossary}\n---\n\n"
            f"本期原节目名称：{episode['podcast_name']}\n"
            f"本期原标题：{episode['title']}\n"
            f"发布时间：{episode['published_at']}\n"
            f"当前进度：第 {idx}/{total_chunks} 段\n\n"
            f"{tail_section}"
            "【待 1:1 忠实翻译的英文原声逐字稿片段】：\n"
            f"{chunk_text}\n"
        )
        print(f"Translating chunk {idx}/{total_chunks}...")
        raw_text, used_model = translate_chunk_text(
            chunk_prompt, gemini_client, candidate_models, unavailable_models, deepseek_key
        )
        used_models.add(used_model)

        raw_text = raw_text.strip()
        if raw_text.strip("`*。. \n").upper() == "SKIP_AD_ONLY":
            print(f"Chunk {idx}/{total_chunks} was ad-only; skipped.")
            continue

        chunk_res = clean_and_validate(raw_text, allow_empty=False)
        if not chunk_res.ok:
            preview = raw_text[:240].replace("\n", " ")
            print(
                f"Chunk {idx}/{total_chunks} format invalid ({chunk_res.errors}); "
                f"preview={preview!r}; retrying once..."
            )
            fix_prompt = (
                f"{chunk_prompt}\n\n"
                "【格式提醒】：刚才的输出未能解析出 `[主播A]`～`[主播F]` 对话行。"
                "请严格每行以 `[主播A] `、`[主播B] `、`[主播C] `、`[主播D] `、`[主播E] ` 或 `[主播F] ` 开头，不要输出任何标题或说明。"
            )
            retry_raw, used_model = translate_chunk_text(
                fix_prompt, gemini_client, candidate_models, unavailable_models, deepseek_key
            )
            used_models.add(used_model)
            retry_raw = retry_raw.strip()
            if retry_raw.strip("`*。. \n").upper() == "SKIP_AD_ONLY":
                print(f"Chunk {idx}/{total_chunks} was ad-only on retry; skipped.")
                continue
            chunk_res = clean_and_validate(retry_raw, allow_empty=False)
            if not chunk_res.ok:
                retry_preview = retry_raw[:240].replace("\n", " ")
                print(f"Chunk {idx}/{total_chunks} retry invalid; preview={retry_preview!r}")
                if TRANSLATION_PROVIDER != "gemini" and deepseek_key and not used_model.startswith("deepseek:"):
                    print(f"Falling back to DeepSeek for chunk {idx}/{total_chunks} after format failure...")
                    ds_raw, used_model = call_deepseek_with_retry(fix_prompt, deepseek_key)
                    used_models.add(used_model)
                    ds_raw = ds_raw.strip()
                    if ds_raw.strip("`*。. \n").upper() == "SKIP_AD_ONLY":
                        print(f"Chunk {idx}/{total_chunks} was ad-only on DeepSeek fallback; skipped.")
                        continue
                    chunk_res = clean_and_validate(ds_raw, allow_empty=False)
                if not chunk_res.ok:
                    raise RuntimeError(f"Chunk {idx} validation failed: {chunk_res.errors}")

        # 人名一致性校验：黑名单错译/听岔变体未还原 -> 带纠正清单重译本段一次，
        # 重译结果警告更少才采用；仍有问题保留较好版本，整期警告见 stats。
        name_warnings = check_name_consistency(chunk_res.cleaned_text, chunk_text)
        if name_warnings:
            print(f"Chunk {idx}/{total_chunks} name warnings: {name_warnings}; retranslating once...")
            fix_prompt = (
                f"{chunk_prompt}\n\n"
                "【人名纠正】：上一版译文出现人名错误："
                + "；".join(name_warnings)
                + "。请重新翻译本段，严格按词典译名，听岔变体（cons/solace 等）"
                "必须还原为真人（孔萨/佐利斯），严禁译成同位置其他球员或不存在的人。"
            )
            try:
                retry_raw, used_model = translate_chunk_text(
                    fix_prompt, gemini_client, candidate_models, unavailable_models, deepseek_key
                )
                used_models.add(used_model)
                retry_res = clean_and_validate(retry_raw.strip(), allow_empty=False)
                if retry_res.ok:
                    retry_warnings = check_name_consistency(retry_res.cleaned_text, chunk_text)
                    if len(retry_warnings) < len(name_warnings):
                        print(
                            f"Chunk {idx}/{total_chunks} retranslation adopted "
                            f"(warnings {len(name_warnings)} -> {len(retry_warnings)})"
                        )
                        chunk_res = retry_res
                        name_warnings = retry_warnings
                    else:
                        print(f"Chunk {idx}/{total_chunks} retranslation not better; keeping original")
            except Exception as exc:
                print(f"Chunk {idx}/{total_chunks} name-fix retranslation failed ({exc}); keeping original")
            if name_warnings:
                print(f"Chunk {idx}/{total_chunks} name warnings remain: {name_warnings}")

        chunk_lines = chunk_res.cleaned_text.splitlines()
        all_lines.extend(chunk_lines)
        previous_tail = "\n".join(chunk_lines[-5:])

        if idx < total_chunks and CHUNK_SLEEP_SEC > 0 and used_model.startswith("gemini:"):
            time.sleep(CHUNK_SLEEP_SEC)

    final_res = clean_and_validate("\n".join(all_lines), allow_empty=False)
    if not final_res.ok:
        raise RuntimeError(f"Final script validation failed: {final_res.errors}")

    # 整期人名校验（含词典译名缺失检查）：只警告不丢弃，写入 stats/front matter
    final_name_warnings = check_name_consistency(
        final_res.cleaned_text,
        "\n".join(transcript_lines),
        glossary_text=glossary,
        include_glossary_missing=True,
    )
    if final_name_warnings:
        print(f"WARNING name consistency ({len(final_name_warnings)}): {final_name_warnings}")
    else:
        print("Name consistency check passed.")

    stats = {
        "name_warnings": final_name_warnings,
        "total_lines": final_res.total_lines,
        "speaker_counts": final_res.speaker_counts,
        "speakers_used": sorted(final_res.speaker_counts.keys()),
        "chinese_chars": final_res.chinese_chars,
        "english_words": total_words,
        "chunks": total_chunks,
        "whisper_model": WHISPER_MODEL,
        "models_used": sorted(used_models),
    }
    return final_res.cleaned_text, stats


def write_latest_markdown(
    episode: dict,
    script_text: str,
    transcript_lines: list[str],
    stats: dict,
    feed_dir: Path,
    output_stem: str = "latest",
) -> str:
    feed_dir.mkdir(parents=True, exist_ok=True)
    docs_root = ROOT_DIR / "docs"
    docs_root.mkdir(parents=True, exist_ok=True)
    (docs_root / ".nojekyll").write_text("", encoding="utf-8")

    content_hash = hashlib.sha256(script_text.encode("utf-8")).hexdigest()[:16]
    episode_id = hashlib.sha256(episode["guid"].encode("utf-8")).hexdigest()[:12]
    safe_title = episode["title"].replace('"', "'")
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    models_str = ", ".join(stats.get("models_used", []))
    name_warnings_str = "; ".join(stats.get("name_warnings", [])).replace('"', "'")
    speakers_str = ", ".join(stats.get("speakers_used", []))
    diarization_mode = "pyannote" if stats.get("diarized") else "none"

    md_content = (
        "---\n"
        f'episode_id: "{episode_id}"\n'
        f'podcast: "{episode["podcast_name"]}"\n'
        f'title: "{safe_title}"\n'
        f'published_at: "{episode["published_at"]}"\n'
        f'generated_at: "{generated_at}"\n'
        f'char_count: {stats["chinese_chars"]}\n'
        f'english_words: {stats["english_words"]}\n'
        f'speakers_used: "{speakers_str}"\n'
        f'diarization: "{diarization_mode}"\n'
        f'model_used: "{models_str}"\n'
        f'name_warnings: "{name_warnings_str}"\n'
        f'sha256: "{content_hash}"\n'
        "---\n\n"
        f"{script_text}\n"
    )
    stem = (output_stem or "latest").strip() or "latest"
    md_filename = f"{stem}.md"
    transcript_filename = "transcript_en.md" if stem == "latest" else f"{stem}_transcript_en.md"
    (feed_dir / md_filename).write_text(md_content, encoding="utf-8")

    transcript_md = (
        f"# {episode['podcast_name']} — {safe_title}\n\n"
        f"- 发布时间：{episode['published_at']}\n"
        f"- 生成时间：{generated_at}\n"
        f"- 期号：{episode_id}\n"
        f"- 转写模型：faster-whisper `{stats.get('whisper_model', WHISPER_MODEL)}` (int8)\n"
        f"- 声纹分离：{diarization_mode}\n"
        f"- 英文词数：{stats['english_words']}\n\n"
        "## 英文原声逐字稿（100% 原始转写，供核验）\n\n"
        + "\n".join(transcript_lines)
        + "\n"
    )
    (feed_dir / transcript_filename).write_text(transcript_md, encoding="utf-8")

    if stem == "latest":
        (feed_dir / "index.html").write_text(
            f"<!doctype html><meta charset='utf-8'><title>Arsenal CN Script</title>"
            f"<p>Latest episode: {safe_title} ({episode['published_at']})</p>"
            f"<p><a href='./latest.md'>latest.md</a> | "
            f"<a href='./transcript_en.md'>transcript_en.md (英文原声逐字稿，100%可核验)</a></p>\n",
            encoding="utf-8",
        )
    return episode_id


def main() -> int:
    parser = argparse.ArgumentParser(description="Arsenal CN Podcast Script Pipeline")
    parser.add_argument("--dry-run", action="store_true", help="Only fetch RSS and print queue")
    parser.add_argument("--force-latest", action="store_true", help="Force process newest episode")
    parser.add_argument("--feed-id", default="", help="Optional feed id (arsecast, arsenal_vision, handbrake_off)")
    parser.add_argument("--episode-guid", default="", help="Optional exact episode GUID to process")
    parser.add_argument("--output-stem", default="latest", help="Output markdown filename stem without .md")
    parser.add_argument("--skip-diarization", action="store_true", help="Skip PyAnnote CPU diarization for faster runs")
    parser.add_argument("--internal-diarize-wav", default="", help=argparse.SUPPRESS)
    parser.add_argument("--internal-diarize-out", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.internal_diarize_wav and args.internal_diarize_out:
        return _run_pyannote_in_process(args.internal_diarize_wav, args.internal_diarize_out)

    config = load_json(CONFIG_PATH, {})
    state = load_json(
        STATE_PATH,
        {"processed_guids": [], "queue": [], "last_published": None},
    )

    feed_id = args.feed_id.strip() or None
    episode_guid = args.episode_guid.strip() or None
    output_stem = args.output_stem.strip() or "latest"
    new_candidates = fetch_new_episodes(
        config,
        state,
        force_latest=args.force_latest,
        feed_id=feed_id,
        episode_guid=episode_guid,
    )
    if (args.force_latest or episode_guid) and new_candidates:
        target = new_candidates[0]
    else:
        state["queue"].extend(new_candidates)
        state["queue"].sort(key=lambda x: (x["priority"], -x["published_ts"]))
        if not state["queue"]:
            print("No new Arsenal podcast episodes to process today.")
            return 0
        target = state["queue"][0]

    print(f"Selected episode: [{target['podcast_name']}] {target['title']} ({target['published_at']})")
    if args.dry_run:
        print(f"Dry run complete. Queue size: {len(state['queue'])}")
        return 0

    feed_subpath = os.environ.get("SECRET_FEED_PATH", "arsenal-cn-feed").strip("/") or "arsenal-cn-feed"
    feed_dir = ROOT_DIR / "docs" / feed_subpath

    t_pipeline = time.monotonic()
    diarized = False
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    with tempfile.TemporaryDirectory() as tmpdir:
        mp3_path = Path(tmpdir) / "episode.mp3"
        t0 = time.monotonic()
        download_audio(target["audio_url"], mp3_path)
        print(f"[timing] download={time.monotonic() - t0:.1f}s")

        t0 = time.monotonic()
        seg_items, total_words = transcribe_audio_with_whisper(mp3_path)
        print(f"[timing] whisper={time.monotonic() - t0:.1f}s")

        turns: list[tuple[float, float, str]] = []
        if args.skip_diarization:
            print("PyAnnote diarization skipped (--skip-diarization); using text-only speaker inference.")
        elif hf_token:
            t0 = time.monotonic()
            try:
                turns = diarize_audio_with_pyannote(mp3_path, hf_token)
                print(f"[timing] pyannote={time.monotonic() - t0:.1f}s")
            except subprocess.TimeoutExpired:
                print(
                    f"Warning: PyAnnote diarization timed out after {PYANNOTE_TIMEOUT_SEC}s "
                    f"(elapsed={time.monotonic() - t0:.1f}s); falling back to text-only speakers."
                )
            except Exception as exc:
                print(
                    f"Warning: PyAnnote diarization failed after {time.monotonic() - t0:.1f}s, "
                    f"falling back to text-only speakers: {exc}"
                )
        else:
            print("HF_TOKEN not set; skipping PyAnnote diarization (using text-only speaker inference).")
        transcript_lines, diarized = align_segments_with_speakers(seg_items, turns)

    t0 = time.monotonic()
    script_text, stats = translate_transcript(target, transcript_lines, total_words)
    print(f"[timing] translate={time.monotonic() - t0:.1f}s | total={time.monotonic() - t_pipeline:.1f}s")
    stats["diarized"] = diarized
    episode_id = write_latest_markdown(
        target, script_text, transcript_lines, stats, feed_dir, output_stem=output_stem
    )
    print(f"Published {output_stem}.md (episode_id={episode_id}, chars={stats['chinese_chars']})")

    if not args.force_latest and not episode_guid and state["queue"]:
        state["queue"].pop(0)
    if target["guid"] not in state["processed_guids"]:
        state["processed_guids"].append(target["guid"])
        state["processed_guids"] = state["processed_guids"][-100:]
    if output_stem == "latest":
        state["last_published"] = {
            "episode_id": episode_id,
            "podcast": target["podcast_name"],
            "title": target["title"],
            "published_at": target["published_at"],
            "stats": stats,
        }
    save_json(STATE_PATH, state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
