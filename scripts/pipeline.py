"""Automated Arsenal English podcast -> Chinese dual-host script pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from calendar import timegm
from datetime import datetime, timedelta, timezone
from pathlib import Path

import feedparser
import requests
from google import genai

from validator import clean_and_validate

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config" / "feeds.json"
GLOSSARY_PATH = ROOT_DIR / "prompts" / "arsenal_glossary.md"
PROMPT_PATH = ROOT_DIR / "prompts" / "script_prompt.md"
STATE_PATH = ROOT_DIR / "state.json"

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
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
        scan_entries = entries[:1] if (is_initial_run or force_latest) else entries[:8]
        for entry in scan_entries:
            guid = entry.get("id") or entry.get("link") or entry.get("title")
            audio_url = extract_audio_url(entry)
            if not guid or not audio_url:
                continue
            pub_ts = parse_entry_timestamp(entry)
            if not is_initial_run and not force_latest and pub_ts < cutoff_ts:
                continue
            if not force_latest and (guid in processed or guid in queued_guids):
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


def generate_with_retry(client: genai.Client, contents: list, models: list[str]):
    """Call Gemini generate_content with transient 503/429 backoff and model fallback."""
    last_exc: Exception | None = None
    for model_name in models:
        for attempt, wait_sec in enumerate((15, 30, 0), start=1):
            try:
                print(f"Calling model {model_name} (attempt {attempt}/3)...")
                return client.models.generate_content(model=model_name, contents=contents)
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                if "404" in msg or "NOT_FOUND" in msg:
                    print(f"Model {model_name} unavailable (404), trying next model...")
                    break
                if any(code in msg for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")) and wait_sec > 0:
                    print(f"Transient error on {model_name}: {msg[:120]}. Retrying in {wait_sec}s...")
                    time.sleep(wait_sec)
                    continue
                print(f"Failed on {model_name}: {msg[:160]}")
                break
    raise RuntimeError(f"All Gemini models failed. Last error: {last_exc}")


def generate_script_with_gemini(episode: dict, audio_path: Path) -> tuple[str, str, dict]:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY environment variable")

    glossary = GLOSSARY_PATH.read_text(encoding="utf-8")
    prompt_rules = PROMPT_PATH.read_text(encoding="utf-8")
    candidate_models = list(
        dict.fromkeys([MODEL_NAME, "gemini-3.5-flash", "gemini-2.5-flash-lite"])
    )

    client = genai.Client(api_key=api_key)
    print("Uploading audio to Gemini Files API...")
    uploaded = client.files.upload(file=str(audio_path))
    try:
        while uploaded.state.name == "PROCESSING":
            time.sleep(5)
            uploaded = client.files.get(name=uploaded.name)
        if uploaded.state.name != "ACTIVE":
            raise RuntimeError(f"Gemini file processing failed: {uploaded.state.name}")

        # Step 1: Extract grounded factual notes from the audio ONLY (no dialogue invention).
        notes_prompt = (
            f"请完整收听这期英文阿森纳播客音频，按时间顺序用中文整理出一份**100% 忠实于原音频的详细要点笔记**。\n"
            f"本期原节目名称：{episode['podcast_name']}\n"
            f"本期原标题：{episode['title']}\n"
            f"发布时间：{episode['published_at']}\n\n"
            "【严格防脑补要求】：\n"
            "1. 每条要点必须标出大致时间点 `[MM:SS]`，写清原主播/嘉宾实际提到的球员姓名、战术细节、比分/数据、转会/续约消息、观点分歧和具体吐槽。\n"
            "2. **严禁脑补**：音频里没有真实提到的球员、比赛或旧阵容，一个字都不要写！\n"
            "3. 请按时间段覆盖整期音频（从头到尾尽量详细，列出 25–45 条高密度要点），后续中文剧本将**完全依据这份笔记**改编，不得添加笔记外内容。\n\n"
            f"译名参考（仅用于校准音频里真实出现过的词，禁止硬凑）：\n{glossary}"
        )
        print("Step 1/2: Extracting grounded factual notes from audio...")
        notes_resp = generate_with_retry(client, [uploaded, notes_prompt], candidate_models)
        source_notes = (notes_resp.text or "").strip()
        if len(source_notes) < 400:
            raise RuntimeError(f"Extracted source notes too short ({len(source_notes)} chars)")
        print(f"Extracted notes length: {len(source_notes)} chars")
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception as exc:
            print(f"Warning: failed to delete remote Gemini file: {exc}")

    # Step 2: Generate dual-host script strictly grounded in Step 1 notes (text-only, zero audio re-read).
    grounded_base_prompt = (
        f"{prompt_rules}\n\n"
        f"---\n{glossary}\n---\n\n"
        f"本期原节目名称：{episode['podcast_name']}\n"
        f"本期原标题：{episode['title']}\n"
        f"发布时间：{episode['published_at']}\n\n"
        "【唯一允许使用的事实来源 — 原播客真实要点笔记】：\n"
        f"{source_notes}\n\n"
        "【铁律】：你只能展开、润色、讨论上面笔记中**明确出现过**的话题、球员、数据和观点。"
        "**严禁引入任何笔记里没有出现的球员姓名、过时阵容或虚构比分。**"
    )

    part1_prompt = (
        f"{grounded_base_prompt}\n\n"
        "【本次仅写上半场（第1/2部分）】：请完整覆盖上面笔记的**前半部分要点**，"
        "充分展开口语讨论、细节剖析和情绪吐槽，写满 **3,500 到 4,200 汉字**。"
        "讲完前半部分要点后自然停在话题过渡处，**不要说再见或总结收尾**。"
    )
    print("Step 2/2: Generating Part 1 from grounded notes...")
    resp1 = generate_with_retry(client, [part1_prompt], candidate_models)
    part1_res = clean_and_validate(resp1.text or "", min_chars=2200)

    tail_context = "\n".join(part1_res.cleaned_text.splitlines()[-8:])
    part2_prompt = (
        f"{grounded_base_prompt}\n\n"
        "【本次接着写下半场（第2/2部分）】：你们刚刚聊到下面这里：\n"
        f"{tail_context}\n\n"
        "请**紧接着上面的对话**无缝往下聊上面笔记的**后半部分尚未覆盖的要点**，最后自然收尾。"
        "同样写满 **3,500 到 4,200 汉字**。不要重复前半段已聊过的内容，也不要重新开场打招呼。"
    )
    print("Step 2/2: Generating Part 2 from grounded notes...")
    resp2 = generate_with_retry(client, [part2_prompt], candidate_models)

    combined_raw = (part1_res.cleaned_text or resp1.text or "") + "\n" + (resp2.text or "")
    result = clean_and_validate(combined_raw, min_chars=5200)

    if not result.ok:
        print(f"Combined script below target ({result.errors}), expanding Part 2 once...")
        fix_prompt = (
            f"{part2_prompt}\n\n"
            f"注意：刚才合并后总字数仍不足（{result.errors}）。"
            "请把后半部分笔记里的每一个要点再充分展开讨论（严禁引入笔记外内容），"
            "确保合并后达到 6,000 汉字以上，严格每行 `[主播A] ` 或 `[主播B] ` 开头。"
        )
        retry_resp2 = generate_with_retry(client, [fix_prompt], candidate_models)
        combined_raw = (part1_res.cleaned_text or resp1.text or "") + "\n" + (retry_resp2.text or "")
        result = clean_and_validate(combined_raw, min_chars=4200)
        if not result.ok:
            raise RuntimeError(f"Script validation failed after retry: {result.errors}")

    stats = {
        "total_lines": result.total_lines,
        "speaker_a_lines": result.speaker_a_lines,
        "speaker_b_lines": result.speaker_b_lines,
        "chinese_chars": result.chinese_chars,
        "notes_chars": len(source_notes),
    }
    return result.cleaned_text, source_notes, stats


def write_latest_markdown(
    episode: dict, script_text: str, source_notes: str, stats: dict, feed_dir: Path
) -> str:
    feed_dir.mkdir(parents=True, exist_ok=True)
    docs_root = ROOT_DIR / "docs"
    docs_root.mkdir(parents=True, exist_ok=True)
    (docs_root / ".nojekyll").write_text("", encoding="utf-8")

    content_hash = hashlib.sha256(script_text.encode("utf-8")).hexdigest()[:16]
    episode_id = hashlib.sha256(episode["guid"].encode("utf-8")).hexdigest()[:12]
    safe_title = episode["title"].replace('"', "'")
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    md_content = (
        "---\n"
        f'episode_id: "{episode_id}"\n'
        f'podcast: "{episode["podcast_name"]}"\n'
        f'title: "{safe_title}"\n'
        f'published_at: "{episode["published_at"]}"\n'
        f'generated_at: "{generated_at}"\n'
        f'char_count: {stats["chinese_chars"]}\n'
        f'sha256: "{content_hash}"\n'
        "---\n\n"
        f"{script_text}\n"
    )
    (feed_dir / "latest.md").write_text(md_content, encoding="utf-8")

    notes_md = (
        f"# {episode['podcast_name']} — {safe_title}\n\n"
        f"- 发布时间：{episode['published_at']}\n"
        f"- 生成时间：{generated_at}\n"
        f"- 期号：{episode_id}\n\n"
        "## 原播客真实要点笔记（供核验）\n\n"
        f"{source_notes}\n"
    )
    (feed_dir / "notes.md").write_text(notes_md, encoding="utf-8")

    (feed_dir / "index.html").write_text(
        f"<!doctype html><meta charset='utf-8'><title>Arsenal CN Script</title>"
        f"<p>Latest episode: {safe_title} ({episode['published_at']})</p>"
        f"<p><a href='./latest.md'>latest.md</a> | <a href='./notes.md'>notes.md (事实核验笔记)</a></p>\n",
        encoding="utf-8",
    )
    return episode_id


def main() -> int:
    parser = argparse.ArgumentParser(description="Arsenal CN Podcast Script Pipeline")
    parser.add_argument("--dry-run", action="store_true", help="Only fetch RSS and print queue")
    parser.add_argument("--force-latest", action="store_true", help="Force process newest episode")
    parser.add_argument("--feed-id", default="", help="Optional feed id (arsecast, arsenal_vision, handbrake_off)")
    args = parser.parse_args()

    config = load_json(CONFIG_PATH, {})
    state = load_json(
        STATE_PATH,
        {"processed_guids": [], "queue": [], "last_published": None},
    )

    feed_id = args.feed_id.strip() or None
    new_candidates = fetch_new_episodes(
        config, state, force_latest=args.force_latest, feed_id=feed_id
    )
    if args.force_latest and new_candidates:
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

    with tempfile.TemporaryDirectory() as tmpdir:
        mp3_path = Path(tmpdir) / "episode.mp3"
        download_audio(target["audio_url"], mp3_path)
        script_text, source_notes, stats = generate_script_with_gemini(target, mp3_path)

    episode_id = write_latest_markdown(target, script_text, source_notes, stats, feed_dir)
    print(f"Published latest.md (episode_id={episode_id}, chars={stats['chinese_chars']})")

    if not args.force_latest and state["queue"]:
        state["queue"].pop(0)
    if target["guid"] not in state["processed_guids"]:
        state["processed_guids"].append(target["guid"])
        state["processed_guids"] = state["processed_guids"][-100:]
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
