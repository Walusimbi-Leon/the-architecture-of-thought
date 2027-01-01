#!/usr/bin/env python3
"""Synchronized Read-Along Subtitle (.ass & .srt) Generator for *The Architecture of Thought*.

Extracts word-level timestamps from the audiobook audio using faster-whisper,
aligns them cleanly to the canonical script .txt file (preserving exact book
spelling, punctuation, and [PAUSE] cues), groups words into steady 25-35 word
multi-line reading blocks, and writes an .ass subtitle file where:
  - The full passage appears first in crisp white inside a steady rounded card
  - A bright yellow/gold highlight then sweeps smoothly word-by-word as read aloud
  - Already-read words settle to soft cool silver-white so your eyes never lose place
"""

from __future__ import annotations

import argparse
import bisect
import difflib
import math
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

LINE_TAG_RE = re.compile(r"^\[([A-Z0-9_]+)\]\s*(.*)$")
PAUSE_TAG_RE = re.compile(r"^\[PAUSE\s+([0-9]+(?:\.[0-9]+)?)\]$")
SENTENCE_END_RE = re.compile(r"[.!?…]+[\"”'’\)\]]*$")
CLAUSE_END_RE = re.compile(r"[,;:—–-]+[\"”'’\)\]]*$")

# ASS color format is &HAABBGGRR& (Blue, Green, Red order)
COLOR_ACTIVE_WORD = "&H0054D1FF&"    # Warm yellow-gold (#FFD154)
COLOR_SPOKEN_WORD = "&H00D4CCC2&"    # Soft cool silver-white (#C2CCD4)
COLOR_UPCOMING_WORD = "&H00FFFFFF&"  # Pure white (#FFFFFF)
BOX_BG_BGR = "&H1A0F0A&"             # Deep midnight obsidian (#0A0F1A)
BOX_BG_ALPHA = "&H52&"               # ~68% opacity for high legibility


@dataclass
class TimedWord:
    text: str
    start: float
    end: float
    break_after: bool = False


@dataclass
class ScriptToken:
    text: str
    norm: str
    break_after: bool = False


def norm_word(token: str) -> str:
    """Normalize a word token for resilient alignment between script and ASR."""
    s = token.strip()
    s = s.replace("ß", "ss").replace("’", "'").replace("‘", "'")
    s = s.replace("“", '"').replace("”", '"')
    s = s.lower()
    s = re.sub(r"[^a-z0-9äöüß']", "", s)
    s = s.replace("ä", "a").replace("ö", "o").replace("ü", "u")
    s = s.strip("'")
    return s


def split_speech_tokens(text: str) -> List[str]:
    """
    Split a line of book text into display tokens while separating em-dashes
    and ellipses cleanly so TTS word counts match.
    """
    expanded = re.sub(r"(\S)—(\S)", r"\1— \2", text.strip())
    expanded = re.sub(r"(\S)\.\.\.(\S)", r"\1... \2", expanded)
    return [tok for tok in expanded.split() if tok]


def parse_script_tokens(script_path: Path) -> List[ScriptToken]:
    """Parse an audiobook part .txt file into ordered ScriptToken items."""
    tokens: List[ScriptToken] = []
    raw_lines = script_path.read_text(encoding="utf-8").splitlines()
    for raw in raw_lines:
        line = raw.strip()
        if not line:
            continue
        pause_match = PAUSE_TAG_RE.match(line)
        if pause_match:
            pause_sec = float(pause_match.group(1))
            if pause_sec >= 0.45 and tokens:
                tokens[-1].break_after = True
            continue
        tag_match = LINE_TAG_RE.match(line)
        if tag_match:
            text = tag_match.group(2).strip()
        else:
            text = line
        if not text or not any(ch.isalnum() for ch in text):
            continue
        line_words = split_speech_tokens(text)
        for w in line_words:
            tokens.append(ScriptToken(text=w, norm=norm_word(w), break_after=False))
    return tokens


def transcribe_words(
    audio_path: Path,
    model_name: str,
    device: str = "cpu",
    compute_type: str = "int8",
) -> Tuple[List[TimedWord], float]:
    """Run faster-whisper with VAD and word-level timestamps."""
    from faster_whisper import WhisperModel

    print(f"Loading faster-whisper model '{model_name}' ({device}/{compute_type})...", flush=True)
    t0 = time.time()
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    segments, info = model.transcribe(
        str(audio_path),
        language="en",
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 250},
    )
    duration = float(getattr(info, "duration", 0.0) or 0.0)
    words: List[TimedWord] = []
    next_log_sec = 300.0
    for seg in segments:
        if seg.end >= next_log_sec:
            pct = f" ({(seg.end / duration * 100):.1f}%)" if duration > 0 else ""
            print(
                f"  transcribed {seg.end / 60:.1f}m{pct} — {len(words)} words so far",
                flush=True,
            )
            next_log_sec += 300.0
        seg_words = getattr(seg, "words", None) or []
        for w in seg_words:
            txt = (w.word or "").strip()
            if not txt:
                continue
            start = max(0.0, float(w.start))
            end = max(start + 0.04, float(w.end))
            words.append(TimedWord(text=txt, start=start, end=end))
    print(
        f"Whisper extraction finished in {time.time() - t0:.1f}s: "
        f"{len(words)} spoken words extracted.",
        flush=True,
    )
    return words, duration


def _unique_trigram_anchors(
    s_norms: Sequence[str],
    w_norms: Sequence[str],
) -> List[Tuple[int, int]]:
    """Find monotonically increasing anchors from trigrams unique to both sequences."""
    def build_unique_trigrams(seq: Sequence[str]) -> Dict[Tuple[str, str, str], int]:
        counts: Dict[Tuple[str, str, str], int] = {}
        first_idx: Dict[Tuple[str, str, str], int] = {}
        for i in range(len(seq) - 2):
            a, b, c = seq[i], seq[i + 1], seq[i + 2]
            if not (a and b and c):
                continue
            tri = (a, b, c)
            counts[tri] = counts.get(tri, 0) + 1
            if counts[tri] == 1:
                first_idx[tri] = i
        return {tri: idx for tri, idx in first_idx.items() if counts[tri] == 1}

    s_tri = build_unique_trigrams(s_norms)
    w_tri = build_unique_trigrams(w_norms)
    candidates: List[Tuple[int, int]] = []
    for tri, si in s_tri.items():
        wi = w_tri.get(tri)
        if wi is not None:
            candidates.append((si, wi))
    candidates.sort(key=lambda pair: pair[0])
    if not candidates:
        return []

    tails_val: List[int] = []
    tails_cand_idx: List[int] = []
    parent = [-1] * len(candidates)
    for idx, (_, wi) in enumerate(candidates):
        pos = bisect.bisect_left(tails_val, wi)
        if pos == len(tails_val):
            tails_val.append(wi)
            tails_cand_idx.append(idx)
        else:
            tails_val[pos] = wi
            tails_cand_idx[pos] = idx
        if pos > 0:
            parent[idx] = tails_cand_idx[pos - 1]

    lis: List[Tuple[int, int]] = []
    cur = tails_cand_idx[-1]
    while cur != -1:
        lis.append(candidates[cur])
        cur = parent[cur]
    lis.reverse()
    return lis


def _distribute_span(
    tokens: Sequence[ScriptToken],
    span_start: float,
    span_end: float,
) -> List[Tuple[float, float]]:
    """Distribute a time window across tokens proportionally to character length."""
    n = len(tokens)
    if n == 0:
        return []
    span_end = max(span_end, span_start + 0.04 * n)
    total_dur = span_end - span_start
    weights = [max(len(t.norm), 2) for t in tokens]
    weight_sum = sum(weights) or n
    out: List[Tuple[float, float]] = []
    cursor = span_start
    for idx, w in enumerate(weights):
        if idx == n - 1:
            nxt = span_end
        else:
            nxt = cursor + total_dur * (w / weight_sum)
        out.append((cursor, max(cursor + 0.03, nxt)))
        cursor = nxt
    return out


def align_script_to_whisper(
    script_tokens: Sequence[ScriptToken],
    whisper_words: Sequence[TimedWord],
    total_duration: Optional[float] = None,
) -> Tuple[List[TimedWord], float]:
    """
    Align canonical script tokens to Whisper word timestamps using unique-trigram
    anchoring plus local SequenceMatcher on inter-anchor gaps.
    Returns (aligned_words, match_ratio).
    """
    if not script_tokens or not whisper_words:
        return list(whisper_words), 0.0
    s_norms = [t.norm for t in script_tokens]
    w_norms = [norm_word(w.text) for w in whisper_words]
    anchors = _unique_trigram_anchors(s_norms, w_norms)
    boundaries: List[Tuple[int, int]] = [(-1, -1)]
    for si, wi in anchors:
        for k in range(3):
            if si + k > boundaries[-1][0] and wi + k > boundaries[-1][1]:
                boundaries.append((si + k, wi + k))
    boundaries.append((len(script_tokens), len(whisper_words)))

    assigned: List[Optional[Tuple[float, float]]] = [None] * len(script_tokens)
    matched_count = 0
    for b_idx in range(len(boundaries) - 1):
        s_anchor, w_anchor = boundaries[b_idx]
        s_next, w_next = boundaries[b_idx + 1]
        if s_anchor >= 0 and w_anchor >= 0:
            assigned[s_anchor] = (whisper_words[w_anchor].start, whisper_words[w_anchor].end)
            matched_count += 1
        s_gap_start = s_anchor + 1
        s_gap_end = s_next
        w_gap_start = w_anchor + 1
        w_gap_end = w_next
        if s_gap_start >= s_gap_end or w_gap_start >= w_gap_end:
            continue
        sm = difflib.SequenceMatcher(
            None,
            s_norms[s_gap_start:s_gap_end],
            w_norms[w_gap_start:w_gap_end],
            autojunk=False,
        )
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for offset in range(i2 - i1):
                    ww = whisper_words[w_gap_start + j1 + offset]
                    assigned[s_gap_start + i1 + offset] = (ww.start, ww.end)
                matched_count += i2 - i1
            elif tag == "replace" and (i2 - i1) > 0 and (j2 - j1) > 0:
                span_s = whisper_words[w_gap_start + j1].start
                span_e = whisper_words[w_gap_start + j2 - 1].end
                spans = _distribute_span(
                    script_tokens[s_gap_start + i1 : s_gap_start + i2],
                    span_s,
                    span_e,
                )
                for offset, pair in enumerate(spans):
                    assigned[s_gap_start + i1 + offset] = pair
                matched_count += min(i2 - i1, j2 - j1)

    match_ratio = matched_count / max(len(script_tokens), 1)
    if match_ratio < 0.35:
        return list(whisper_words), match_ratio

    audio_end = max(whisper_words[-1].end, float(total_duration or 0.0))
    i = 0
    n = len(script_tokens)
    while i < n:
        if assigned[i] is not None:
            i += 1
            continue
        run_start = i
        while i < n and assigned[i] is None:
            i += 1
        run_end = i
        prev_end = assigned[run_start - 1][1] if run_start > 0 else max(0.0, whisper_words[0].start)
        next_start = assigned[run_end][0] if run_end < n else audio_end
        if next_start <= prev_end:
            next_start = prev_end + 0.18 * (run_end - run_start)
        spans = _distribute_span(script_tokens[run_start:run_end], prev_end, next_start)
        for offset, pair in enumerate(spans):
            assigned[run_start + offset] = pair

    aligned: List[TimedWord] = []
    last_t = 0.0
    for tok, span in zip(script_tokens, assigned):
        assert span is not None
        s, e = span
        s = max(last_t, s)
        e = max(s + 0.04, e)
        aligned.append(
            TimedWord(
                text=tok.text,
                start=s,
                end=e,
                break_after=tok.break_after,
            )
        )
        last_t = s
    return aligned, match_ratio


def _default_min_words(max_words: int) -> int:
    if max_words <= 8:
        return max(2, max_words - 2)
    return max(12, min(max_words - 6, int(round(max_words * 0.78))))


def _default_max_chars(max_words: int) -> int:
    return max(48, int(round(max_words * 7.5)))


def _default_line_wrap_chars(font_size: int, usable_width_px: int) -> int:
    inner_px = max(480, usable_width_px - 168)
    return max(22, min(60, int(round(inner_px / (font_size * 0.61)))))


def group_phrases(
    words: Sequence[TimedWord],
    max_words: int = 32,
    min_words: Optional[int] = None,
    max_chars: Optional[int] = None,
    pause_break_sec: float = 4.0,
) -> List[List[TimedWord]]:
    """
    Group timed words into steady, comfortable read-along blocks (~25-35 words).
    - Never breaks prematurely on short sentences; keeps reading blocks calm on screen.
    - Once `min_words` is reached, prefers breaking cleanly at a sentence end,
      clause punctuation, or script [PAUSE] break.
    - Looks ahead up to 4 words (capped at max_words + 3) to finish an imminent
      sentence on the same screen instead of leaving a tiny tail.
    - Only forces a break early on long silences exceeding `pause_break_sec`.
    - Merges tiny trailing orphan blocks (< 8 words) into the previous screen.
    """
    if not words:
        return []

    eff_min = _default_min_words(max_words) if min_words is None else max(1, min(min_words, max_words))
    eff_chars = _default_max_chars(max_words) if max_chars is None else max(32, max_chars)
    hard_max_words = max_words + 3  # Allows 32 -> 35 max to finish a sentence cleanly

    phrases: List[List[TimedWord]] = []
    cur: List[TimedWord] = []
    cur_chars = 0
    n = len(words)
    i = 0

    while i < n:
        w = words[i]
        gap = (w.start - cur[-1].end) if cur else 0.0
        add_len = len(w.text) + (1 if cur else 0)

        # Force page break only on long narration pauses
        if cur and gap > pause_break_sec:
            phrases.append(cur)
            cur = []
            cur_chars = 0
            continue

        at_limit = bool(cur) and (len(cur) >= max_words or cur_chars + add_len > eff_chars)
        if at_limit:
            # Look ahead up to 4 words to finish an imminent sentence cleanly
            lookahead_end = None
            la_chars = cur_chars
            for off in range(0, min(4, n - i)):
                lw = words[i + off]
                la_gap = lw.start - (cur[-1].end if off == 0 else words[i + off - 1].end)
                if la_gap > pause_break_sec:
                    break
                la_chars += len(lw.text) + 1
                if len(cur) + off + 1 > hard_max_words or la_chars > eff_chars + 34:
                    break
                if SENTENCE_END_RE.search(lw.text):
                    lookahead_end = off + 1
                    break
            if lookahead_end is not None:
                for off in range(lookahead_end):
                    cur.append(words[i + off])
                phrases.append(cur)
                cur = []
                cur_chars = 0
                i += lookahead_end
                continue

            # Backtrack inside cur to the cleanest sentence, clause, or pause break
            cut = None
            min_cut = max(1, min(eff_min, len(cur)))
            for j in range(len(cur) - 1, min_cut - 2, -1):
                if SENTENCE_END_RE.search(cur[j].text):
                    cut = j + 1
                    break
            if cut is None:
                for j in range(len(cur) - 1, min_cut - 2, -1):
                    if CLAUSE_END_RE.search(cur[j].text):
                        cut = j + 1
                        break
            if cut is None:
                for j in range(len(cur) - 1, min_cut - 2, -1):
                    if cur[j].break_after:
                        cut = j + 1
                        break
            if cut is not None and 0 < cut < len(cur):
                phrases.append(cur[:cut])
                cur = cur[cut:]
                cur_chars = sum(len(x.text) for x in cur) + max(0, len(cur) - 1)
                continue

            phrases.append(cur)
            cur = []
            cur_chars = 0
            continue

        cur.append(w)
        cur_chars += len(w.text) + (1 if len(cur) > 1 else 0)
        i += 1

        # Clean soft break once comfortably inside the target word window
        if i < n and len(cur) >= eff_min:
            next_gap = words[i].start - cur[-1].end
            if next_gap <= pause_break_sec:
                prev_txt = cur[-1].text
                if SENTENCE_END_RE.search(prev_txt):
                    phrases.append(cur)
                    cur = []
                    cur_chars = 0
                elif (
                    len(cur) >= max(eff_min + 3, int(round(max_words * 0.90)))
                    and (CLAUSE_END_RE.search(prev_txt) or cur[-1].break_after)
                ):
                    phrases.append(cur)
                    cur = []
                    cur_chars = 0

    if cur:
        phrases.append(cur)

    # Merge tiny trailing orphan block into the preceding block when it fits
    if len(phrases) >= 2 and len(phrases[-1]) < 8:
        merged_words = len(phrases[-2]) + len(phrases[-1])
        merged_chars = len(" ".join(x.text for x in phrases[-2] + phrases[-1]))
        prev_gap = phrases[-1][0].start - phrases[-2][-1].end
        if len(phrases[-1]) <= 3 or (
            prev_gap <= pause_break_sec + 2.0
            and merged_words <= hard_max_words + 4
            and merged_chars <= eff_chars + 55
        ):
            phrases[-2] = phrases[-2] + phrases[-1]
            phrases.pop()

    # Merge tiny opening block (< 4 words) if closely followed
    if len(phrases) >= 2 and len(phrases[0]) <= 3:
        first_gap = phrases[1][0].start - phrases[0][-1].end
        if first_gap <= pause_break_sec and len(phrases[0]) + len(phrases[1]) <= hard_max_words + 2:
            phrases[1] = phrases[0] + phrases[1]
            phrases.pop(0)

    return phrases


def wrap_phrase_lines(
    phrase: Sequence[TimedWord],
    line_wrap_chars: int = 45,
) -> List[Tuple[int, int]]:
    """Split a reading block into visually balanced multi-line spans using DP."""
    m = len(phrase)
    if m == 0:
        return []
    words = [w.text for w in phrase]
    total_len = sum(len(x) for x in words) + max(0, m - 1)
    if total_len <= line_wrap_chars:
        return [(0, m)]

    target_lines = max(2, math.ceil(total_len / max(16, line_wrap_chars)))
    target_len = total_len / target_lines
    inf = 1e18
    dp = [inf] * (m + 1)
    nxt = [m] * (m + 1)
    dp[m] = 0.0

    for i in range(m - 1, -1, -1):
        line_len = 0
        for j in range(i + 1, m + 1):
            line_len += len(words[j - 1]) + (1 if j - 1 > i else 0)
            if j > i + 1 and line_len > line_wrap_chars + 6:
                break
            over = max(0, line_len - line_wrap_chars)
            diff = line_len - target_len
            cost = diff * diff + (over * over * 28.0)
            if j < m:
                prev_word = phrase[j - 1]
                if SENTENCE_END_RE.search(prev_word.text):
                    cost -= 42.0
                elif CLAUSE_END_RE.search(prev_word.text):
                    cost -= 22.0
                elif prev_word.break_after:
                    cost -= 16.0
                # Strongly discourage leaving a single-word widow on the last line
                if m - j == 1 and line_len > 14:
                    cost += 260.0
            if cost + dp[j] < dp[i]:
                dp[i] = cost + dp[j]
                nxt[i] = j

    spans: List[Tuple[int, int]] = []
    idx = 0
    while idx < m:
        spans.append((idx, nxt[idx]))
        idx = nxt[idx]
    return spans


def _load_pil_font(font_name: str, font_size: int):
    """Best-effort PIL TrueType font loader for pixel-exact obsidian card sizing."""
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    ]
    try:
        res = subprocess.run(
            ["fc-match", "-f", "%{file}", f"{font_name}:bold"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        fp = res.stdout.strip()
        if fp:
            candidates.insert(0, fp)
    except Exception:
        pass
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, font_size)
            except Exception:
                continue
    return None


def _estimate_text_width_px(text: str, font_size: int, pil_font=None) -> float:
    if pil_font is not None:
        try:
            bbox = pil_font.getbbox(text)
            return float(bbox[2] - bbox[0])
        except Exception:
            pass
    units = 0.0
    for ch in text:
        if ch == " ":
            units += 0.34
        elif ch in "ilIjtf.,:;!'’\"|()[]":
            units += 0.37
        elif ch in "mwMW@%—–":
            units += 0.88
        elif ch.isupper():
            units += 0.70
        elif ch.isdigit():
            units += 0.62
        else:
            units += 0.60
    return units * font_size


def _rounded_rect_ass_path(x: int, y: int, rw: int, rh: int, rad: int) -> str:
    rad = max(0, min(rad, rw // 2, rh // 2))
    k = int(round(rad * 0.55228))
    x1, y1 = x + rw, y + rh
    return (
        f"m {x + rad} {y} "
        f"l {x1 - rad} {y} "
        f"b {x1 - rad + k} {y} {x1} {y + rad - k} {x1} {y + rad} "
        f"l {x1} {y1 - rad} "
        f"b {x1} {y1 - rad + k} {x1 - rad + k} {y1} {x1 - rad} {y1} "
        f"l {x + rad} {y1} "
        f"b {x + rad - k} {y1} {x} {y1 - rad + k} {x} {y1 - rad} "
        f"l {x} {y + rad} "
        f"b {x} {y + rad - k} {x + rad - k} {y} {x + rad} {y}"
    )


def _escape_ass(text: str) -> str:
    """Escape characters that have special meaning inside ASS override tags."""
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")")


def _format_ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    cs_total = int(round(seconds * 100))
    h, rem = divmod(cs_total, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _format_srt_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    ms_total = int(round(seconds * 1000))
    h, rem = divmod(ms_total, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _render_styled_phrase(
    phrase: Sequence[TimedWord],
    spans: Sequence[Tuple[int, int]],
    active_idx: int,
    spoken_up_to: int,
) -> str:
    """
    Render one frame state for the whole visible reading block:
      - active_idx: word highlighted in bright yellow/gold (-1 before reading starts / mid-pause)
      - spoken_up_to: words <= spoken_up_to (and != active_idx) shown in soft silver-white
      - upcoming words: crisp pure white
    """
    line_strs: List[str] = []
    for a, b in spans:
        parts: List[str] = []
        for k in range(a, b):
            if k > a:
                parts.append(" ")
            esc = _escape_ass(phrase[k].text)
            if k == active_idx:
                parts.append(f"{{\\c{COLOR_ACTIVE_WORD}}}{esc}")
            elif k <= spoken_up_to:
                parts.append(f"{{\\c{COLOR_SPOKEN_WORD}}}{esc}")
            else:
                parts.append(f"{{\\c{COLOR_UPCOMING_WORD}}}{esc}")
        line_strs.append("".join(parts))
    return r"\N".join(line_strs)


def write_ass_subtitles(
    phrases: Sequence[Sequence[TimedWord]],
    output_path: Path,
    pause_clear_sec: float = 4.0,
    lead_in_sec: float = 0.35,
    font_name: str = "DejaVu Sans",
    font_size: int = 56,
    alignment: int = 5,
    margin_v: int = 0,
    margin_l: int = 100,
    margin_r: int = 100,
    play_res_x: int = 1920,
    play_res_y: int = 1080,
    line_wrap_chars: Optional[int] = None,
    center_y: Optional[int] = None,
) -> int:
    """
    Write an ASS v4+ file where each 25-35 word block appears FIRST in crisp white
    on a steady rounded obsidian card, and then the yellow/gold highlight sweeps
    through each word as it is read aloud.
    """
    usable_w = max(480, play_res_x - margin_l - margin_r)
    eff_wrap = (
        _default_line_wrap_chars(font_size, usable_w)
        if not line_wrap_chars
        else line_wrap_chars
    )

    cx = play_res_x // 2
    if center_y is not None and center_y > 0:
        cy = center_y
    elif alignment in (1, 2, 3):
        cy = play_res_y - max(180, margin_v + 200)
    else:
        cy = play_res_y // 2  # Middle-center for clean audiobook presentation

    pil_font = _load_pil_font(font_name, font_size)
    header = "\n".join([
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {play_res_x}",
        f"PlayResY: {play_res_y}",
        "ScaledBorderAndShadow: yes",
        "WrapStyle: 2",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
        (
            f"Style: Card,{font_name},10,&H00000000&,&H00000000&,&H00000000&,&H00000000&,"
            "0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1"
        ),
        (
            f"Style: ReadAlong,{font_name},{font_size},{COLOR_UPCOMING_WORD},"
            f"{COLOR_ACTIVE_WORD},&H9006090F&,&H9006090F&,"
            f"-1,0,0,0,100,100,0,0,1,2,2,{alignment},{margin_l},{margin_r},{margin_v},1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ])

    num_phrases = len(phrases)
    phrase_bounds: List[Tuple[float, float]] = []
    for p_idx, phrase in enumerate(phrases):
        if not phrase:
            phrase_bounds.append((0.0, 0.0))
            continue
        p_start = phrase[0].start
        prev_end = phrase_bounds[-1][1] if phrase_bounds else 0.0
        prev_word_end = phrases[p_idx - 1][-1].end if p_idx > 0 and phrases[p_idx - 1] else 0.0
        # Show the whole text block slightly before word 0 lights up so viewers can read ahead
        if p_idx == 0:
            p_start = max(0.0, p_start - max(0.15, lead_in_sec))
        else:
            gap_from_prev_word = p_start - prev_word_end
            if gap_from_prev_word >= 0.08:
                desired_lead = min(lead_in_sec, gap_from_prev_word - 0.02)
                p_start = max(prev_word_end + 0.02, p_start - max(0.06, desired_lead))
            else:
                p_start = max(prev_end, p_start)

        p_end = phrase[-1].end + 0.45
        if p_idx + 1 < num_phrases and phrases[p_idx + 1]:
            next_start = phrases[p_idx + 1][0].start
            gap = next_start - phrase[-1].end
            if gap <= pause_clear_sec:
                # Leave room for the next page's white lead-in without clipping this last word
                if gap >= 0.08:
                    next_lead = min(lead_in_sec, gap - 0.02)
                    p_end = max(phrase[-1].end + 0.02, next_start - max(0.06, next_lead))
                else:
                    p_end = max(phrase[-1].end + 0.02, next_start)
            else:
                p_end = min(phrase[-1].end + 0.90, max(phrase[-1].end + 0.08, next_start - 0.25))

        p_start = max(prev_end, p_start)
        phrase_bounds.append((p_start, max(p_start + 0.08, p_end)))

    events: List[str] = []
    prev_ev_end = 0.0
    text_event_count = 0

    for p_idx, phrase in enumerate(phrases):
        if not phrase:
            continue
        spans = wrap_phrase_lines(phrase, line_wrap_chars=eff_wrap)
        p_start, p_end = phrase_bounds[p_idx]

        # Fixed pixel geometry per page so the rounded obsidian card stays completely steady
        line_texts = [" ".join(w.text for w in phrase[a:b]) for a, b in spans]
        max_line_px = max(
            (_estimate_text_width_px(lt, font_size, pil_font) for lt in line_texts),
            default=500.0,
        )
        card_w = int(min(play_res_x - 88, max(720, round(max_line_px + 156))))
        text_h = len(spans) * font_size * 1.05
        card_h = int(min(play_res_y - 120, max(140, round(text_h + 84))))
        min_cy = 56 + card_h // 2
        max_cy = play_res_y - 56 - card_h // 2
        eff_cy = max(min_cy, min(max_cy, cy)) if max_cy >= min_cy else (play_res_y // 2)

        x0 = cx - card_w // 2
        y0 = eff_cy - card_h // 2
        rad = min(28, max(16, int(round(font_size * 0.44))))
        rect_path = _rounded_rect_ass_path(x0, y0, card_w, card_h, rad)
        events.append(
            f"Dialogue: 0,{_format_ass_time(p_start)},{_format_ass_time(p_end)},"
            f"Card,,0,0,0,,{{\\an7\\pos(0,0)\\bord0\\shad0\\1c{BOX_BG_BGR}\\1a{BOX_BG_ALPHA}\\p1}}"
            f"{rect_path}{{\\p0}}"
        )

        pos_tag = f"{{\\an5\\pos({cx},{eff_cy - 3})}}"

        # 1) Lead-in state: display the FULL block in crisp white BEFORE yellow highlight starts
        if phrase[0].start - p_start >= 0.04:
            lead_end = min(p_end, phrase[0].start)
            if lead_end > p_start:
                body = _render_styled_phrase(phrase, spans, active_idx=-1, spoken_up_to=-1)
                events.append(
                    f"Dialogue: 1,{_format_ass_time(p_start)},{_format_ass_time(lead_end)},"
                    f"ReadAlong,,0,0,0,,{pos_tag}{body}"
                )
                prev_ev_end = lead_end
                text_event_count += 1

        # 2) Sweep the yellow/gold highlight word-by-word across the visible block
        for w_idx, word in enumerate(phrase):
            ev_start = max(prev_ev_end, p_start if w_idx == 0 else word.start)
            if w_idx + 1 < len(phrase):
                next_start = phrase[w_idx + 1].start
                gap = next_start - word.end
                if gap > 1.0:
                    active_end = min(p_end, min(next_start - 0.02, max(ev_start + 0.06, word.end + 0.25)))
                    if active_end > ev_start:
                        body = _render_styled_phrase(phrase, spans, active_idx=w_idx, spoken_up_to=w_idx - 1)
                        events.append(
                            f"Dialogue: 1,{_format_ass_time(ev_start)},{_format_ass_time(active_end)},"
                            f"ReadAlong,,0,0,0,,{pos_tag}{body}"
                        )
                        text_event_count += 1
                    rest_start = active_end
                    rest_end = min(p_end, next_start)
                    if rest_end > rest_start:
                        body = _render_styled_phrase(phrase, spans, active_idx=-1, spoken_up_to=w_idx)
                        events.append(
                            f"Dialogue: 1,{_format_ass_time(rest_start)},{_format_ass_time(rest_end)},"
                            f"ReadAlong,,0,0,0,,{pos_tag}{body}"
                        )
                        text_event_count += 1
                    prev_ev_end = max(active_end, rest_end)
                    continue
                ev_end = min(p_end, max(ev_start + 0.02, next_start))
            else:
                tail_active = min(p_end, max(ev_start + 0.04, word.end + 0.18))
                if tail_active > ev_start:
                    body = _render_styled_phrase(phrase, spans, active_idx=w_idx, spoken_up_to=w_idx - 1)
                    events.append(
                        f"Dialogue: 1,{_format_ass_time(ev_start)},{_format_ass_time(tail_active)},"
                        f"ReadAlong,,0,0,0,,{pos_tag}{body}"
                    )
                    text_event_count += 1
                if p_end - tail_active >= 0.05:
                    body = _render_styled_phrase(phrase, spans, active_idx=-1, spoken_up_to=w_idx)
                    events.append(
                        f"Dialogue: 1,{_format_ass_time(tail_active)},{_format_ass_time(p_end)},"
                        f"ReadAlong,,0,0,0,,{pos_tag}{body}"
                    )
                    text_event_count += 1
                prev_ev_end = max(tail_active, p_end)
                continue

            if ev_end <= ev_start:
                continue
            prev_ev_end = ev_end
            body = _render_styled_phrase(phrase, spans, active_idx=w_idx, spoken_up_to=w_idx - 1)
            events.append(
                f"Dialogue: 1,{_format_ass_time(ev_start)},{_format_ass_time(ev_end)},"
                f"ReadAlong,,0,0,0,,{pos_tag}{body}"
            )
            text_event_count += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(header + "\n" + "\n".join(events) + "\n", encoding="utf-8")
    return text_event_count


def write_srt_subtitles(
    phrases: Sequence[Sequence[TimedWord]],
    output_path: Path,
    pause_clear_sec: float = 4.0,
    line_wrap_chars: int = 45,
) -> int:
    """Write a clean standard .srt subtitle file alongside the .ass file."""
    blocks: List[str] = []
    num_phrases = len(phrases)
    for idx, phrase in enumerate(phrases, start=1):
        if not phrase:
            continue
        start = phrase[0].start
        end = phrase[-1].end + 0.45
        if idx < num_phrases and phrases[idx]:
            next_start = phrases[idx][0].start
            if next_start - phrase[-1].end <= pause_clear_sec:
                end = max(phrase[-1].end + 0.08, next_start - 0.05)
            else:
                end = min(phrase[-1].end + 0.90, max(phrase[-1].end + 0.08, next_start - 0.25))
        end = max(start + 0.08, end)
        spans = wrap_phrase_lines(phrase, line_wrap_chars=line_wrap_chars)
        body = "\n".join(" ".join(w.text for w in phrase[a:b]) for a, b in spans)
        blocks.append(f"{idx}\n{_format_srt_time(start)} --> {_format_srt_time(end)}\n{body}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return len(blocks)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate synchronized 25-35 word read-along .ass/.srt subtitles from audiobook audio."
    )
    parser.add_argument("--audio", required=True, help="Input audio/video WAV/MP3/MP4 path.")
    parser.add_argument(
        "--script",
        default="",
        help="Optional script .txt path to restore exact book spelling & punctuation.",
    )
    parser.add_argument("--output", required=True, help="Output .ass subtitle path.")
    parser.add_argument("--srt-output", default="", help="Optional output .srt subtitle path.")
    parser.add_argument("--model", default="base.en", help="faster-whisper model name (default: base.en).")
    parser.add_argument("--min-words", type=int, default=25, help="Target min words per reading block (default: 25).")
    parser.add_argument("--max-words", type=int, default=32, help="Target max words per reading block (default: 32; lookahead allows up to +3).")
    parser.add_argument("--max-chars", type=int, default=0, help="Max chars per block (0 = auto from max-words).")
    parser.add_argument(
        "--pause-clear",
        type=float,
        default=4.0,
        help="Clear/break the reading block on silences longer than this many seconds (default: 4.0).",
    )
    parser.add_argument(
        "--lead-in",
        type=float,
        default=0.35,
        help="Seconds to display the full white text block before yellow highlight starts (default: 0.35).",
    )
    parser.add_argument("--font", default="DejaVu Sans", help="ASS font name.")
    parser.add_argument("--font-size", type=int, default=56, help="ASS font size (default: 56 for 25-35 word cards).")
    parser.add_argument("--alignment", type=int, default=5, help="ASS alignment (5 = middle-center, 2 = bottom-center).")
    parser.add_argument("--margin-v", type=int, default=0, help="ASS vertical margin.")
    parser.add_argument("--margin-l", type=int, default=100, help="ASS left margin.")
    parser.add_argument("--margin-r", type=int, default=100, help="ASS right margin.")
    parser.add_argument("--play-res-x", type=int, default=1920, help="ASS canvas width.")
    parser.add_argument("--play-res-y", type=int, default=1080, help="ASS canvas height.")
    parser.add_argument("--line-wrap-chars", type=int, default=0, help="Chars per wrapped line (0 = auto from font size).")
    parser.add_argument("--center-y", type=int, default=0, help="Vertical center px for reading card (0 = auto).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    audio_path = Path(args.audio)
    if not audio_path.is_file():
        print(f"ERROR: Audio input not found: {audio_path}", file=sys.stderr)
        return 1

    whisper_words, duration = transcribe_words(audio_path, model_name=args.model)
    if not whisper_words:
        print("ERROR: No spoken words detected in audio.", file=sys.stderr)
        return 1

    final_words = whisper_words
    script_arg = (args.script or "").strip()
    if script_arg:
        script_path = Path(script_arg)
        if script_path.is_file():
            script_tokens = parse_script_tokens(script_path)
            print(
                f"Aligning {len(script_tokens)} script words against "
                f"{len(whisper_words)} Whisper words...",
                flush=True,
            )
            aligned, match_ratio = align_script_to_whisper(
                script_tokens, whisper_words, total_duration=duration
            )
            print(f"Alignment match ratio: {match_ratio * 100:.1f}%", flush=True)
            if match_ratio >= 0.35:
                final_words = aligned
            else:
                print(
                    "WARNING: Alignment ratio below 35%; falling back directly to Whisper words.",
                    flush=True,
                )
        else:
            print(
                f"WARNING: Script file not found ({script_path}); using Whisper text directly.",
                flush=True,
            )

    usable_w = max(480, args.play_res_x - args.margin_l - args.margin_r)
    eff_min = args.min_words if args.min_words > 0 else None
    eff_chars = args.max_chars if args.max_chars > 0 else None
    eff_wrap = (
        args.line_wrap_chars
        if args.line_wrap_chars > 0
        else _default_line_wrap_chars(args.font_size, usable_w)
    )

    phrases = group_phrases(
        final_words,
        max_words=args.max_words,
        min_words=eff_min,
        max_chars=eff_chars,
        pause_break_sec=args.pause_clear,
    )
    ass_count = write_ass_subtitles(
        phrases,
        Path(args.output),
        pause_clear_sec=args.pause_clear,
        lead_in_sec=args.lead_in,
        font_name=args.font,
        font_size=args.font_size,
        alignment=args.alignment,
        margin_v=args.margin_v,
        margin_l=args.margin_l,
        margin_r=args.margin_r,
        play_res_x=args.play_res_x,
        play_res_y=args.play_res_y,
        line_wrap_chars=eff_wrap,
        center_y=(args.center_y if args.center_y > 0 else None),
    )
    avg_words = sum(len(p) for p in phrases) / max(1, len(phrases))
    print(
        f"Wrote {ass_count} live word events across {len(phrases)} reading screens "
        f"(avg {avg_words:.1f} words/screen, font {args.font_size}pt, wrap {eff_wrap} chars, "
        f"lead-in {args.lead_in:.2f}s) -> {args.output}"
    )
    if args.srt_output:
        srt_count = write_srt_subtitles(
            phrases,
            Path(args.srt_output),
            pause_clear_sec=args.pause_clear,
            line_wrap_chars=eff_wrap,
        )
        print(f"Wrote {srt_count} SRT cues -> {args.srt_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
