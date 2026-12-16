"""Group word-level timestamps into caption groups."""

import string
from typing import List, Dict

import config


def _clean_word_text(text: str, remove_punctuation: bool) -> str:
    if not remove_punctuation:
        return text.strip()
    cleaned = "".join(
        char if char not in string.punctuation or char == "'" else " "
        for char in text
    )
    return " ".join(cleaned.split())


def get_caption_groups(
    timestamps: List[Dict],
    clip_duration: float = None,
    max_words: int = None,
    remove_punctuation: bool = None,
    speaker_dominance_threshold: float = None,
    max_chars: int = None,
    break_on_sentence_end: bool = None,
) -> List[Dict]:
    """Group word-level timestamps into captions.

    Returns a list of dictionaries with caption_start, caption_end,
    caption_text, caption_speaker, and per-word timings in ``words``.
    """
    if max_words is None:
        max_words = config.MAX_WORDS_PER_CAPTION
    if remove_punctuation is None:
        remove_punctuation = config.REMOVE_PUNCTUATION
    if speaker_dominance_threshold is None:
        speaker_dominance_threshold = config.SPEAKER_DOMINANCE_THRESHOLD
    if max_chars is None:
        max_chars = getattr(config, "MAX_CHARS_PER_CAPTION", 22)
    if break_on_sentence_end is None:
        break_on_sentence_end = getattr(config, "BREAK_ON_SENTENCE_END", True)

    max_caption_duration = getattr(config, "MAX_CAPTION_DURATION", 2.5)
    show_speaker_labels = getattr(config, "SHOW_SPEAKER_LABELS", False)

    groups = []
    queued_words = []
    group_start = None
    group_speaker = None
    group_chars = 0

    for pos, timestamp in enumerate(timestamps):
        word_start, word_end = timestamp["timestamp"]
        text = timestamp["text"]
        speaker = timestamp.get("speaker", None)

        if group_start is None:
            group_start = word_start
            group_speaker = speaker
            group_chars = 0

        word_chars = len(text.strip())
        projected_chars = group_chars + (1 if queued_words else 0) + word_chars

        should_break = False
        if pos + 1 < len(timestamps):
            next_ts = timestamps[pos + 1]
            next_word_start = next_ts["timestamp"][0]
            next_speaker = next_ts.get("speaker", None)
            next_text = next_ts["text"].strip()
            gap_to_next = next_word_start - word_end
            ends_sentence = break_on_sentence_end and text.rstrip().endswith((".", "?", "!"))
            next_exceeds_chars = (
                max_chars > 0
                and (projected_chars + 1 + len(next_text)) > max_chars
            )
            if (
                next_speaker != group_speaker
                or gap_to_next > 0.5
                or len(queued_words) + 1 >= max_words
                or ends_sentence
                or next_exceeds_chars
            ):
                should_break = True
        else:
            should_break = True

        queued_words.append(
            {"text": text, "start": word_start, "end": word_end, "speaker": speaker}
        )
        group_chars = projected_chars

        if should_break:
            # Trim abnormally stretched WhisperX end-timestamps on the last word
            # (e.g. a 1-syllable word stretched across 5s of trailing silence).
            last_w = queued_words[-1]
            last_clean = _clean_word_text(last_w["text"], remove_punctuation=True)
            natural_max = min(1.8, max(0.85, 0.14 * len(last_clean) + 0.40))
            if last_w["end"] - last_w["start"] > natural_max:
                last_w["end"] = last_w["start"] + natural_max

            caption_start = group_start
            caption_end = last_w["end"]
            if clip_duration is not None and caption_end > clip_duration:
                caption_end = clip_duration

            caption_start = round(caption_start, 3)
            caption_end = round(caption_end, 3)

            if caption_start >= caption_end:
                queued_words = []
                group_start = None
                group_speaker = None
                group_chars = 0
                continue

            # Color the caption by the majority speaker, not the first word:
            # a mislabeled first word (diarization boundary bleed) should not
            # repaint the whole caption. Ties keep the first word's speaker.
            caption_speaker = group_speaker
            if len(queued_words) > 1:
                speaker_counts = {}
                for word in queued_words:
                    word_speaker = word.get("speaker")
                    if word_speaker:
                        speaker_counts[word_speaker] = (
                            speaker_counts.get(word_speaker, 0) + 1
                        )
                if speaker_counts:
                    total_words = sum(speaker_counts.values())
                    winner, wcount = max(speaker_counts.items(), key=lambda kv: kv[1])
                    if (
                        winner != group_speaker
                        and wcount > speaker_counts.get(group_speaker, 0)
                        and wcount / total_words >= speaker_dominance_threshold
                    ):
                        caption_speaker = winner

            word_entries = []
            for w in queued_words:
                w_text = _clean_word_text(w["text"], remove_punctuation)
                if not w_text:
                    continue
                word_entries.append({
                    "text": w_text,
                    "start": round(w["start"], 3),
                    "end": round(min(w["end"], caption_end), 3),
                })

            caption_text = " ".join(w["text"] for w in word_entries)
            if not caption_text:
                queued_words = []
                group_start = None
                group_speaker = None
                group_chars = 0
                continue

            speaker_prefix = ""
            if show_speaker_labels and caption_speaker:
                speaker_num = int(caption_speaker.split("_")[-1]) + 1 if "_" in caption_speaker else 1
                speaker_prefix = f"[Speaker {speaker_num}]: "
                caption_text = f"{speaker_prefix}{caption_text}"

            groups.append(
                {
                    "caption_start": caption_start,
                    "caption_end": caption_end,
                    "caption_text": caption_text,
                    "caption_speaker": caption_speaker,
                    "words": word_entries,
                    "speaker_prefix": speaker_prefix,
                }
            )

            queued_words = []
            group_start = None
            group_speaker = None
            group_chars = 0

    # --- Caption duration cap & non-overlap guard ---
    # Fixes lingering captions from WhisperX end-timestamp overestimation and
    # ensures a caption never extends past the next caption's start (which
    # causes libass to stack two captions vertically on screen).
    # Set MAX_CAPTION_DURATION = 0.0 in config.py to disable the max cap.
    if groups:
        for i in range(len(groups)):
            start = groups[i]["caption_start"]
            end = groups[i]["caption_end"]
            next_start = groups[i + 1]["caption_start"] if i + 1 < len(groups) else None

            if max_caption_duration > 0:
                end = min(end, start + max_caption_duration)

            # Apply a 0.5s minimum readability floor only up to the next caption's start
            min_end = start + 0.5
            if next_start is not None:
                end = min(end, next_start)
                min_end = min(min_end, next_start)

            groups[i]["caption_end"] = round(max(end, min_end), 3)

    return groups
