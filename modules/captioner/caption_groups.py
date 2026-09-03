"""Group word-level timestamps into caption groups."""

import logging
import string
from typing import List, Dict

from config import (
    MAX_WORDS_PER_CAPTION,
    MAX_CAPTION_DURATION,
    REMOVE_PUNCTUATION,
    SPEAKER_DOMINANCE_THRESHOLD,
    SHOW_SPEAKER_LABELS,
)


def get_caption_groups(
    timestamps: List[Dict],
    clip_duration: float = None,
    max_words: int = None,
    remove_punctuation: bool = None,
    speaker_dominance_threshold: float = None,
) -> List[Dict]:
    """Group word-level timestamps into captions.

    Returns a list of dictionaries with caption_start, caption_end,
    caption_text, and caption_speaker.
    """
    if max_words is None:
        max_words = MAX_WORDS_PER_CAPTION
    if remove_punctuation is None:
        remove_punctuation = REMOVE_PUNCTUATION
    if speaker_dominance_threshold is None:
        speaker_dominance_threshold = SPEAKER_DOMINANCE_THRESHOLD

    groups = []
    queued_words = []
    group_start = None
    group_speaker = None

    for pos, timestamp in enumerate(timestamps):
        word_start, word_end = timestamp["timestamp"]
        text = timestamp["text"]
        speaker = timestamp.get("speaker", None)

        if group_start is None:
            group_start = word_start
            group_speaker = speaker

        should_break = False
        if pos + 1 < len(timestamps):
            next_word_start = timestamps[pos + 1]["timestamp"][0]
            gap_to_next = next_word_start - word_end
            if (
                speaker != group_speaker
                or gap_to_next > 0.5
                or len(queued_words) >= max_words
            ):
                should_break = True
        else:
            should_break = True

        queued_words.append(
            {"text": text, "start": word_start, "end": word_end, "speaker": speaker}
        )

        if should_break:
            caption_start = group_start
            caption_end = queued_words[-1]["end"]
            if clip_duration is not None and caption_end > clip_duration:
                caption_end = clip_duration

            caption_start = round(caption_start, 3)
            caption_end = round(caption_end, 3)

            if caption_start >= caption_end:
                queued_words = []
                group_start = None
                group_speaker = None
                continue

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
                    for spk, count in speaker_counts.items():
                        dominance_ratio = count / total_words
                        if (
                            dominance_ratio >= speaker_dominance_threshold
                            and spk != group_speaker
                        ):
                            caption_speaker = spk

            caption_text = " ".join(w["text"] for w in queued_words)

            if SHOW_SPEAKER_LABELS and caption_speaker:
                speaker_num = int(caption_speaker.split("_")[-1]) + 1 if "_" in caption_speaker else 1
                caption_text = f"[Speaker {speaker_num}]: {caption_text}"

            if remove_punctuation:
                caption_text = "".join(
                    char if char not in string.punctuation or char == "'" else " "
                    for char in caption_text
                )
                caption_text = " ".join(caption_text.split())

            groups.append(
                {
                    "caption_start": caption_start,
                    "caption_end": caption_end,
                    "caption_text": caption_text,
                    "caption_speaker": caption_speaker,
                }
            )

            queued_words = []
            group_start = None
            group_speaker = None

    # --- Caption duration cap (fixes lingering captions from WhisperX end-timestamp overestimation) ---
    # To disable: set MAX_CAPTION_DURATION = 0.0 in config.py
    if MAX_CAPTION_DURATION > 0 and len(groups) > 1:
        for i in range(len(groups)):
            max_end = groups[i]["caption_start"] + MAX_CAPTION_DURATION
            if i + 1 < len(groups):
                max_end = min(max_end, groups[i + 1]["caption_start"])
            min_end = groups[i]["caption_start"] + 0.5
            capped_end = min(groups[i]["caption_end"], max_end)
            groups[i]["caption_end"] = round(max(capped_end, min_end), 3)

    return groups
