"""Speaker-label cleanup for diarized word timestamps.

pyannote frequently splits one voice into extra clusters, leaves quiet words
unlabeled (``None``), and assigns the first/last word of a turn the neighboring
speaker's label. These helpers fix the word-level labels before captions are
grouped and colored, so a caption never takes the color of a 1-2 word mislabel,
an unassigned gap, or a tiny spillover cluster.

All functions mutate the ``speaker`` field of each word dict in place.
"""

import logging

import config

# A speaker is treated as a spillover cluster (and merged into neighboring
# turns) when it covers less than this share of all labeled words. Share is
# scale-invariant, so it stays safe on small per-clip word slices too.
_MERGE_MAX_SHARE = 0.02

# A run of at most this many words sandwiched between two runs of the same
# speaker is relabeled to match the surrounding speaker.
_BLIP_MAX_WORDS = 2

# Maximum temporal gap (seconds) to inherit a neighboring speaker for an
# unassigned (speaker=None) word when the flanking speakers differ.
_NONE_FILL_MAX_GAP = 2.0


def fixup_speaker_labels(timestamps):
    """Clean up word-level speaker labels in place and return the list.

    Idempotent: safe to run on freshly diarized words and cached transcriptions
    repeatedly.
    """
    if not any(w.get('speaker') for w in timestamps):
        return timestamps
    _merge_tiny_clusters(timestamps)
    _fill_missing_speakers(timestamps)
    _smooth_blips(timestamps)
    _smooth_boundary_bleed(timestamps)
    if getattr(config, 'NORMALIZE_SPEAKER_IDS', True):
        _normalize_speaker_ids(timestamps)
    return timestamps


def _merge_tiny_clusters(timestamps):
    counts = {}
    for w in timestamps:
        spk = w.get('speaker')
        if spk:
            counts[spk] = counts.get(spk, 0) + 1
    if len(counts) < 2:
        return

    total = sum(counts.values())
    tiny = {s for s, c in counts.items() if c / total < _MERGE_MAX_SHARE}
    if not tiny:
        return

    n = len(timestamps)
    prev_kept = [-1] * n
    next_kept = [-1] * n
    last = -1
    for i, w in enumerate(timestamps):
        prev_kept[i] = last
        spk = w.get('speaker')
        if spk and spk not in tiny:
            last = i
    last = -1
    for i in range(n - 1, -1, -1):
        next_kept[i] = last
        spk = timestamps[i].get('speaker')
        if spk and spk not in tiny:
            last = i

    def mid(i):
        t = timestamps[i]['timestamp']
        return (t[0] + t[1]) / 2

    merged = 0
    for i, w in enumerate(timestamps):
        if w.get('speaker') not in tiny:
            continue
        p, q = prev_kept[i], next_kept[i]
        if p == -1 and q == -1:
            continue
        if p == -1:
            w['speaker'] = timestamps[q]['speaker']
        elif q == -1:
            w['speaker'] = timestamps[p]['speaker']
        elif mid(q) - mid(i) >= mid(i) - mid(p):
            w['speaker'] = timestamps[p]['speaker']
        else:
            w['speaker'] = timestamps[q]['speaker']
        merged += 1

    logging.info(
        f"Speaker cleanup: merged {merged} word(s) from {len(tiny)} "
        f"tiny cluster(s) ({', '.join(sorted(tiny))}) into neighboring speakers"
    )


def _fill_missing_speakers(timestamps, max_gap: float = _NONE_FILL_MAX_GAP):
    """Assign speaker=None runs from neighboring labeled words (idempotent).

    Operates per contiguous None run so a phrase is never half-filled:
    - A None run sandwiched between the same speaker always inherits that speaker.
    - Otherwise, if the run's start is within ``max_gap`` of the left speaker
      and/or its end is within ``max_gap`` of the right speaker, each word in
      the run inherits the temporally nearest qualifying side.
    """
    n = len(timestamps)
    if not any(w.get('speaker') is None for w in timestamps):
        return

    def mid(idx):
        t = timestamps[idx]['timestamp']
        return (t[0] + t[1]) / 2

    filled = 0
    i = 0
    while i < n:
        if timestamps[i].get('speaker') is not None:
            i += 1
            continue
        j = i
        while j < n and timestamps[j].get('speaker') is None:
            j += 1

        p = i - 1 if i > 0 else -1
        q = j if j < n else -1
        left_spk = timestamps[p]['speaker'] if p != -1 else None
        right_spk = timestamps[q]['speaker'] if q != -1 else None

        if left_spk and left_spk == right_spk:
            for k in range(i, j):
                timestamps[k]['speaker'] = left_spk
            filled += j - i
        else:
            left_ok = left_spk is not None and (timestamps[i]['timestamp'][0] - timestamps[p]['timestamp'][1]) <= max_gap
            right_ok = right_spk is not None and (timestamps[q]['timestamp'][0] - timestamps[j - 1]['timestamp'][1]) <= max_gap
            if left_ok or right_ok:
                for k in range(i, j):
                    if left_ok and right_ok:
                        dp = abs(mid(k) - mid(p))
                        dq = abs(mid(q) - mid(k))
                        timestamps[k]['speaker'] = left_spk if dp <= dq else right_spk
                    elif left_ok:
                        timestamps[k]['speaker'] = left_spk
                    else:
                        timestamps[k]['speaker'] = right_spk
                filled += j - i
        i = j

    if filled:
        logging.info(f"Speaker cleanup: filled {filled} unlabeled word(s) from neighboring speakers")


def merge_duplicate_speakers(labels, embeddings, durations, threshold=0.75):
    """Return a {label: merged_label} map for clusters whose centroid
    embeddings are near-identical (same voice split into two labels).
    labels/emb/durations must be aligned; the larger-duration label wins."""
    import numpy as np
    if embeddings is None or len(labels) < 2 or len(embeddings) != len(labels):
        return {}
    E = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    norms[norms == 0] = 1
    sims = (E / norms) @ (E / norms).T

    parent = {s: s for s in labels}
    def find(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        # keep the label with more total speech
        if durations.get(ra, 0) >= durations.get(rb, 0):
            parent[rb] = ra
        else:
            parent[ra] = rb

    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if sims[i, j] >= threshold:
                union(labels[i], labels[j])
    return {s: find(s) for s in labels if find(s) != s}


def _smooth_blips(timestamps):
    n = len(timestamps)

    # Split into runs of identical labels and record each label's longest
    # run. A label that NEVER holds a sustained turn is bleed from a
    # neighboring turn; a label that does hold one is a real speaker whose
    # 1-word turns are genuine interjections and must be left alone.
    runs = []
    i = 0
    while i < n:
        label = timestamps[i].get('speaker')
        j = i
        while j < n and timestamps[j].get('speaker') == label:
            j += 1
        runs.append((i, j, label))
        i = j
    max_run = {}
    for i, j, label in runs:
        max_run[label] = max(max_run.get(label, 0), j - i)

    smoothed = 0
    for i, j, label in runs:
        run_len = j - i
        if label is None:
            if run_len > _BLIP_MAX_WORDS:
                continue
        elif run_len > _BLIP_MAX_WORDS or max_run[label] > _BLIP_MAX_WORDS:
            continue

        left = timestamps[i - 1].get('speaker') if i > 0 else None
        right = timestamps[j].get('speaker') if j < n else None
        if left and left == right:
            for k in range(i, j):
                timestamps[k]['speaker'] = left
            smoothed += run_len
        elif run_len == 1 and i == 0 and right:
            timestamps[i]['speaker'] = right
            smoothed += 1
        elif run_len == 1 and j == n and left:
            timestamps[i]['speaker'] = left
            smoothed += 1

    if smoothed:
        logging.info(f"Speaker cleanup: smoothed {smoothed} isolated word label(s)")


def _smooth_boundary_bleed(timestamps):
    """Fix single-word speaker bleed across clear sentence boundaries.

    Case 1 (trailing bleed): ``... A [word_B.] <pause> B ...`` where ``word_B.``
    closely continues A's sentence (<0.12s gap, prev word didn't end a sentence)
    and ends the sentence before a >=0.25s pause -> relabel to A.

    Case 2 (leading bleed): ``... A. <pause> [word_A] B ...`` where ``word_A``
    starts after a >=0.25s pause + sentence end and immediately flows into B
    (<0.12s gap, word_A doesn't end a sentence) -> relabel to B.
    """
    n = len(timestamps)
    if n < 3:
        return

    def ends_sent(w):
        return w.get('text', '').strip().endswith(('.', '?', '!'))

    fixed = 0
    for i in range(1, n - 1):
        prev_w, cur_w, next_w = timestamps[i - 1], timestamps[i], timestamps[i + 1]
        sp_prev, sp_cur, sp_next = prev_w.get('speaker'), cur_w.get('speaker'), next_w.get('speaker')
        if not (sp_prev and sp_cur and sp_next) or sp_prev == sp_next:
            continue

        gap_before = cur_w['timestamp'][0] - prev_w['timestamp'][1]
        gap_after = next_w['timestamp'][0] - cur_w['timestamp'][1]

        if (sp_cur == sp_next and gap_before < 0.12 and gap_after >= 0.25
                and ends_sent(cur_w) and not ends_sent(prev_w)):
            cur_w['speaker'] = sp_prev
            fixed += 1
        elif (sp_cur == sp_prev and gap_before >= 0.25 and gap_after < 0.12
                and ends_sent(prev_w) and not ends_sent(cur_w)):
            cur_w['speaker'] = sp_next
            fixed += 1

    if fixed:
        logging.info(f"Speaker cleanup: fixed {fixed} turn-boundary bleed word(s)")


def _normalize_speaker_ids(timestamps):
    """Renumber speakers to SPEAKER_00, SPEAKER_01, ... by descending word count.

    Ensures the primary speaker always gets SPEAKER_00 (Speaker 1 color in UI),
    the second most active gets SPEAKER_01, etc. Ties break by first appearance.
    """
    counts = {}
    first_seen = {}
    for idx, w in enumerate(timestamps):
        spk = w.get('speaker')
        if spk:
            counts[spk] = counts.get(spk, 0) + 1
            if spk not in first_seen:
                first_seen[spk] = idx
    if not counts:
        return

    ordered = sorted(counts.keys(), key=lambda s: (-counts[s], first_seen[s]))
    remap = {old: f'SPEAKER_{i:02d}' for i, old in enumerate(ordered)}
    if all(k == v for k, v in remap.items()):
        return

    for w in timestamps:
        spk = w.get('speaker')
        if spk in remap:
            w['speaker'] = remap[spk]
    logging.info(f"Speaker cleanup: normalized speaker IDs by speaking share: {remap}")
