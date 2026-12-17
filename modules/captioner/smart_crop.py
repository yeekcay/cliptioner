"""Smart crop: keep faces / the active speaker in frame when cropping to a narrower aspect ratio.

Frames are decoded by ffmpeg at a low rate and small size, faces are detected with
OpenCV's bundled Haar cascades, grouped into "people" by horizontal position, and the
active person is chosen from mouth movement (optionally guided by diarization speakers).
The result is a list of shots ``[(start_time, center_x), ...]`` with ``center_x`` in 0..1
of the source width; times are relative to the analysed range start.
"""

import bisect
import logging
import re
import subprocess
from typing import Dict, List, Optional, Tuple

import numpy as np

import config

ANALYSIS_WIDTH = 640
MAX_SAMPLES = 4000  # caps analysis cost on long videos by lowering the sample rate
CLUSTER_DISTANCE = 0.12  # max horizontal distance (fraction of width) to count as the same person
MIN_CLUSTER_SHARE = 0.30  # within a camera shot, faces seen in fewer samples than this are treated as false positives
SCENE_THRESHOLD = 12  # ffmpeg scdet threshold for real camera cut detection
MIN_SCENE_LENGTH = 0.5  # ignore cuts closer together than this (flashes, whip pans)
MIN_CROP_DELTA = 0.08  # deadzone (fraction of frame width): don't jump if face is already well-framed
MIN_SHOT_FALLBACK_HOLD = 1.0  # hold previous crop across brief (<1s) no-face shots instead of snapping to center
ACTIVITY_WINDOW = 1.0  # seconds either side used to smooth mouth activity (no-diarization mode)
MIN_FACE_NEIGHBORS = 8  # higher minNeighbors rejects weak/ghost Haar detections (false positives)
MIN_FACE_ACTIVITY = 2.5  # a "person" must show this much mouth-region motion at least once, else center crop
HOLD_SECONDS = 2.0  # a face is only followed within this many seconds of being detected (handles scene cuts)
MOUTH_ROI_SIZE = (32, 16)

Shot = Tuple[float, float]


def _load_cascades(cv2):
    base = cv2.data.haarcascades
    # OpenCV 5 moved the classifier into cv2.objdetect
    cc = getattr(cv2, 'CascadeClassifier', None) or cv2.objdetect.CascadeClassifier
    frontal = cc(base + 'haarcascade_frontalface_default.xml')
    profile = cc(base + 'haarcascade_profileface.xml')
    return frontal, profile


def _detect_faces(cv2, gray, frontal, profile) -> List[Tuple[int, int, int, int]]:
    """Detect faces; fall back to profile faces (both directions) when no frontal face is found."""
    height, width = gray.shape
    min_size = (max(20, height // 12),) * 2
    faces = [tuple(f) for f in frontal.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=MIN_FACE_NEIGHBORS, minSize=min_size)]
    if faces:
        return faces
    found = [tuple(f) for f in profile.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=MIN_FACE_NEIGHBORS, minSize=min_size)]
    flipped = cv2.flip(gray, 1)
    for x, y, w, h in profile.detectMultiScale(flipped, scaleFactor=1.1, minNeighbors=MIN_FACE_NEIGHBORS, minSize=min_size):
        found.append((width - x - w, y, w, h))
    return found


def _mouth_roi(cv2, gray, face) -> np.ndarray:
    x, y, w, h = face
    roi = gray[y + int(h * 0.6):y + h, x + int(w * 0.2):x + int(w * 0.8)]
    if roi.size == 0:
        return np.zeros(MOUTH_ROI_SIZE[::-1], dtype=np.float32)
    roi = cv2.resize(roi, MOUTH_ROI_SIZE).astype(np.float32)
    return roi - roi.mean()  # remove lighting changes, keep shape changes


def _iter_frames(ffmpeg: str, video_path: str, start: float, duration: float, fps: float, size: Tuple[int, int]):
    """Yield small grayscale frames decoded by ffmpeg at the given sample rate."""
    width, height = size
    cmd = [ffmpeg, '-v', 'error']
    if start:
        cmd += ['-ss', f'{start:.3f}']
    if duration:
        cmd += ['-t', f'{duration:.3f}']
    cmd += ['-i', video_path, '-an', '-vf', f'fps={fps:.4f},scale={width}:{height}',
            '-f', 'rawvideo', '-pix_fmt', 'gray', '-']
    frame_bytes = width * height
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            stdin=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(height, width)
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def _speaker_timeline(words: List[Dict], times: List[float]) -> List[Optional[str]]:
    """Speaker talking at each sample time (holds the last speaker for up to 1s after a word)."""
    spans = []
    for w in words or []:
        speaker = w.get('speaker')
        if speaker and 'timestamp' in w:
            spans.append((w['timestamp'][0], w['timestamp'][1], speaker))
    if not spans:
        return [None] * len(times)
    spans.sort()
    result, j, current, current_end = [], 0, None, -1.0
    for t in times:
        while j < len(spans) and spans[j][0] <= t:
            current, current_end = spans[j][2], spans[j][1]
            j += 1
        result.append(current if current is not None and t <= current_end + 1.0 else None)
    return result


def _detect_scene_cuts(ffmpeg: str, video_path: str, start: float, duration: float) -> List[float]:
    """Camera cut times (relative to start) using ffmpeg's scdet filter on a tiny copy of the video."""
    cmd = [ffmpeg, '-hide_banner', '-nostats']
    if start:
        cmd += ['-ss', f'{start:.3f}']
    if duration:
        cmd += ['-t', f'{duration:.3f}']
    cmd += ['-i', video_path, '-an', '-vf', f'scale=160:-2,scdet=threshold={SCENE_THRESHOLD}', '-f', 'null', '-']
    try:
        result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                text=True, encoding='utf-8', errors='replace',
                                stdin=subprocess.DEVNULL,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except Exception as e:
        logging.warning(f'Smart crop: scene detection failed ({e}); treating video as one scene')
        return []
    cuts: List[float] = []
    for value in sorted(float(v) for v in re.findall(r'lavfi\.scd\.time:\s*([\d.]+)', result.stderr)):
        if value > 0 and (not cuts or value - cuts[-1] >= MIN_SCENE_LENGTH):
            cuts.append(value)
    return cuts


def _merge_short_shots(shots: List[Tuple[float, object]], min_shot: float, end: float) -> List[Tuple[float, object]]:
    """Absorb shots shorter than min_shot into their predecessor and merge equal neighbours.

    The first shot keeps its start time; if it is too short it takes the label of the next shot.
    """
    if not shots:
        return []
    start = shots[0][0]
    merged: List[Tuple[float, object]] = []
    for i, (t, label) in enumerate(shots):
        shot_end = shots[i + 1][0] if i + 1 < len(shots) else end
        if merged and (shot_end - t < min_shot or merged[-1][1] == label):
            continue
        merged.append((t, label))
    if len(merged) > 1 and merged[1][0] - merged[0][0] < min_shot:
        merged = [(start, merged[1][1])] + merged[2:]
    deduped: List[Tuple[float, object]] = []
    for t, label in merged:
        if not deduped or deduped[-1][1] != label:
            deduped.append((t, label))
    return deduped


def _scene_targets(detections: List[List[Tuple[float, int, np.ndarray]]], speakers: List[Optional[str]],
                   fps: float) -> Tuple[List[int], Dict[int, float]]:
    """Choose which face to follow at each sample of one camera shot.

    Returns (per-sample person id or -1 for "no face / center", person id -> center x).
    """
    m = len(detections)
    # Group detections into people by horizontal position (positions are stable within a shot)
    centers: List[float] = []
    observations: List[List[float]] = []
    per_sample: List[Dict[int, Tuple[float, np.ndarray, int]]] = []
    for faces in detections:
        frame: Dict[int, Tuple[float, np.ndarray, int]] = {}
        for cx, w, roi in faces:
            nearest = min(range(len(centers)), key=lambda k: abs(centers[k] - cx), default=None)
            if nearest is None or abs(centers[nearest] - cx) > CLUSTER_DISTANCE:
                centers.append(cx)
                observations.append([])
                nearest = len(centers) - 1
            observations[nearest].append(cx)
            centers[nearest] = float(np.mean(observations[nearest][-50:]))
            if nearest not in frame or w > frame[nearest][2]:
                frame[nearest] = (cx, roi, w)
        per_sample.append(frame)

    min_count = max(2, int(np.ceil(m * MIN_CLUSTER_SHARE)))
    people = [k for k, obs in enumerate(observations) if len(obs) >= min_count]
    if not people:
        return [-1] * m, {}
    person_center = {k: float(np.median(observations[k])) for k in people}

    presence = np.array([[k in s for k in people] for s in per_sample], dtype=np.float32)
    activity = np.zeros((m, len(people)), dtype=np.float32)
    for i in range(1, m):
        for j, k in enumerate(people):
            if k in per_sample[i] and k in per_sample[i - 1]:
                activity[i, j] = float(np.mean(np.abs(per_sample[i][k][1] - per_sample[i - 1][k][1])))

    # Drop candidates that never move their "mouth": persistent false
    # positives (objects) show near-zero activity while a real speaker's
    # mouth moves at least once per shot.
    strong = [j for j in range(len(people)) if activity[:, j].max() >= MIN_FACE_ACTIVITY]
    if not strong:
        return [-1] * m, {}
    people = [people[j] for j in strong]
    presence, activity = presence[:, strong], activity[:, strong]
    person_center = {k: person_center[k] for k in people}
    if len(people) == 1:
        return [people[0]] * m, person_center

    current = int(np.argmax(presence.sum(axis=0)))
    targets: List[int] = []
    if any(speakers):
        # Map each diarized speaker to the face that moves its mouth most while they talk
        speaker_map: Dict[str, int] = {}
        for spk in set(s for s in speakers if s):
            mask = np.array([s == spk for s in speakers])
            scores = activity[mask].sum(axis=0)
            if scores.max() > 0:
                speaker_map[spk] = int(np.argmax(scores))
        first = next((speaker_map[s] for s in speakers if s in speaker_map), None)
        current = first if first is not None else current
        for spk in speakers:
            if spk in speaker_map:
                current = speaker_map[spk]
            targets.append(current)
    else:
        # No diarization: follow the face with the most mouth movement in a sliding window
        half = max(1, int(round(ACTIVITY_WINDOW * fps)))
        cumsum = np.vstack([np.zeros((1, len(people)), dtype=np.float32), np.cumsum(activity, axis=0)])
        for i in range(m):
            window = cumsum[min(m, i + half + 1)] - cumsum[max(0, i - half)]
            best = int(np.argmax(window))
            if window[best] > 0 and window[best] >= 1.2 * window[current]:
                current = best
            targets.append(current)

    # Only follow a face near the times it was actually seen
    hold = max(1, int(round(HOLD_SECONDS * fps)))
    present_cum = np.vstack([np.zeros((1, len(people)), dtype=np.float32), np.cumsum(presence, axis=0)])
    result: List[int] = []
    for i, j in enumerate(targets):
        near = present_cum[min(m, i + hold + 1)] - present_cum[max(0, i - hold)]
        if near[j] <= 0:
            j = int(np.argmax(near)) if near.max() > 0 else -1
        result.append(people[j] if j >= 0 else -1)
    return result, person_center


def plan_shots(
    video_path: str,
    ffmpeg: str,
    src_size: Tuple[int, int],
    start: float = 0.0,
    duration: float = None,
    words: List[Dict] = None,
) -> Optional[List[Shot]]:
    """Analyse a video range and return crop shots, or None if no faces were found.

    The range is split at camera cuts; each camera shot is analysed on its own (people are
    grouped by position within the shot) and crop changes always land exactly on a cut.

    Args:
        video_path: Source video.
        ffmpeg: ffmpeg executable path.
        src_size: (width, height) of the source video.
        start: Range start in seconds (source time).
        duration: Range duration in seconds (None = to the end). Must be known for long-video rate capping.
        words: Word-level transcription with times relative to ``start`` (may carry 'speaker').
    """
    import cv2

    src_w, src_h = src_size
    if not src_w or not src_h:
        return None
    width = min(ANALYSIS_WIDTH, src_w)
    height = max(2, int(round(src_h * width / src_w / 2)) * 2)

    fps = float(config.SMART_CROP_SAMPLE_FPS)
    if duration and duration * fps > MAX_SAMPLES:
        fps = MAX_SAMPLES / duration

    # Run frame-accurate ffmpeg scdet in parallel with frame decoding + face detection
    # so we get exact camera cuts (immune to handheld/close-up motion) at ~0 extra wall time.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as cut_pool:
        cuts_future = cut_pool.submit(_detect_scene_cuts, ffmpeg, video_path, start, duration)

        frontal, profile = _load_cascades(cv2)
        detections: List[List[Tuple[float, int, np.ndarray]]] = []
        for gray in _iter_frames(ffmpeg, video_path, start, duration, fps, (width, height)):
            faces = []
            for face in _detect_faces(cv2, gray, frontal, profile):
                x, _, w, _ = face
                faces.append(((x + w / 2) / width, w, _mouth_roi(cv2, gray, face)))
            detections.append(faces)

        cuts = cuts_future.result()

    n = len(detections)
    if n == 0 or not any(detections):
        logging.info('Smart crop: no faces found, using center crop')
        return None

    times = [i / fps for i in range(n)]
    total = duration or n / fps
    speakers = _speaker_timeline(words, times)

    # Assign samples to camera shots
    boundaries = [0.0] + cuts
    scene_of = [bisect.bisect_right(boundaries, t) - 1 for t in times]

    labeled: List[Tuple[float, object]] = []  # (time, (scene, person)) with person -1 = center
    centers: Dict[Tuple[int, int], float] = {}
    scenes_with_faces = 0
    for scene in sorted(set(scene_of)):
        idx = [i for i, s in enumerate(scene_of) if s == scene]
        targets, person_center = _scene_targets([detections[i] for i in idx], [speakers[i] for i in idx], fps)
        scenes_with_faces += bool(person_center)
        for person, cx in person_center.items():
            centers[(scene, person)] = cx
        scene_start = boundaries[scene]
        scene_end = boundaries[scene + 1] if scene + 1 < len(boundaries) else total
        scene_shots = [(scene_start if k == 0 else times[i], (scene, targets[k]))
                       for k, i in enumerate(idx) if k == 0 or targets[k] != targets[k - 1]]
        labeled.extend(_merge_short_shots(scene_shots, float(config.SMART_CROP_MIN_SHOT), scene_end))

    def center_of(label) -> float:
        return centers.get(label, 0.5)

    # Collapse consecutive shots with small shifts (deadzone) and hold previous
    # framing across brief no-face blips so close-ups stay rock-steady.
    shots: List[Shot] = []
    for idx_l, (t, label) in enumerate(labeled):
        next_t = labeled[idx_l + 1][0] if idx_l + 1 < len(labeled) else total
        seg_dur = next_t - t
        has_face = label in centers
        if not has_face and shots and seg_dur < MIN_SHOT_FALLBACK_HOLD:
            continue  # brief face-loss blip (e.g. head turn) — keep current framing
        cx = center_of(label)
        if not shots:
            shots.append((0.0, cx))
        elif abs(shots[-1][1] - cx) >= MIN_CROP_DELTA:
            shots.append((t, cx))

    # Avoid ultra-brief jarring cuts between positions
    shots = _merge_short_shots(shots, MIN_SCENE_LENGTH, total)

    min_shot = float(config.SMART_CROP_MIN_SHOT)
    while len(shots) > config.SMART_CROP_MAX_SHOTS:
        min_shot *= 1.5
        shots = _merge_short_shots(shots, min_shot, total)

    if scenes_with_faces == 0:
        logging.info('Smart crop: faces too sparse to follow, using center crop')
        return None
    logging.info(f'Smart crop: {len(cuts) + 1} camera shot(s), faces in {scenes_with_faces}, '
                 f'{len(shots)} crop position(s), diarization {"used" if any(speakers) else "not available"}')
    return shots


def shots_to_crop_x(shots: List[Shot]) -> str:
    """Build an ffmpeg crop ``x`` expression that follows the shots (``t`` = seconds from range start).

    Uses a flat step sum ``c0 + sum(dc_k * gte(t, t_k))`` instead of nested if() calls,
    because ffmpeg's expression parser fails beyond ~60-100 nesting levels.
    """
    terms = [f'{shots[0][1]:.4f}']
    for (_, prev), (t, cur) in zip(shots, shots[1:]):
        if abs(cur - prev) > 1e-4:
            terms.append(f'{cur - prev:+.4f}*gte(t,{t:.3f})')
    return f"clip(({''.join(terms)})*iw-ow/2,0,iw-ow)"


def constant_crop_x(center: float) -> str:
    return f'clip({center:.4f}*iw-ow/2,0,iw-ow)'
