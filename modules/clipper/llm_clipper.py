"""
LLM-powered clip extraction module
Uses Ollama to analyze video transcripts and extract interesting clips
"""

import os
import subprocess
import logging
import json
import re
from typing import List, Dict, Tuple
from moviepy import VideoFileClip, concatenate_videoclips

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    logging.warning("Ollama not available. Install with: pip install ollama")


def _get_ffmpeg_exe():
    import shutil
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    return 'ffmpeg'


def _get_ffprobe_exe():
    import shutil
    import os
    ffmpeg = _get_ffmpeg_exe()
    ffprobe = os.path.join(os.path.dirname(ffmpeg), 'ffprobe')
    if not ffprobe.endswith('.exe') and os.name == 'nt':
        ffprobe += '.exe'
    if os.path.exists(ffprobe):
        return ffprobe
    return shutil.which('ffprobe') or 'ffprobe'


def _get_video_duration(video_path, transcription=None):
    """Get video duration from transcription or ffprobe fallback."""
    if transcription:
        if transcription and 'timestamp' in transcription[0]:
            return max(word['timestamp'][1] for word in transcription)
        elif transcription and 'end' in transcription[0]:
            return max(seg.get('end', 0) for seg in transcription)
    try:
        ffprobe = _get_ffprobe_exe()
        import subprocess
        result = subprocess.run(
            [ffprobe, '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=noprint_wrappers=1:nokey=1', video_path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False
        )
        return float(result.stdout.strip())
    except Exception as e:
        logging.warning(f"Could not determine video duration: {e}")
        return None


def _extract_clip_ffmpeg(video_path, start, end, output_path, target_width=None, target_height=None):
    """Extract a clip using ffmpeg without loading the whole video into memory."""
    ffmpeg = _get_ffmpeg_exe()
    # Use -ss after -i for accurate seeking (frame-accurate, not keyframe-only)
    duration = end - start
    cmd = [ffmpeg, '-y', '-i', video_path, '-ss', str(start), '-t', str(duration)]
    
    # Detect best available encoder
    encoder = 'libx264'
    try:
        result = subprocess.run([ffmpeg, '-encoders'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if 'h264_nvenc' in result.stdout:
            encoder = 'h264_nvenc'
    except Exception:
        pass
    
    if target_width and target_height:
        cmd.extend(['-vf', f'scale={target_width}:{target_height}'])
    
    if encoder == 'h264_nvenc':
        cmd.extend(['-c:v', 'h264_nvenc', '-preset', 'p4', '-tune', 'hq', '-rc', 'vbr', '-cq', '20', '-b:v', '0'])
    else:
        cmd.extend(['-c:v', 'libx264', '-preset', 'fast'])
    
    cmd.extend(['-c:a', 'aac', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', output_path])
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return output_path


class LLMClipExtractor:
    """Extract video clips using LLM analysis of transcripts"""
    
    def __init__(self, 
                 model: str = "llama3.1:8b",
                 max_clips: int = 10,
                 min_clip_duration: float = 10.0,
                 max_clip_duration: float = 180.0,
                 use_openrouter: bool = False,
                 openrouter_key: str = None,
                 openrouter_model: str = None):
        """
        Initialize the LLM clip extractor.
        
        Args:
            model: Ollama model to use (default: llama3.1:8b)
            max_clips: Maximum number of clips to extract
            min_clip_duration: Minimum clip duration in seconds
            max_clip_duration: Maximum clip duration in seconds
            use_openrouter: Use OpenRouter API instead of Ollama
            openrouter_key: OpenRouter API key
            openrouter_model: OpenRouter model name
        """
        self.model = model
        self.max_clips = max_clips
        self.min_clip_duration = min_clip_duration
        self.max_clip_duration = max_clip_duration
        self.use_openrouter = use_openrouter
        self.openrouter_key = openrouter_key
        self.openrouter_model = openrouter_model or "nousresearch/hermes-3-llama-3.1-405b:free"
        
        if use_openrouter:
            # Validate OpenRouter setup
            if not openrouter_key:
                raise ValueError("OpenRouter API key required. Set OPENROUTER_API_KEY env var or use --openrouter-key")
            try:
                from openai import OpenAI
                logging.info(f"✅ Using OpenRouter API with model: {self.openrouter_model}")
            except ImportError:
                raise ImportError("OpenAI package required for OpenRouter. Install with: pip install openai")
        else:
            # Validate Ollama setup
            if not OLLAMA_AVAILABLE:
                raise ImportError("Ollama is required. Install with: pip install ollama")
            
            # Test Ollama connection
            try:
                ollama.list()
                logging.info(f"✅ Connected to Ollama, using model: {model}")
            except Exception as e:
                logging.error(f"❌ Failed to connect to Ollama: {e}")
                logging.error("Make sure Ollama is running: ollama serve")
                raise
    
    def format_transcript_for_llm(self, transcription: List[Dict]) -> str:
        """
        Convert WhisperX transcription to readable format for LLM.
        
        Args:
            transcription: List of word/segment dictionaries from WhisperX
            
        Returns:
            Formatted transcript string with timestamps
        """
        # Check if we have word-level or segment-level data
        if transcription and 'timestamp' in transcription[0]:
            # Word-level format (from captioner)
            formatted = []
            current_time = 0
            current_text = []
            
            for word_info in transcription:
                start, end = word_info['timestamp']
                text = word_info['text']
                
                # Group words into ~5 second segments for readability
                if start - current_time > 5 or len(current_text) > 20:
                    if current_text:
                        formatted.append(f"[{self._format_time(current_time)}] {' '.join(current_text)}")
                    current_time = start
                    current_text = [text]
                else:
                    current_text.append(text)
            
            # Add remaining text
            if current_text:
                formatted.append(f"[{self._format_time(current_time)}] {' '.join(current_text)}")
            
            return "\n".join(formatted)
        
        elif transcription and 'start' in transcription[0]:
            # Segment-level format (from Fast Mode)
            formatted = []
            for segment in transcription:
                start = segment['start']
                text = segment['text']
                formatted.append(f"[{self._format_time(start)}] {text}")
            return "\n".join(formatted)
        
        else:
            logging.error("Unknown transcription format")
            return ""
    
    def _format_time(self, seconds: float) -> str:
        """Convert seconds to MM:SS format"""
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins:02d}:{secs:02d}"
    
    def analyze_transcript(self, transcript: str, custom_prompt: str = None, avoid_clips: List[Dict] = None) -> List[Dict]:
        """
        Use LLM to analyze transcript and identify interesting clips.
        
        Args:
            transcript: Formatted transcript string
            custom_prompt: Optional custom instructions for the LLM
            avoid_clips: Optional list of previously found clips to avoid (with start, end, title)
            
        Returns:
            List of clip dictionaries with start, end, and description
        """
        # Improved prompt for complete conversations
        system_prompt = """You are a video clip extractor. Your job is to find COMPLETE conversations with natural beginnings and endings.

REQUIRED FORMAT:
[
  {
    "start": "MM:SS",
    "end": "MM:SS",
    "description": "what happens",
    "title": "Short Title",
    "rating": 8
  }
]

CRITICAL RULES:
- Find COMPLETE conversations/stories from start to finish
- Start when a topic/story BEGINS
- End when the topic/story CONCLUDES
- NEVER cut mid-sentence or mid-conversation
- Look for natural topic changes

SIGNAL PHRASES that indicate topic changes:
- "So anyway..." / "Moving on..."
- "Let me tell you about..." / "That reminds me..."
- "Alright, next..." / "Speaking of..."
- Long pauses or subject changes

GOOD EXAMPLE:
{
  "start": "05:15",  // Topic starts: "So let me tell you about this trick..."
  "end": "08:30",    // Topic ends: "...and that's how I landed it!"
  "description": "Complete story about landing a difficult trick",
  "title": "Epic Trick Story",
  "rating": 9
}

BAD EXAMPLE (Don't do this!):
{
  "start": "05:15",
  "end": "07:00",  // ❌ Cuts mid-story before conclusion!
  "description": "Incomplete story",
  "rating": 5
}"""

        user_prompt = f"""Extract {self.max_clips} COMPLETE conversations from this transcript.

{f"Focus on: {custom_prompt}" if custom_prompt else "Focus on: complete stories, funny moments, or engaging conversations"}
"""
        if avoid_clips:
            avoid_lines = []
            for ac in avoid_clips:
                avoid_lines.append(f"- {self._format_time(ac['start'])}-{self._format_time(ac['end'])} ({ac.get('title', 'untitled')})")
            user_prompt += f"""
**IMPORTANT: The following clips have already been extracted from this video. DO NOT suggest the same or overlapping clips. Find DIFFERENT moments:**
{chr(10).join(avoid_lines)}
"""
        user_prompt += f"""
**REMEMBER:**
- Include the FULL conversation from beginning to end
- Don't cut mid-sentence
- Look for natural topic boundaries
- Prefer longer complete segments over short fragments

Transcript:
{transcript}

Return ONLY a JSON array with complete conversations:
[
  {{
    "start": "MM:SS",
    "end": "MM:SS", 
    "description": "complete conversation about...",
    "title": "Short Title",
    "rating": 7
  }}
]

NO explanations, NO markdown, JUST the JSON array."""


        try:
            if self.use_openrouter:
                # Use OpenRouter API
                logging.info(f"Analyzing transcript with OpenRouter ({self.openrouter_model})...")
                from openai import OpenAI
                
                client = OpenAI(
                    api_key=self.openrouter_key,
                    base_url="https://openrouter.ai/api/v1",
                    default_headers={
                        "HTTP-Referer": "https://github.com/yourusername/cliptioner",
                        "X-Title": "Cliptioner"
                    }
                )
                
                # For free models, combine system and user content
                is_free_model = ":free" in self.openrouter_model
                if is_free_model:
                    combined_content = f"{system_prompt}\n\n{user_prompt}"
                    messages = [{'role': 'user', 'content': combined_content}]
                else:
                    messages = [
                        {'role': 'system', 'content': system_prompt},
                        {'role': 'user', 'content': user_prompt}
                    ]
                
                response = client.chat.completions.create(
                    model=self.openrouter_model,
                    messages=messages
                )
                content = response.choices[0].message.content
            else:
                # Use Ollama
                logging.info(f"Analyzing transcript with {self.model}...")
                response = ollama.chat(
                    model=self.model,
                    messages=[
                        {'role': 'system', 'content': system_prompt},
                        {'role': 'user', 'content': user_prompt}
                    ]
                )
                content = response['message']['content']
            
            logging.info(f"LLM Response received ({len(content)} chars)")
            logging.info(f"LLM Response: {content[:500]}...")  # Show first 500 chars
            
            # Extract JSON from response
            clips = self._parse_llm_response(content)
            
            logging.info(f"✅ LLM identified {len(clips)} potential clips")
            return clips
            
        except Exception as e:
            logging.error(f"LLM analysis failed: {e}")
            return []
    
    def _parse_llm_response(self, response: str) -> List[Dict]:
        """Parse LLM response and extract clip information"""
        try:
            # Remove DeepSeek R1 thinking blocks if present
            response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL)
            # Remove JS-style comments (// and /* */) that some LLMs add inside JSON
            response = re.sub(r'/\*.*?\*/', '', response, flags=re.DOTALL)  # /* block comments */
            response = re.sub(r'(?<!:)//.*?(?=\n|$)', '', response)  # // line comments (not URLs after colons)
            # Remove markdown code blocks if present
            response = response.strip()
            if response.startswith('```'):
                # Remove opening ```json or ```
                response = re.sub(r'^```(?:json)?\s*', '', response)
                # Remove closing ```
                response = re.sub(r'```\s*$', '', response)
            
            # Try to find JSON array in the response
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                clips_data = json.loads(json_match.group())
            else:
                # Try parsing the whole response as JSON
                clips_data = json.loads(response)
            
            logging.info(f"LLM returned {len(clips_data)} clips")
            logging.debug(f"Clips data: {clips_data}")
            
            # Convert MM:SS to seconds
            clips = []
            for idx, clip in enumerate(clips_data):
                try:
                    logging.debug(f"Processing clip {idx+1}: {clip}")
                    
                    # Check if clip has required keys
                    if 'start' not in clip or 'end' not in clip:
                        logging.warning(f"Skipping clip {idx+1}: missing 'start' or 'end' key. Keys: {clip.keys()}")
                        continue
                    
                    start_seconds = self._parse_time(clip['start'])
                    end_seconds = self._parse_time(clip['end'])
                    
                    # Validate duration
                    duration = end_seconds - start_seconds
                    if duration < self.min_clip_duration:
                        logging.warning(f"Skipping clip (too short): {duration:.1f}s")
                        continue
                    if duration > self.max_clip_duration:
                        logging.warning(f"Trimming clip (too long): {duration:.1f}s -> {self.max_clip_duration}s")
                        end_seconds = start_seconds + self.max_clip_duration
                    
                    clips.append({
                        'start': start_seconds,
                        'end': end_seconds,
                        'description': clip.get('description', ''),
                        'title': clip.get('title', f'Clip {len(clips)+1}'),
                        'rating': clip.get('rating', 5)  # Default rating of 5 if not provided
                    })
                except Exception as e:
                    logging.warning(f"Failed to parse clip: {e}")
                    continue
            
            return clips[:self.max_clips]
            
        except json.JSONDecodeError as e:
            logging.error(f"Failed to parse LLM response as JSON: {e}")
            logging.debug(f"Response was: {response}")
            return []
    
    def _parse_time(self, time_value) -> float:
        """Convert MM:SS string or integer (seconds/milliseconds) to seconds"""
        # Handle integer timestamps (seconds or milliseconds)
        if isinstance(time_value, (int, float)):
            # If value is very large, assume it's milliseconds
            if time_value > 10000:
                return time_value / 1000.0
            else:
                return float(time_value)
        
        # Handle string timestamps (MM:SS or HH:MM:SS)
        if isinstance(time_value, str):
            parts = time_value.split(':')
            if len(parts) == 2:  # MM:SS
                return int(parts[0]) * 60 + int(parts[1])
            elif len(parts) == 3:  # HH:MM:SS
                return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
            else:
                raise ValueError(f"Invalid time format: {time_value}")
        
        raise ValueError(f"Unsupported time type: {type(time_value)}")
    
    def _snap_to_segment_boundary(self, clips: List[Dict], transcription: List[Dict],
                                   max_duration: float, min_duration: float,
                                   skip_first_seconds: float = 0) -> List[Dict]:
        """Snap clip start/end times to nearest transcription segment boundaries.
        
        For each clip, adjusts start to the nearest segment start and end to the
        nearest segment end, ensuring clips begin and end at natural breaks.
        Respects max_duration and min_duration constraints.
        """
        if not transcription or not clips:
            return clips
        
        # Collect all segment start and end times from transcription
        seg_starts = []
        seg_ends = []
        for seg in transcription:
            if 'timestamp' in seg:
                s, e = seg['timestamp']
                seg_starts.append(s)
                seg_ends.append(e)
            elif 'start' in seg:
                s = seg.get('start', 0)
                e = seg.get('end', s)
                seg_starts.append(s)
                seg_ends.append(e)
        
        seg_starts.sort()
        seg_ends.sort()
        
        if not seg_starts or not seg_ends:
            return clips
        
        import bisect
        
        snapped_clips = []
        for clip in clips:
            orig_start = clip['start']
            orig_end = clip['end']
            
            # Snap start to nearest segment start (within 5s tolerance)
            idx = bisect.bisect_left(seg_starts, orig_start)
            candidates = []
            if idx < len(seg_starts):
                candidates.append(seg_starts[idx])
            if idx > 0:
                candidates.append(seg_starts[idx - 1])
            
            new_start = orig_start
            best_dist = 5.0  # max snap distance for start
            for c in candidates:
                dist = abs(c - orig_start)
                if dist < best_dist:
                    # Don't snap before skip_first_seconds
                    if c < skip_first_seconds:
                        continue
                    best_dist = dist
                    new_start = c
            
            # Snap end to nearest segment end (within 5s tolerance)
            idx = bisect.bisect_left(seg_ends, orig_end)
            candidates = []
            if idx < len(seg_ends):
                candidates.append(seg_ends[idx])
            if idx > 0:
                candidates.append(seg_ends[idx - 1])
            
            new_end = orig_end
            best_dist = 5.0  # max snap distance for end
            for c in candidates:
                dist = abs(c - orig_end)
                if dist < best_dist:
                    # Don't exceed max_duration from new_start
                    if c - new_start > max_duration:
                        continue
                    # Don't go below min_duration
                    if c - new_start < min_duration:
                        continue
                    best_dist = dist
                    new_end = c
            
            # If we couldn't snap end without exceeding max_duration, try snapping backward
            if new_end == orig_end and new_end - new_start > max_duration:
                # Find the latest segment end that fits within max_duration
                max_allowed_end = new_start + max_duration
                idx = bisect.bisect_right(seg_ends, max_allowed_end)
                if idx > 0:
                    candidate = seg_ends[idx - 1]
                    if candidate - new_start >= min_duration:
                        new_end = candidate
            
            # Ensure we still respect max_duration as a hard cap
            if new_end - new_start > max_duration:
                new_end = new_start + max_duration
            
            # Ensure we respect min_duration
            if new_end - new_start < min_duration:
                # Revert to original if snapping made it too short
                new_start = orig_start
                new_end = orig_end
                # Still apply hard max cap
                if new_end - new_start > max_duration:
                    new_end = new_start + max_duration
            
            if new_start != orig_start or new_end != orig_end:
                logging.debug(f"Snapped clip '{clip.get('title', '')}': "
                              f"{orig_start:.1f}-{orig_end:.1f} -> {new_start:.1f}-{new_end:.1f}")
            
            clip['start'] = new_start
            clip['end'] = new_end
            snapped_clips.append(clip)
        
        return snapped_clips
    
    def _get_clip_history_path(self, video_path: str, separate_files: bool = True) -> str:
        """Get the clip history file path for a given video. Separate history for concatenated vs separate clips."""
        try:
            import config as _cfg
            trans_dir = _cfg.TRANSCRIPTIONS_DIR
        except ImportError:
            trans_dir = 'TRANSCRIPTIONS'
        os.makedirs(trans_dir, exist_ok=True)
        video_basename = os.path.splitext(os.path.basename(video_path))[0]
        suffix = '_clip_history' if separate_files else '_clip_history_concat'
        return os.path.join(trans_dir, f"{video_basename}{suffix}.json")
    
    def _load_clip_history(self, video_path: str, separate_files: bool = True) -> List[Dict]:
        """Load previously extracted clips for this video."""
        history_path = self._get_clip_history_path(video_path, separate_files)
        if not os.path.exists(history_path):
            return []
        try:
            with open(history_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logging.warning(f"Failed to load clip history: {e}")
            return []
    
    def _save_clip_history(self, video_path: str, clips: List[Dict], separate_files: bool = True):
        """Append extracted clips to the history for this video."""
        history = self._load_clip_history(video_path, separate_files)
        for clip in clips:
            history.append({
                'start': clip.get('start', 0),
                'end': clip.get('end', 0),
                'title': clip.get('title', ''),
            })
        history_path = self._get_clip_history_path(video_path, separate_files)
        try:
            with open(history_path, 'w', encoding='utf-8') as f:
                json.dump(history, f, indent=2, ensure_ascii=False)
            logging.info(f"Saved {len(clips)} clips to history ({len(history)} total) at {history_path}")
        except Exception as e:
            logging.warning(f"Failed to save clip history: {e}")
    
    def extract_clips(self,
                     video_path: str,
                     transcription: List[Dict],
                     output_dir: str = "EXTRACTED_CLIPS",
                     custom_prompt: str = None,
                     add_captions: bool = False,
                     target_width: int = None,
                     target_height: int = None,
                     concatenate: bool = False,
                     sort_by_rating: bool = False,
                     separate_files: bool = False,
                     skip_first_seconds: float = 30.0,
                     plan_only: bool = False,
                     avoid_previous_clips: bool = False,
                     eliminate_previous_clips: bool = False) -> List:
        """
        Extract clips from video based on LLM analysis with chunking.
        
        Args:
            video_path: Path to source video
            transcription: WhisperX transcription data
            output_dir: Output directory for clips
            custom_prompt: Custom instructions for LLM
            add_captions: Whether to add captions (handled by caller)
            target_width: Target width for clips
            target_height: Target height for clips
            concatenate: Whether to concatenate all clips into one video
            sort_by_rating: If True, sort clips by LLM rating (best first). If False, sort chronologically.
            separate_files: If True, save each clip as a separate file. If False, concatenate into one video.
            skip_first_seconds: Filter out clips starting before this many seconds (only for videos > 60s).
            avoid_previous_clips: If True, load clip history and tell LLM to avoid previously found clips.
            
        Returns:
            List of output file paths
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Load clip history for this video if avoid_previous_clips or eliminate_previous_clips is enabled
        previous_clips = []
        if avoid_previous_clips or eliminate_previous_clips:
            previous_clips = self._load_clip_history(video_path, separate_files)
            if previous_clips:
                logging.info(f"Loaded {len(previous_clips)} previously found clips to avoid")
            else:
                logging.info("No previous clip history found for this video")
        
        # Format full transcript
        formatted_transcript = self.format_transcript_for_llm(transcription)
        
        # Calculate video duration from transcription (or fallback to ffprobe)
        video_duration = _get_video_duration(video_path, transcription)
        if video_duration is None:
            logging.error("Could not determine video duration")
            return []
        
        logging.info(f"Video duration: {video_duration:.1f}s ({video_duration/60:.1f} min)")
        
        # Chunk the transcript (15-minute chunks)
        chunk_duration = 15 * 60  # 15 minutes in seconds
        num_chunks = int(video_duration / chunk_duration) + 1
        
        logging.info(f"Splitting transcript into {num_chunks} chunks of ~{chunk_duration/60:.0f} minutes each")
        
        # Split transcript into chunks
        chunks = []
        for i in range(num_chunks):
            chunk_start = i * chunk_duration
            chunk_end = min((i + 1) * chunk_duration, video_duration)
            
            # Extract segments for this chunk
            chunk_segments = []
            for segment in transcription:
                # Handle word-level format (timestamp tuple)
                if 'timestamp' in segment:
                    seg_start, _ = segment['timestamp']
                # Handle segment-level format (start/end keys)
                else:
                    seg_start = segment.get('start', 0)
                
                if chunk_start <= seg_start < chunk_end:
                    chunk_segments.append(segment)
            
            if chunk_segments:
                chunk_transcript = self.format_transcript_for_llm(chunk_segments)
                chunks.append({
                    'start': chunk_start,
                    'end': chunk_end,
                    'transcript': chunk_transcript,
                    'index': i
                })
                logging.info(f"Chunk {i+1}: {chunk_start/60:.1f}-{chunk_end/60:.1f} min ({len(chunk_segments)} segments)")
        
        # Analyze each chunk with LLM
        all_clips = []
        clips_per_chunk = max(2, self.max_clips // len(chunks))  # At least 2 clips per chunk for better selection
        
        logging.info(f"Requesting ~{clips_per_chunk} clips per chunk (total target: {self.max_clips})")
        
        for chunk in chunks:
            logging.info(f"Analyzing chunk {chunk['index']+1}/{len(chunks)} ({chunk['start']/60:.1f}-{chunk['end']/60:.1f} min)...")
            
            # Filter previous clips to those overlapping this chunk
            chunk_prev_clips = []
            if previous_clips:
                for pc in previous_clips:
                    if pc['start'] < chunk['end'] and pc['end'] > chunk['start']:
                        chunk_prev_clips.append(pc)
            
            # Temporarily adjust max_clips for this chunk
            original_max = self.max_clips
            self.max_clips = clips_per_chunk
            
            chunk_clips = self.analyze_transcript(chunk['transcript'], custom_prompt, chunk_prev_clips)
            
            # Restore original max_clips
            self.max_clips = original_max
            
            if chunk_clips:
                # LLM sees absolute timestamps in the transcript (segments are filtered
                # by absolute time), so clip times are already absolute — no offset needed.
                logging.info(f"Found {len(chunk_clips)} clips in chunk {chunk['index']+1}")
                all_clips.extend(chunk_clips)
            else:
                logging.info(f"No clips found in chunk {chunk['index']+1}")
        
        if not all_clips:
            logging.error("No clips identified by LLM across all chunks")
            return []
        
        logging.info(f"Total clips identified across all chunks: {len(all_clips)}")
        
        # Snap clip boundaries to nearest transcription segment ends
        # so clips don't cut off mid-sentence
        all_clips = self._snap_to_segment_boundary(
            all_clips, transcription,
            max_duration=self.max_clip_duration,
            min_duration=self.min_clip_duration,
            skip_first_seconds=skip_first_seconds
        )
        
        # Filter out clips from the first N seconds (only for longer videos)
        video_duration = _get_video_duration(video_path, transcription)
        if video_duration and video_duration > 60:
            filtered_clips = [clip for clip in all_clips if clip['start'] >= skip_first_seconds]
            if len(filtered_clips) < len(all_clips):
                logging.info(f"Filtered out {len(all_clips) - len(filtered_clips)} clips from first {skip_first_seconds}s")
        else:
            filtered_clips = all_clips
        
        if not filtered_clips:
            logging.error("No clips remaining after filtering")
            return []
        
        # Merge overlapping clips (from different chunks)
        # Sort by start time first
        filtered_clips.sort(key=lambda x: x['start'])
        
        merged_clips = []
        for clip in filtered_clips:
            if not merged_clips:
                merged_clips.append(clip)
            else:
                last_clip = merged_clips[-1]
                
                # Check if clips overlap (within 30 seconds of each other)
                # This catches clips split across chunk boundaries
                if clip['start'] <= last_clip['end'] + 30:
                    # Check if merging would exceed max duration
                    merged_end = max(last_clip['end'], clip['end'])
                    if merged_end - last_clip['start'] > self.max_clip_duration:
                        # Merging would exceed max duration — keep as separate clips
                        logging.info(f"Not merging clips (would exceed max duration {self.max_clip_duration}s): "
                                     f"{last_clip['start']:.1f}-{last_clip['end']:.1f} + {clip['start']:.1f}-{clip['end']:.1f}")
                        merged_clips.append(clip)
                    else:
                        # Merge: extend the last clip to include this one
                        logging.info(f"Merging overlapping clips: {last_clip['start']:.1f}-{last_clip['end']:.1f} + {clip['start']:.1f}-{clip['end']:.1f}")
                        last_clip['end'] = merged_end
                        last_clip['description'] = last_clip.get('description', '') + ' ' + clip.get('description', '')
                        # Keep the higher rating
                        last_clip['rating'] = max(last_clip.get('rating', 5), clip.get('rating', 5))
                else:
                    # No overlap, add as separate clip
                    merged_clips.append(clip)
        
        if len(merged_clips) < len(filtered_clips):
            logging.info(f"Merged {len(filtered_clips) - len(merged_clips)} overlapping clips")
        
        filtered_clips = merged_clips
        
        # Final safety net: hard-cap any clip still exceeding max_duration
        # and re-snap end to nearest segment boundary
        for clip in filtered_clips:
            duration = clip['end'] - clip['start']
            if duration > self.max_clip_duration:
                logging.warning(f"Clip still too long after merge: {duration:.1f}s -> trimming to {self.max_clip_duration}s")
                clip['end'] = clip['start'] + self.max_clip_duration
        
        # Re-snap after merge/trim to fix any new boundary issues
        filtered_clips = self._snap_to_segment_boundary(
            filtered_clips, transcription,
            max_duration=self.max_clip_duration,
            min_duration=self.min_clip_duration,
            skip_first_seconds=skip_first_seconds
        )
        
        # Sort clips by rating or chronologically based on flag
        if sort_by_rating:
            # Convert rating to int, handle empty strings and non-numeric values
            def get_rating(clip):
                rating = clip.get('rating', 5)
                if isinstance(rating, str):
                    rating = rating.strip()
                    if not rating or not rating.isdigit():
                        return 5  # Default rating
                    return int(rating)
                return int(rating) if rating else 5
            
            filtered_clips.sort(key=lambda x: (-get_rating(x), x['start']))
        else:
            filtered_clips.sort(key=lambda x: x['start'])
        clips_info = filtered_clips[:self.max_clips]
        
        # Programmatically eliminate clips that overlap with previously found clips
        if eliminate_previous_clips and previous_clips:
            before = len(clips_info)
            clips_info = [
                clip for clip in clips_info
                if not any(
                    clip['start'] < pc['end'] and clip['end'] > pc['start']
                    for pc in previous_clips
                )
            ]
            eliminated = before - len(clips_info)
            if eliminated > 0:
                logging.info(f"Eliminated {eliminated} clips overlapping with previous history")
                logging.info(f"Returning {len(clips_info)} clips (requested {self.max_clips})")
        
        # Always save clip history so it's available when avoid_previous_clips is enabled
        self._save_clip_history(video_path, clips_info, separate_files)
        
        # Log ratings
        logging.info("Clip ratings:")
        for idx, clip in enumerate(clips_info):
            rating = clip.get('rating', 5)
            logging.info(f"  Clip {idx+1}: Rating {rating}/10 - {clip.get('title', 'Untitled')}")
        
        logging.info(f"Extracting top {len(clips_info)} clips...")
        
        # If plan_only, return clip info without extracting files
        if plan_only:
            logging.info(f"Plan-only mode: returning {len(clips_info)} clip plans without extraction")
            return clips_info
        
        # Extract clips with ffmpeg (no whole-video load)
        output_paths = []
        
        ffmpeg = _get_ffmpeg_exe()
        
        for idx, clip_info in enumerate(clips_info):
            start = clip_info['start']
            end = min(clip_info['end'], video_duration)
            
            # Get title and sanitize for filename
            title = clip_info.get('title', '').strip()
            if not title:
                desc = clip_info.get('description', '')
                if desc:
                    title = '_'.join(desc.split()[:3])
                else:
                    title = f'Clip_{idx+1}'
            
            title = title.replace(' ', '_').replace('/', '_')
            title = ''.join(c for c in title if c.isalnum() or c in ('_', '-'))
            
            if start >= video_duration:
                logging.warning(f"Skipping clip {idx+1}: start time beyond video duration")
                continue
            
            logging.info(f"Extracting clip {idx+1}/{len(clips_info)}: {start:.1f}s - {end:.1f}s ({title})")
            
            try:
                output_filename = f'clip_{idx+1:02d}_{title}.mp4'
                output_path = os.path.join(output_dir, output_filename)
                
                # Avoid overwriting existing files — append _2, _3, etc.
                if os.path.exists(output_path):
                    counter = 2
                    while os.path.exists(os.path.join(output_dir, f'clip_{idx+1:02d}_{title}_{counter}.mp4')):
                        counter += 1
                    output_filename = f'clip_{idx+1:02d}_{title}_{counter}.mp4'
                    output_path = os.path.join(output_dir, output_filename)
                    logging.info(f'File exists, saving as: {output_filename}')
                
                _extract_clip_ffmpeg(
                    video_path,
                    start,
                    end,
                    output_path,
                    target_width=target_width,
                    target_height=target_height
                )
                
                output_paths.append(output_path)
                
                # Save transcription data for this clip
                clip_transcription = []
                boundary_tolerance = 0.3
                for word_data in transcription:
                    if 'timestamp' in word_data:
                        word_start, word_end = word_data['timestamp']
                        if word_start < end and word_end > start:
                            if word_start < start - boundary_tolerance:
                                continue
                            adjusted_word = word_data.copy()
                            adjusted_word['timestamp'] = (
                                max(0, word_start - start),
                                min(end - start, word_end - start)
                            )
                            adjusted_word['original_timestamp'] = (word_start, word_end)
                            clip_transcription.append(adjusted_word)
                    elif 'start' in word_data:
                        seg_start = word_data.get('start', 0)
                        seg_end = word_data.get('end', seg_start)
                        if seg_start < end and seg_end > start:
                            if seg_start < start - boundary_tolerance:
                                continue
                            adjusted_segment = word_data.copy()
                            adjusted_segment['start'] = max(0, seg_start - start)
                            adjusted_segment['end'] = min(end - start, seg_end - start)
                            adjusted_segment['original_start'] = seg_start
                            adjusted_segment['original_end'] = seg_end
                            clip_transcription.append(adjusted_segment)
                
                transcription_data = {
                    'clip_start': start,
                    'clip_end': end,
                    'clip_duration': end - start,
                    'original_video': video_path,
                    'transcription': clip_transcription,
                    'title': clip_info.get('title', ''),
                    'note': 'This transcription is from the full video context, avoiding diarization warmup issues'
                }
                
                transcription_filename = output_filename.replace('.mp4', '_transcription.json')
                transcription_path = os.path.join(output_dir, transcription_filename)
                
                with open(transcription_path, 'w', encoding='utf-8') as f:
                    json.dump(transcription_data, f, indent=2, ensure_ascii=False)
                
                logging.info(f'✅ Saved: {output_filename}')
                
            except Exception as e:
                logging.error(f'Failed to extract clip {idx+1}: {e}')
                continue
        
        # Concatenate if requested
        if concatenate and len(output_paths) > 1:
            logging.info('Concatenating all clips into one video with ffmpeg...')
            try:
                concat_path = os.path.join(output_dir, 'all_clips_combined.mp4')
                list_file = os.path.join(output_dir, '.concat_list.txt')
                with open(list_file, 'w', encoding='utf-8') as f:
                    for p in output_paths:
                        print(f"file '{p.replace(os.sep, '/')}'", file=f)
                subprocess.run(
                    [ffmpeg, '-y', '-f', 'concat', '-safe', '0', '-i', list_file,
                     '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', concat_path],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=True
                )
                os.remove(list_file)
                output_paths.append(concat_path)
                logging.info(f'✅ Concatenated video saved: {concat_path}')
            except Exception as e:
                logging.error(f'Failed to concatenate clips: {e}')
        
        return output_paths


def quick_extract(video_path: str, 
                 transcription: List[Dict],
                 output_dir: str = "EXTRACTED_CLIPS",
                 max_clips: int = 5) -> List[str]:
    """
    Quick extraction with default settings.
    
    Args:
        video_path: Path to video file
        transcription: WhisperX transcription
        output_dir: Output directory
        max_clips: Maximum clips to extract
        
    Returns:
        List of output file paths
    """
    extractor = LLMClipExtractor(max_clips=max_clips)
    return extractor.extract_clips(video_path, transcription, output_dir)
