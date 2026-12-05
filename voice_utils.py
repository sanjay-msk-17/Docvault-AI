"""
Offline Text-to-Speech (TTS) utilities for DocVault AI.

Uses `pyttsx3` (SAPI5 on Windows, NSSpeechSynthesizer on macOS, eSpeak on Linux)
inside an isolated worker subprocess so Streamlit reruns never hit COM threading
or event-loop deadlocks. Falls back to Windows System.Speech if pyttsx3 cannot
enumerate voices in restricted environments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_SPEECH_RATE = 175


def clean_text_for_speech(text: str) -> str:
    """Convert Markdown-formatted assistant output into natural spoken text."""
    if not text:
        return ""

    cleaned = text

    # Remove fenced code blocks while keeping short inline content readable
    cleaned = re.sub(r"```[a-zA-Z0-9_-]*\n(.*?)```", r"\n\1\n", cleaned, flags=re.DOTALL)

    # Convert Markdown links [label](url) -> label
    cleaned = re.sub(r"\[([^\]]+)\]\((?:https?://|file://)[^)]+\)", r"\1", cleaned)

    # Remove bare URLs
    cleaned = re.sub(r"https?://\S+", "", cleaned)

    # Turn Markdown headings into sentences with a pause
    cleaned = re.sub(r"(?m)^\s{0,3}#{1,6}\s+(.+?)\s*$", r"\1.", cleaned)

    # Strip bullet/list prefixes
    cleaned = re.sub(r"(?m)^\s*[-*•+]\s+", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*>\s?", "", cleaned)

    # Strip inline formatting markers (`code`, **bold**, *italic*, __underline__)
    cleaned = cleaned.replace("`", "")
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__(.+?)__", r"\1", cleaned)
    cleaned = re.sub(r"(?<!\w)\*(.+?)\*(?!\w)", r"\1", cleaned)
    cleaned = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", cleaned)

    # Remove common decorative emojis/symbols used in markdown answers
    cleaned = re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]+", " ", cleaned)

    # Normalize whitespace and line breaks into natural pauses
    cleaned = re.sub(r"\n{2,}", ". ", cleaned)
    cleaned = re.sub(r"\n", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"([.!?])\s*,", r"\1", cleaned)

    return cleaned.strip()


def format_voice_label(voice_name: str) -> str:
    """Shorten verbose OS voice labels for cleaner UI display."""
    label = voice_name.strip()
    if " - " in label:
        label = label.split(" - ", 1)[0].strip()
    return label


def compute_audio_cache_key(
    message_index: int,
    text: str,
    voice_id: Optional[str],
    rate: int,
) -> str:
    """Create a deterministic cache key for synthesized WAV bytes."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return f"{message_index}:{voice_id or 'default'}:{rate}:{digest}"


def _list_voices_pyttsx3() -> List[Dict[str, str]]:
    """Query available system voices using pyttsx3 in a fresh subprocess."""
    cmd = [sys.executable, str(Path(__file__).resolve()), "--list-voices"]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return []
    try:
        data = json.loads(result.stdout.strip())
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass
    return []


def _list_voices_windows_sapi() -> List[Dict[str, str]]:
    """Fallback voice discovery via Windows .NET System.Speech."""
    if sys.platform != "win32":
        return []
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$voices = $s.GetInstalledVoices() | ForEach-Object { "
        "@{ id = $_.VoiceInfo.Name; name = $_.VoiceInfo.Name } }; "
        "$voices | ConvertTo-Json -Compress"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return []
    try:
        parsed = json.loads(result.stdout.strip())
        if isinstance(parsed, dict):
            return [parsed]
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass
    return []


def get_available_voices() -> List[Dict[str, str]]:
    """Return available offline TTS voices as [{'id': ..., 'name': ...}]."""
    voices = _list_voices_pyttsx3()
    if voices:
        return voices
    return _list_voices_windows_sapi()


def _synthesize_with_pyttsx3(
    spoken_text: str,
    output_wav: Path,
    voice_id: Optional[str],
    rate: int,
) -> Optional[str]:
    """Synthesize WAV audio using pyttsx3 in an isolated subprocess."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--synthesize",
        "--output",
        str(output_wav),
        "--rate",
        str(rate),
    ]
    if voice_id:
        cmd.extend(["--voice-id", voice_id])

    result = subprocess.run(
        cmd,
        input=spoken_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=45,
        check=False,
    )
    if result.returncode == 0 and output_wav.exists() and output_wav.stat().st_size > 0:
        return None
    return (result.stderr or result.stdout or "pyttsx3 synthesis failed").strip()


def _synthesize_with_windows_sapi(
    spoken_text: str,
    output_wav: Path,
    voice_id: Optional[str],
    rate: int,
) -> Optional[str]:
    """Fallback Windows System.Speech WAV synthesis."""
    if sys.platform != "win32":
        return "Windows System.Speech fallback is only available on Windows."

    # Map ~120..260 WPM to System.Speech rate (-10..10, 0 ~= 175 WPM)
    sapi_rate = max(-10, min(10, round((rate - DEFAULT_SPEECH_RATE) / 15)))

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", encoding="utf-8", delete=False
    ) as tmp_txt:
        tmp_txt.write(spoken_text)
        txt_path = Path(tmp_txt.name)

    try:
        voice_setup = ""
        if voice_id and "\\" not in voice_id:
            safe_voice = voice_id.replace("'", "''")
            voice_setup = f"try {{ $s.SelectVoice('{safe_voice}') }} catch {{}};"

        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Rate = {sapi_rate}; "
            f"{voice_setup} "
            f"$text = Get-Content -LiteralPath '{str(txt_path).replace(chr(39), chr(39)*2)}' -Raw -Encoding UTF8; "
            f"$s.SetOutputToWaveFile('{str(output_wav).replace(chr(39), chr(39)*2)}'); "
            "$s.Speak($text); "
            "$s.Dispose()"
        )
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        if result.returncode == 0 and output_wav.exists() and output_wav.stat().st_size > 0:
            return None
        return (result.stderr or result.stdout or "System.Speech synthesis failed").strip()
    finally:
        if txt_path.exists():
            try:
                txt_path.unlink()
            except OSError:
                pass


def synthesize_speech_wav(
    text: str,
    voice_id: Optional[str] = None,
    rate: int = DEFAULT_SPEECH_RATE,
) -> Tuple[Optional[bytes], Optional[str]]:
    """
    Generate offline WAV audio bytes for the given response text.

    Returns:
        (wav_bytes, error_message)
    """
    spoken_text = clean_text_for_speech(text)
    if not spoken_text:
        return None, "Nothing to read aloud."

    fd, wav_path_str = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    wav_path = Path(wav_path_str)

    try:
        err = _synthesize_with_pyttsx3(spoken_text, wav_path, voice_id, rate)
        if err is not None:
            fallback_err = _synthesize_with_windows_sapi(spoken_text, wav_path, voice_id, rate)
            if fallback_err is not None:
                return None, f"{err} | Fallback: {fallback_err}"

        return wav_path.read_bytes(), None
    except subprocess.TimeoutExpired:
        return None, "Voice synthesis timed out."
    except Exception as exc:
        return None, str(exc)
    finally:
        if wav_path.exists():
            try:
                wav_path.unlink()
            except OSError:
                pass


def _worker_list_voices() -> int:
    import pyttsx3

    engine = pyttsx3.init()
    voices = engine.getProperty("voices") or []
    payload = [{"id": v.id, "name": v.name} for v in voices]
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def _worker_synthesize(output_path: str, rate: int, voice_id: Optional[str]) -> int:
    import pyttsx3

    spoken_text = sys.stdin.read().strip()
    if not spoken_text:
        return 1

    engine = pyttsx3.init()
    engine.setProperty("rate", rate)
    if voice_id:
        try:
            engine.setProperty("voice", voice_id)
        except Exception:
            pass
    engine.save_to_file(spoken_text, output_path)
    engine.runAndWait()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="DocVault AI offline TTS worker")
    parser.add_argument("--list-voices", action="store_true")
    parser.add_argument("--synthesize", action="store_true")
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--rate", type=int, default=DEFAULT_SPEECH_RATE)
    parser.add_argument("--voice-id", type=str, default=None)
    args = parser.parse_args()

    if args.list_voices:
        return _worker_list_voices()
    if args.synthesize:
        if not args.output:
            print("--output is required with --synthesize", file=sys.stderr)
            return 2
        return _worker_synthesize(args.output, args.rate, args.voice_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
