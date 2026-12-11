"""
Quick test: Samuael/tigrinya-asr-characters (wav2vec2 CTC, actually
trained for Tigrinya) vs. the failed Whisper-forced-to-Amharic approach.

Downloads audio for ONE video, transcribes just the first ~30 seconds
(fast, cheap test -- not a full pipeline run), and prints the raw
output for direct comparison.

Requires:
    pip install librosa soundfile

Usage:
    python scripts/test_tigrinya_asr_model.py <youtube_url>
"""

import sys
import subprocess
from pathlib import Path

VIDEO_URL = sys.argv[1] if len(sys.argv) > 1 else "https://www.youtube.com/watch?v=2yHNpmQgTzE"

ROOT = Path(__file__).parent.parent
TEMP_DIR = ROOT / "data" / "raw" / "youtube_fmctigrigna" / "_audio_temp"
TEMP_DIR.mkdir(parents=True, exist_ok=True)


def get_ffmpeg_location():
    try:
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True, timeout=10)
        if result.returncode == 0:
            return None
    except Exception:
        pass
    try:
        import imageio_ffmpeg
        exe_path = imageio_ffmpeg.get_ffmpeg_exe()
        return str(Path(exe_path).parent)
    except Exception:
        return None


def download_audio(video_url: str) -> Path:
    import yt_dlp
    audio_id = "test_sample"
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": str(TEMP_DIR / f"{audio_id}.%(ext)s"),
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "128",
        }],
        "quiet": True,
        "no_warnings": True,
    }
    ffmpeg_location = get_ffmpeg_location()
    if ffmpeg_location:
        ydl_opts["ffmpeg_location"] = ffmpeg_location
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([video_url])
    return TEMP_DIR / f"{audio_id}.mp3"


def main():
    print(f"Downloading audio for: {VIDEO_URL}")
    audio_path = download_audio(VIDEO_URL)
    if not audio_path.exists():
        print("Download failed.")
        return

    print("Loading first 30 seconds at 16kHz mono...")
    import librosa
    audio, sr = librosa.load(str(audio_path), sr=16000, mono=True, duration=30.0)

    print("Loading Samuael/tigrinya-asr-characters (wav2vec2 CTC)...")
    import torch
    from transformers import Wav2Vec2Processor, AutoModelForCTC

    processor = Wav2Vec2Processor.from_pretrained("Samuael/tigrinya-asr-characters")
    model = AutoModelForCTC.from_pretrained("Samuael/tigrinya-asr-characters")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        logits = model(input_values).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = processor.batch_decode(predicted_ids)

    print("\n" + "=" * 70)
    print("SAMUAEL/TIGRINYA-ASR-CHARACTERS OUTPUT (first 30 seconds):")
    print("=" * 70)
    print(transcription[0] if transcription else "(empty)")
    print("=" * 70)

    audio_path.unlink()


if __name__ == "__main__":
    main()
