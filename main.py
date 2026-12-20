from pydantic import BaseModel
from typing import Any
import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

BASE = Path(__file__).resolve().parent
VIDEO_DIR = BASE / "videos"
AUDIO_DIR = BASE / "audio"
FRAME_DIR = BASE / "frames"
TRANSCRIPT_DIR = BASE / "transcripts"

for folder in (VIDEO_DIR, AUDIO_DIR, FRAME_DIR, TRANSCRIPT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "500"))
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "tiny")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

app = FastAPI(
    title="Andaaz Se Pipeline",
    description="Local video, audio, transcription and frame-processing API.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://andaaz-se-1ny2.onrender.com",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
),

class UploadResponse(BaseModel):
    job_id: str
    filename: str
    size_bytes: int
    message: str


class FrameResponse(BaseModel):
    timestamp: float
    image: str
    url: str


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str


class TranscriptResponse(BaseModel):
    language_detected: str
    language_probability: float
    segments: list[TranscriptSegment]


class StepResponse(BaseModel):
    text: str
    start_time: float
    end_time: float
    amount: Any | None
    confidence: str
    frame_image: str | None


class ProcessResponse(BaseModel):
    job_id: str
    video: str
    duration_seconds: float
    audio: str
    frames: list[FrameResponse]
    transcript: TranscriptResponse | None
    transcription_status: str
    steps: list[StepResponse]
    notes: list[str]

def require_ffmpeg() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise HTTPException(
            status_code=500,
            detail=(
                "FFmpeg/ffprobe not found. Install FFmpeg, add its bin folder "
                "to Windows PATH, then restart VS Code."
            ),
        )


def run_command(command: list[str]) -> str:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, check=False
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    if result.returncode != 0:
        message = (result.stderr or result.stdout or "Unknown command error")[-3000:]
        raise HTTPException(status_code=500, detail=message)
    return result.stdout.strip()


def find_video(job_id: str) -> Path:
    # UUID validation prevents user-controlled paths from being used here.
    try:
        uuid.UUID(job_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid job_id.")
    matches = list(VIDEO_DIR.glob(f"{job_id}.*"))
    if not matches:
        raise HTTPException(status_code=404, detail="Video job not found.")
    return matches[0]

def load_whisper_model():
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise HTTPException(
            status_code=501,
            detail="faster-whisper is missing.",
        )

    global _WHISPER_MODEL

    if _WHISPER_MODEL is None:
        try:
            _WHISPER_MODEL = WhisperModel(
                WHISPER_MODEL_NAME,
                device="cpu",
                compute_type="int8",
                cpu_threads=1,
                num_workers=1,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Could not load Whisper model: {exc}",
            )

    return _WHISPER_MODEL


_WHISPER_MODEL = None


def transcribe_audio(audio_path: Path) -> dict[str, Any]:
    model = load_whisper_model()
    try:
        segments, info = model.transcribe(
    str(audio_path),
    language=None,
    vad_filter=False,
    beam_size=1,
)
        segment_list = []
        for segment in segments:
            text = segment.text.strip()
            if text:
                segment_list.append({
                    "start": round(float(segment.start), 2),
                    "end": round(float(segment.end), 2),
                    "text": text,
                })
        return {
            "language_detected": info.language,
            "language_probability": round(float(info.language_probability), 3),
            "segments": segment_list,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}")


def nearest_frame(timestamp: float, frames: list[dict[str, Any]]) -> str | None:
    if not frames:
        return None
    closest = min(frames, key=lambda item: abs(item["timestamp"] - timestamp))
    return closest["image"]


@app.get("/")
def home():
    return {
        "project": "Andaaz Se",
        "status": "running",
        "mode": "local",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "ok": True,
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
        "ffprobe_available": shutil.which("ffprobe") is not None,
    }


@app.post("/upload", response_model=UploadResponse)
async def upload_video(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format: {suffix or 'no extension'}",
        )

    job_id = str(uuid.uuid4())
    destination = VIDEO_DIR / f"{job_id}{suffix}"
    size = 0
    try:
        with destination.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1024 * 1024:
                    out.close()
                    destination.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"Video exceeds the {MAX_UPLOAD_MB} MB upload limit.",
                    )
                out.write(chunk)
    finally:
        await file.close()

    return {
        "job_id": job_id,
        "filename": destination.name,
        "size_bytes": size,
        "message": "Video saved locally. Call POST /process/{job_id}.",
    }


@app.post("/process/{job_id}", response_model=ProcessResponse)
def process_video(job_id: str, frame_count: int = 8, transcribe: bool = True):
    require_ffmpeg()
    if frame_count < 1 or frame_count > 30:
        raise HTTPException(status_code=400, detail="frame_count must be between 1 and 30.")

    video_path = find_video(job_id)
    audio_path = AUDIO_DIR / f"{job_id}.wav"
    job_frame_dir = FRAME_DIR / job_id
    job_frame_dir.mkdir(parents=True, exist_ok=True)

    # Extract mono 16 kHz WAV, suitable for speech recognition.
    run_command([
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(audio_path),
    ])

    duration_text = run_command([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
    ])
    try:
        duration = float(duration_text)
    except ValueError:
        raise HTTPException(status_code=500, detail="Could not determine video duration.")

    # Extract representative frames at evenly spaced timestamps.
    timestamps = [
        duration * (index + 1) / (frame_count + 1)
        for index in range(frame_count)
    ]
    frames = []
    for index, timestamp in enumerate(timestamps, start=1):
        frame_path = job_frame_dir / f"frame_{index:03d}.jpg"
        run_command([
            "ffmpeg", "-y", "-ss", str(timestamp), "-i", str(video_path),
            "-frames:v", "1", "-q:v", "2", str(frame_path),
        ])
        frames.append({
            "timestamp": round(timestamp, 2),
            "image": f"frames/{job_id}/{frame_path.name}",
            "url": f"/frames/{job_id}/{frame_path.name}",
        })

    transcript_data = None
    steps = []
    transcription_status = "not_run"
    if transcribe:
        transcript_data = transcribe_audio(audio_path)
        transcription_status = "completed"
        for segment in transcript_data["segments"]:
            midpoint = (segment["start"] + segment["end"]) / 2
            steps.append({
                "text": segment["text"],
                "start_time": segment["start"],
                "end_time": segment["end"],
                # The transcript does not reliably establish quantities.
                # Person 3's agent should extract amounts and mark uncertainty.
                "amount": None,
                "confidence": "estimated",
                "frame_image": nearest_frame(midpoint, frames),
            })

    result = {
        "job_id": job_id,
        "video": f"videos/{video_path.name}",
        "duration_seconds": round(duration, 2),
        "audio": f"audio/{audio_path.name}",
        "frames": frames,
        "transcript": transcript_data,
        "transcription_status": transcription_status,
        "steps": steps,
        "notes": [
            "Frames are representative evenly spaced samples, not guaranteed action boundaries.",
            "Amounts and confidence require semantic review by the recipe AI agent or cook.",
        ],
    }

    result_path = TRANSCRIPT_DIR / f"{job_id}_result.json"
    result_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result


@app.post("/transcribe-local/{job_id}")
def transcribe_local(job_id: str):
    audio_path = AUDIO_DIR / f"{job_id}.wav"
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Audio not found. Process the video first.")

    transcript_data = transcribe_audio(audio_path)
    result = {"job_id": job_id, **transcript_data}
    output_path = TRANSCRIPT_DIR / f"{job_id}_transcript.json"
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result


@app.get("/result/{job_id}", response_model=ProcessResponse)
def get_result(job_id: str):
    try:
        uuid.UUID(job_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid job_id.")
    result_path = TRANSCRIPT_DIR / f"{job_id}_result.json"
    if not result_path.exists():
        raise HTTPException(status_code=404, detail="Result not found. Process the video first.")
    return json.loads(result_path.read_text(encoding="utf-8"))


@app.get("/frames/{job_id}/{filename}")
def get_frame(job_id: str, filename: str):
    try:
        uuid.UUID(job_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid job_id.")
    # Only allow a simple image filename, not path traversal.
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid frame filename.")
    path = FRAME_DIR / job_id / filename
    if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise HTTPException(status_code=404, detail="Frame not found.")
    return FileResponse(path)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
