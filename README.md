# Andaaz Se — Local Pipeline (Person 2)

This version runs locally and does not require AWS credentials or an AWS account.
It accepts a cooking video, extracts audio and representative frames with FFmpeg,
transcribes speech locally with faster-whisper, and returns JSON through FastAPI.

## 1. Requirements

- Windows 10/11
- Python 3.10–3.12 recommended for the smoothest package compatibility
- FFmpeg and FFprobe installed and available on PATH
- Internet for the first faster-whisper model download
- Enough disk space for the model and uploaded video

Python 3.13 may work depending on the available wheels, but if dependency
installation fails, use Python 3.12 for this hackathon environment.

## 2. Setup (PowerShell, from this folder)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Check FFmpeg:

```powershell
ffmpeg -version
ffprobe -version
```

## 3. Start the API

```powershell
python -m uvicorn main:app --reload
```

Open `http://127.0.0.1:8000/docs`.

## 4. Run the pipeline

1. In Swagger docs, open `POST /upload`.
2. Choose an MP4/MOV/MKV/AVI/WEBM video and execute.
3. Copy the returned `job_id`.
4. Open `POST /process/{job_id}`.
5. Enter the job ID. Keep `transcribe=true` and choose `frame_count=8`.
6. The first transcription run downloads the Whisper model and can take time.
7. Fetch the saved result with `GET /result/{job_id}`.
8. Open frame links returned in the JSON, or use `GET /frames/{job_id}/{filename}`.

## 5. Useful settings

Default model is `small`, CPU and int8. You can use a lighter/faster model:

```powershell
$env:WHISPER_MODEL="base"
```

Then restart the API. `small` may be more accurate but slower; test both on the actual
Hindi-English recording. Model files are downloaded on first use, so first transcription
requires internet.

## 6. API endpoints

- `GET /` — service information
- `GET /health` — FFmpeg availability
- `POST /upload` — save uploaded video under `videos/`
- `POST /process/{job_id}` — extract WAV, extract frames, transcribe and save result JSON
- `POST /transcribe-local/{job_id}` — rerun transcription from extracted WAV
- `GET /result/{job_id}` — return combined result JSON
- `GET /frames/{job_id}/{filename}` — serve an extracted frame

## 7. Shared output shape

Each transcript-derived step contains:

- `text`
- `start_time`
- `end_time`
- `amount` (null until the AI agent extracts it)
- `confidence` (initially estimated; the agent/cook must validate)
- `frame_image`

Important: evenly spaced frames are representative samples, not guaranteed to show
the exact action mentioned in a transcript segment. Likewise, Whisper transcribes
speech; it does not infer reliable ingredient quantities. Person 3's agent and/or
the cook should review amounts and mark them `sure` only when supported.

## 8. Integration note for teammates

The API runs at `http://127.0.0.1:8000` on this computer. A frontend on another
computer cannot reach that address. For same-Wi-Fi testing, run Uvicorn with
`--host 0.0.0.0` and use the host computer's LAN IP, subject to firewall settings.
For local development on the same computer, `127.0.0.1` is fine.

The result JSON is written to `transcripts/<job_id>_result.json`.
