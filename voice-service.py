#!/usr/bin/env python3
"""
Voice Service API for Nanoclaw
Optimized for Apple Silicon using MLX framework
Supports: Kokoro (fast), Qwen3-TTS (MLX), Edge TTS
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
import torch
import tempfile
import os
import io
import subprocess
import shutil
import time
from pathlib import Path
import logging
from enum import Enum

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Voice Service API - MLX Optimized")

# Global model holders
whisper_pipeline = None
kokoro_model = None
mlx_qwen_model = None

class TTSEngine(str, Enum):
    KOKORO = "kokoro"
    MLX_QWEN = "mlx_qwen"
    EDGE = "edge"

class TTSRequest(BaseModel):
    text: str
    language: str = "Chinese"
    speaker: str = "Vivian"
    engine: TTSEngine = TTSEngine.MLX_QWEN


def get_device_and_dtype():
    """Get optimal device and dtype for current hardware"""
    if torch.backends.mps.is_available():
        return "mps", torch.float32
    elif torch.cuda.is_available():
        return "cuda:0", torch.float16
    else:
        return "cpu", torch.float32


def load_whisper_model():
    """Load Whisper Turbo model"""
    global whisper_pipeline
    if whisper_pipeline is None:
        try:
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

            device, torch_dtype = get_device_and_dtype()
            model_id = "openai/whisper-large-v3-turbo"

            logger.info(f"Loading Whisper model on {device}...")
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
                use_safetensors=True
            )
            model.to(device)

            processor = AutoProcessor.from_pretrained(model_id)

            whisper_pipeline = pipeline(
                "automatic-speech-recognition",
                model=model,
                tokenizer=processor.tokenizer,
                feature_extractor=processor.feature_extractor,
                torch_dtype=torch_dtype,
                device=device,
            )
            logger.info("Whisper model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise


def load_kokoro_model():
    """Load Kokoro TTS model (MLX, fast)"""
    global kokoro_model
    if kokoro_model is None:
        try:
            from mlx_audio.tts.utils import load_model

            logger.info("Loading Kokoro-82M model (MLX)...")
            kokoro_model = load_model("mlx-community/Kokoro-82M-bf16")
            logger.info("Kokoro model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Kokoro model: {e}")
            raise


def load_mlx_qwen_model():
    """Load Qwen3-TTS MLX model (8-bit quantized 1.7B for faster inference)"""
    global mlx_qwen_model
    if mlx_qwen_model is None:
        try:
            from mlx_audio.tts.utils import load_model

            models_dir = os.path.join(os.path.dirname(__file__), "models")
            os.makedirs(models_dir, exist_ok=True)
            local_model_path = os.path.join(models_dir, "Qwen3-TTS-1.7B-CustomVoice-8bit")

            model_path = local_model_path if os.path.exists(local_model_path) \
                else "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"

            logger.info(f"Loading Qwen3-TTS MLX model from {model_path}...")
            mlx_qwen_model = load_model(model_path)
            logger.info("Qwen3-TTS MLX model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Qwen3-TTS MLX model: {e}")
            raise


def _pipe_to_ogg(input_data: bytes, input_format: str = "wav") -> bytes:
    """
    Convert audio bytes to OGG Opus via FFmpeg stdin→stdout pipe.
    No temp files written. Raises RuntimeError if FFmpeg fails.
    """
    proc = subprocess.Popen(
        ['ffmpeg', '-y', '-f', input_format, '-i', 'pipe:0',
         '-c:a', 'libopus', '-b:a', '24k', '-ar', '16000', '-ac', '1',
         '-f', 'ogg', 'pipe:1'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    ogg_bytes, _ = proc.communicate(input=input_data)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg conversion failed (exit {proc.returncode})")
    return ogg_bytes


def _wav_file_to_ogg(wav_path: str) -> bytes:
    """
    Convert an on-disk WAV file to OGG Opus bytes via FFmpeg stdout pipe.
    No OGG temp file written. Raises RuntimeError if FFmpeg fails.
    """
    proc = subprocess.Popen(
        ['ffmpeg', '-y', '-i', wav_path,
         '-c:a', 'libopus', '-b:a', '24k', '-ar', '16000', '-ac', '1',
         '-f', 'ogg', 'pipe:1'],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    ogg_bytes, _ = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg conversion failed (exit {proc.returncode})")
    return ogg_bytes


def generate_kokoro_tts(text: str, language: str, speaker: str) -> bytes:
    """
    Generate speech using Kokoro (MLX, fast).
    numpy array → in-memory WAV → FFmpeg pipe → OGG bytes.
    Zero disk writes.
    """
    if kokoro_model is None:
        load_kokoro_model()

    import soundfile as sf
    import numpy as np

    logger.info(f"Generating speech with Kokoro (voice: {speaker})...")
    voice = speaker if speaker else "af_heart"

    print(f"Voice: {voice}\nSpeed: 1.0x")

    t0 = time.perf_counter()
    audio_chunks = []
    last_result = None
    for result in kokoro_model.generate(text, voice=voice):
        audio_chunks.append(result.audio)
        last_result = result
    full_audio = np.concatenate(audio_chunks)
    t_infer = time.perf_counter() - t0

    # Write WAV into memory, pipe through FFmpeg — no disk I/O
    wav_buf = io.BytesIO()
    sf.write(wav_buf, full_audio, 24000, format='WAV')
    t1 = time.perf_counter()
    ogg_bytes = _pipe_to_ogg(wav_buf.getvalue(), input_format="wav")
    t_ffmpeg = time.perf_counter() - t1

    print(f"✅ Audio generated ({len(ogg_bytes)} bytes OGG)")
    if last_result is not None:
        try:
            print("==========")
            print(f"Duration:              {last_result.audio_duration}")
            print(f"Samples/sec:           {last_result.audio_samples['samples-per-sec']:.1f}")
            print(f"Prompt:                {last_result.token_count} tokens, {last_result.prompt['tokens-per-sec']:.1f} tokens-per-sec")
            print(f"Audio:                 {last_result.audio_samples['samples']} samples, {last_result.audio_samples['samples-per-sec']:.1f} samples-per-sec")
            print(f"Real-time factor:      {last_result.real_time_factor:.2f}x")
            print(f"Processing time:       {last_result.processing_time_seconds:.2f}s")
            print(f"Peak memory usage:     {last_result.peak_memory_usage:.2f}GB")
        except AttributeError:
            print(f"Processing time:       {t_infer:.2f}s")
    print(f"FFmpeg (→OGG):         {t_ffmpeg:.2f}s")
    print(f"Total:                 {t_infer + t_ffmpeg:.2f}s")

    logger.info(f"Kokoro TTS done ({len(ogg_bytes)} bytes)")
    return ogg_bytes


def generate_mlx_qwen_tts(text: str, language: str, speaker: str) -> bytes:
    """
    Generate speech using Qwen3-TTS MLX.
    generate_audio() must write a WAV file (library limitation),
    but OGG is produced via FFmpeg stdout pipe — no OGG file on disk.
    generate_audio() prints its own verbose summary (Voice/Speed/Duration/RTF/etc).
    We append FFmpeg and total timing lines after.
    """
    if mlx_qwen_model is None:
        load_mlx_qwen_model()

    from mlx_audio.tts.generate import generate_audio

    logger.info(f"Generating speech with Qwen3-TTS MLX (speaker: {speaker})...")

    temp_dir = tempfile.mkdtemp()
    try:
        t0 = time.perf_counter()
        generate_audio(
            model=mlx_qwen_model,
            text=text,
            voice=speaker,
            instruct="Normal tone",
            speed=1.0,
            output_path=temp_dir,
            verbose=True,   # prints Text/Voice/Speed/==========/ Duration/RTF/etc
        )
        t_infer = time.perf_counter() - t0

        wav_path = os.path.join(temp_dir, "audio_000.wav")
        t1 = time.perf_counter()
        # FFmpeg reads WAV from disk, writes OGG to stdout — no OGG file written
        ogg_bytes = _wav_file_to_ogg(wav_path)
        t_ffmpeg = time.perf_counter() - t1
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    print(f"FFmpeg (→OGG):         {t_ffmpeg:.2f}s")
    print(f"Total:                 {t_infer + t_ffmpeg:.2f}s")

    logger.info(f"Qwen3-TTS MLX done ({len(ogg_bytes)} bytes)")
    return ogg_bytes


async def generate_edge_tts(text: str, language: str, speaker: str) -> bytes:
    """
    Generate speech using Edge TTS (online, fast).
    Streams MP3 chunks from Microsoft's API into memory,
    pipes through FFmpeg — no temp files written.
    """
    import edge_tts

    voice_map = {
        "Vivian": "zh-CN-XiaoxiaoNeural",
        "Serena": "zh-CN-XiaoyiNeural",
        "Ryan": "en-US-GuyNeural",
    }

    if language == "Chinese":
        voice = voice_map.get(speaker, "zh-CN-XiaoxiaoNeural")
    elif language == "English":
        voice = voice_map.get(speaker, "en-US-JennyNeural")
    else:
        voice = "zh-CN-XiaoxiaoNeural"

    print(f"Voice: {voice}\nSpeed: 1.0x\nLanguage: {language}")

    # Stream MP3 bytes from Edge TTS API without writing to disk
    t0 = time.perf_counter()
    communicate = edge_tts.Communicate(text, voice)
    mp3_buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_buf.write(chunk["data"])
    mp3_data = mp3_buf.getvalue()
    t_api = time.perf_counter() - t0

    if not mp3_data:
        raise RuntimeError("Edge TTS returned no audio data")

    # Pipe MP3 bytes through FFmpeg — no temp files
    t1 = time.perf_counter()
    ogg_bytes = _pipe_to_ogg(mp3_data, input_format="mp3")
    t_ffmpeg = time.perf_counter() - t1

    print(f"✅ Audio generated ({len(ogg_bytes)} bytes OGG)")
    print("==========")
    print(f"Edge TTS API:          {t_api:.2f}s")
    print(f"FFmpeg (→OGG):         {t_ffmpeg:.2f}s")
    print(f"Total:                 {t_api + t_ffmpeg:.2f}s")

    logger.info(f"Edge TTS done ({len(ogg_bytes)} bytes)")
    return ogg_bytes


@app.on_event("startup")
async def startup_event():
    """Load models on startup"""
    logger.info("Starting Voice Service API (MLX Optimized)...")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    logger.info(f"MPS available: {torch.backends.mps.is_available()}")

    # Load Whisper (always needed for STT)
    load_whisper_model()

    # Kokoro and Qwen3-TTS loaded on demand
    logger.info("Kokoro and Qwen3-TTS MLX will be loaded on demand")


@app.get("/")
async def root():
    return {
        "service": "Voice Service API",
        "version": "3.1.0 (MLX Optimized, no-tmp)",
        "engines": {
            "kokoro": "Kokoro-82M (MLX, fast, 54 voices)",
            "mlx_qwen": "Qwen3-TTS (MLX optimized)",
            "edge": "Edge TTS (online, fast)"
        },
        "endpoints": {
            "stt": "/stt (POST audio file)",
            "tts": "/tts (POST JSON with text, engine)",
            "health": "/health"
        }
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "whisper_loaded": whisper_pipeline is not None,
        "kokoro_loaded": kokoro_model is not None,
        "mlx_qwen_loaded": mlx_qwen_model is not None,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available()
    }


@app.post("/stt")
async def speech_to_text(
    audio: UploadFile = File(...),
    language: str = "chinese"
):
    """Convert speech to text using Whisper"""
    if whisper_pipeline is None:
        raise HTTPException(status_code=503, detail="Whisper model not loaded")

    suffix = Path(audio.filename).suffix if audio.filename else ".ogg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await audio.read()
        tmp.write(content)
        tmp_path = tmp.name

    wav_path = None
    try:
        import numpy as np
        import soundfile as sf

        # Convert to WAV via ffmpeg, then load as numpy array.
        # Passing a file path to the pipeline fails on MPS with newer transformers ('num_frames' error).
        wav_path = tempfile.mktemp(suffix=".wav")
        subprocess.run([
            'ffmpeg', '-y', '-i', tmp_path,
            '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le',
            wav_path
        ], capture_output=True, check=True)

        audio_array, sample_rate = sf.read(wav_path)
        audio_array = audio_array.astype(np.float32)

        logger.info(f"Transcribing audio file: {audio.filename}")
        result = whisper_pipeline(
            {"array": audio_array, "sampling_rate": sample_rate},
            generate_kwargs={"language": language}
        )
        text = result["text"].strip()
        logger.info(f"Transcription: {text}")
        return {"text": text, "language": language}

    except Exception as e:
        logger.error(f"STT error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        if wav_path and os.path.exists(wav_path):
            os.remove(wav_path)


@app.post("/tts")
async def text_to_speech(request: TTSRequest):
    """
    Convert text to speech using selected engine.
    OGG audio is produced via FFmpeg pipe and returned directly as bytes —
    no temp files written to disk, no file leaks.
    """
    try:
        logger.info(f"TTS [{request.engine}]: {request.text[:60]}...")

        if request.engine == TTSEngine.KOKORO:
            ogg_bytes = generate_kokoro_tts(request.text, request.language, request.speaker)
        elif request.engine == TTSEngine.MLX_QWEN:
            ogg_bytes = generate_mlx_qwen_tts(request.text, request.language, request.speaker)
        else:  # EDGE
            ogg_bytes = await generate_edge_tts(request.text, request.language, request.speaker)

        return Response(content=ogg_bytes, media_type="audio/ogg")

    except Exception as e:
        logger.error(f"TTS error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8765)
