import io
import subprocess
import threading
import queue
import time
import datetime
import argparse
import os
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from kokoro_onnx import Kokoro
import onnxruntime as ort

# Parse CLI arguments upfront
parser = argparse.ArgumentParser(description="Kokoro TTS Standalone Server")
parser.add_argument("--port", type=int, default=8888, help="Port to run the server on")
parser.add_argument("--model", type=str, help="Path to kokoro-v1.0.onnx model file")
parser.add_argument("--voices", type=str, help="Path to voices-v1.0.bin voices file")
args, unknown = parser.parse_known_args()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_file = args.model or os.environ.get("KOKORO_MODEL_PATH")
if not model_file:
    # Try finding in current directory or parent directories
    for path in [
        os.path.join(BASE_DIR, "kokoro-v1.0.onnx"),
        os.path.join(BASE_DIR, "../empaws/kokoro-v1.0.onnx"),
        "kokoro-v1.0.onnx"
    ]:
        if os.path.exists(path):
            model_file = path
            break
if not model_file or not os.path.exists(model_file):
    print(f"Error: Model file not found. Place kokoro-v1.0.onnx in this directory or provide --model.")
    exit(1)

voices_file = args.voices or os.environ.get("KOKORO_VOICES_PATH")
if not voices_file:
    for path in [
        os.path.join(BASE_DIR, "voices-v1.0.bin"),
        os.path.join(BASE_DIR, "../empaws/voices-v1.0.bin"),
        "voices-v1.0.bin"
    ]:
        if os.path.exists(path):
            voices_file = path
            break
if not voices_file or not os.path.exists(voices_file):
    print(f"Error: Voices file not found. Place voices-v1.0.bin in this directory or provide --voices.")
    exit(1)

# Check ONNX support
providers = ort.get_available_providers()
print(f"Available ONNX Providers: {providers}")
if 'CUDAExecutionProvider' in providers:
    print("🚀 GPU acceleration is available and will be used.")
else:
    print("⚠️ GPU not found. Falling back to CPU.")

# Load the model
try:
    kokoro = Kokoro(model_file, voices_file)
    print(f"Kokoro TTS Server Ready using model: {model_file} and voices: {voices_file}")
except Exception as e:
    print(f"Failed to load Kokoro: {e}")
    exit(1)

class TTSRequest(BaseModel):
    text: str
    voice: str | dict[str, float] = "af_bella"
    speed: float = 1.0

def get_blended_style(voice_config: dict[str, float]):
    try:
        blended_style = None
        for name, weight in voice_config.items():
            style = kokoro.get_voice_style(name) * weight
            if blended_style is None:
                blended_style = style
            else:
                blended_style += style
        return blended_style
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=f"Voice blending failed: {str(e)}")

# Queues and thread state with maxsize constraints for backpressure
tts_queue = queue.Queue(maxsize=50)      # Stores raw text requests: (text, voice, speed, gen_id)
audio_queue = queue.Queue(maxsize=10)    # Stores generated numpy samples: (samples, gen_id)

pw_play_process = None
process_lock = threading.Lock()

current_generation = 0
generation_lock = threading.Lock()

def generator_worker():
    global current_generation
    while True:
        try:
            item = tts_queue.get()
            if item is None:
                break

            text, voice, speed, gen_id = item

            # Discard if cancelled before generation
            with generation_lock:
                if gen_id != current_generation:
                    tts_queue.task_done()
                    continue

            # Determine voice style
            if isinstance(voice, dict):
                voice_arg = get_blended_style(voice)
            else:
                voice_arg = voice

            # Generate the audio (native 24kHz)
            t0 = time.time()
            samples, sample_rate = kokoro.create(
                text, 
                voice=voice_arg, 
                speed=speed
            )
            t1 = time.time()
            print(f"[{datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}] Generated '{text[:30]}...' in {t1-t0:.3f}s")

            # Discard if cancelled during generation
            with generation_lock:
                if gen_id != current_generation:
                    tts_queue.task_done()
                    continue

            # Blocks if audio_queue is full (transmits backpressure)
            audio_queue.put((samples, gen_id))
            tts_queue.task_done()

        except Exception as e:
            print(f"Error in generator worker: {e}")
            time.sleep(0.1)

def player_worker():
    global pw_play_process, current_generation
    while True:
        try:
            try:
                item = audio_queue.get(timeout=2.0)
            except queue.Empty:
                with process_lock:
                    if pw_play_process is not None:
                        print(f"[{datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}] Playback idle for 2s. Closing stream.")
                        try:
                            pw_play_process.stdin.close()
                            pw_play_process.wait(timeout=1.0)
                        except Exception as e:
                            print(f"Error closing stream: {e}")
                            try:
                                pw_play_process.kill()
                            except Exception:
                                pass
                        pw_play_process = None
                continue

            if item is None:
                break

            samples, gen_id = item

            # Check if this playback was cancelled
            with generation_lock:
                if gen_id != current_generation:
                    audio_queue.task_done()
                    continue

            # Ensure pw-play is running in raw format mode (supports streaming gapless floats)
            with process_lock:
                if pw_play_process is None or pw_play_process.poll() is not None:
                    print(f"[{datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}] Starting new pw-play process...")
                    pw_play_process = subprocess.Popen(
                        ["pw-play", "--rate=24000", "--channels=1", "--format=f32", "--raw", "-"],
                        stdin=subprocess.PIPE
                    )
                proc = pw_play_process

            # Write raw float32 samples in chunks to check for cancellation
            try:
                print(f"[{datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}] Writing samples to pw-play...")
                samples_bytes = samples.tobytes()
                chunk_size = 4096
                for i in range(0, len(samples_bytes), chunk_size):
                    # Check cancellation inside write loop
                    with generation_lock:
                        if gen_id != current_generation:
                            print(f"[{datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}] Playback cancelled mid-write.")
                            break
                    chunk = samples_bytes[i:i+chunk_size]
                    proc.stdin.write(chunk)
                proc.stdin.flush()
                print(f"[{datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}] Done writing samples.")
            except (BrokenPipeError, OSError) as e:
                print(f"[{datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}] Write error (broken pipe/OSError): {e}")
                try:
                    proc.stdin.close()
                    proc.wait(timeout=0.1)
                except Exception:
                    pass
                with process_lock:
                    if pw_play_process == proc:
                        pw_play_process = None
            
            audio_queue.task_done()

        except Exception as e:
            print(f"Error in player worker: {e}")
            time.sleep(0.1)

# Start workers
generator_thread = threading.Thread(target=generator_worker, daemon=True)
generator_thread.start()

player_thread = threading.Thread(target=player_worker, daemon=True)
player_thread.start()

def execute_stop():
    global pw_play_process, current_generation
    
    # 1. Invalidate current generation so workers skip items
    with generation_lock:
        current_generation += 1

    # 2. Clear out both queues
    while not tts_queue.empty():
        try:
            tts_queue.get_nowait()
            tts_queue.task_done()
        except (queue.Empty, ValueError):
            break

    while not audio_queue.empty():
        try:
            audio_queue.get_nowait()
            audio_queue.task_done()
        except (queue.Empty, ValueError):
            break

    # 3. Kill the active pw-play process immediately
    with process_lock:
        if pw_play_process is not None:
            try:
                pw_play_process.terminate()
                pw_play_process.wait(timeout=0.5)
            except Exception:
                try:
                    pw_play_process.kill()
                except Exception:
                    pass
            pw_play_process = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    # Graceful shutdown: stop active subprocesses
    execute_stop()

app = FastAPI(lifespan=lifespan)

@app.post("/speak")
def speak(request: TTSRequest):
    global current_generation
    
    if isinstance(request.voice, dict):
        get_blended_style(request.voice)

    with generation_lock:
        gen_id = current_generation

    print(f"[{datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}] API speak received: '{request.text[:30]}...'")
    
    # Strategy A: Blocks if queue is full, propagating backpressure to HTTP client
    try:
        tts_queue.put((request.text, request.voice, request.speed, gen_id))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to queue request: {e}")
        
    return {"status": "queued", "message": "Text queued for synthesis"}

@app.post("/stop")
def stop_endpoint():
    execute_stop()
    return {"status": "success", "message": "Playback stopped"}

@app.get("/health")
def health():
    return {"status": "ok", "model": model_file, "voices": voices_file}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=args.port)
