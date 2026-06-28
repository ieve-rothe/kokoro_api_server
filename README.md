# kokoro_api_server

FastAPI wrapper for Kokoro TTS. Streams PCM float32 to PipeWire.

## Setup & Run

Requires `pw-play` on host (Linux).

```bash
# 1. Create venv and install
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt -c constraints.txt

# 2. Start server
python server.py --model /path/to/kokoro-v1.0.onnx --voices /path/to/voices-v1.0.bin --port 8888
```

### GPU Acceleration (CUDA)

If your system has an NVIDIA GPU and CUDA/cuDNN installed, you can enable hardware acceleration:

```bash
uv pip install -r requirements.txt
uv pip uninstall onnxruntime
uv pip install onnxruntime-gpu
```

## Change Model & Voice Pack Pointers


Pass custom paths directly via CLI arguments:
```bash
python server.py --model /my/custom/model.onnx --voices /my/custom/voices.bin
```

Or export environment variables before running:
```bash
export KOKORO_MODEL_PATH="/my/custom/model.onnx"
export KOKORO_VOICES_PATH="/my/custom/voices.bin"
python server.py
```

## API Endpoints

* `POST /speak` (Payload: `{"text": "hello", "voice": "af_bella", "speed": 1.0}`) - Blocks when generation queue is full (Backpressure).
* `POST /stop` - Stops active audio.
* `GET /health` - Returns online status and current model paths.
