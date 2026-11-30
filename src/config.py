from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECTS_DIR = BASE_DIR / "proyectos"

# Whisper (RTX 5070 Ti)
WHISPER_MODEL = "large-v3-turbo"
WHISPER_DEVICE = "cuda"
WHISPER_COMPUTE_TYPE = "float16"

# Ollama local
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "gemma3:27b"
# Large context window for long transcripts; low temperature for deterministic clip selection
OLLAMA_NUM_CTX = 16384
OLLAMA_TEMPERATURE = 0.2

# Renderizado vertical (9:16) y Split-Screen
OUT_WIDTH = 1080
OUT_HEIGHT = 1920
SPLIT_TOP_HEIGHT = 960
SPLIT_BOTTOM_HEIGHT = 960
DEFAULT_LAYOUT = "auto"  # "auto", "split", "standard"

# Codificación NVIDIA (RTX 5070 Ti)
NVENC_CODEC = "h264_nvenc"
NVENC_PRESET = "p4"
NVENC_CQ = "19"
AUDIO_LOUDNORM = "loudnorm=I=-14:TP=-1.5:LRA=11"