import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings:
    EDITH_DB_PATH: str = (
        os.getenv("EDITH_DB_PATH", "").strip()
        or "D:/Edith_Data/edith_memory.db"
    )
    EDITH_CLOUD_BACKUP_ENABLED: bool = os.getenv(
        "EDITH_CLOUD_BACKUP_ENABLED",
        "false",
    ).strip().lower() in {"1", "true", "yes", "on"}
    EDITH_CLOUD_BACKUP_DIR: str = os.getenv(
        "EDITH_CLOUD_BACKUP_DIR",
        "",
    ).strip()
    EDITH_CLOUD_BACKUP_KEEP: int = max(
        1,
        int(os.getenv("EDITH_CLOUD_BACKUP_KEEP", "10")),
    )

    APP_NAME = os.getenv(
        "VESPER_APP_NAME",
        os.getenv("EDITH_APP_NAME", "VESPER"),
    )
    OLLAMA_BASE_URL = os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434",
    )
    OLLAMA_MODEL = os.getenv(
        "OLLAMA_MODEL",
        "edith:latest",
    )
    OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "45s")
    HIBERNATE_AFTER_SECONDS = float(
        os.getenv("EDITH_HIBERNATE_AFTER_SECONDS", "300")
    )
    TRAY_ICON_PATH = Path(
        os.getenv(
            "EDITH_TRAY_ICON_PATH",
            str(PROJECT_ROOT / "app" / "ui" / "assets" / "edith_placeholder.ico"),
        )
    )
    STARTUP_GREETING = os.getenv(
        "VESPER_STARTUP_GREETING",
        os.getenv(
            "EDITH_STARTUP_GREETING",
            "Hi Prayag, I am VESPER, your personal AI assistant.",
        ),
    )

    OLLAMA_THINK = os.getenv(
        "OLLAMA_THINK","FALSE"
    )

    # Memory extraction runs on its own explicit model, independent of the
    # active conversation provider, so switching conversation providers never
    # breaks extraction (directive §Phase 2 Workstream 2, §2.10).
    EDITH_EXTRACTION_MODEL: str = os.getenv(
        "EDITH_EXTRACTION_MODEL",
        OLLAMA_MODEL,
    ).strip()
    EDITH_EXTRACTION_TIMEOUT_SECONDS: int = int(
        os.getenv("EDITH_EXTRACTION_TIMEOUT_SECONDS", "30")
    )

    HYBRID_ONLINE_ENABLED: bool = os.getenv(
        "HYBRID_ONLINE_ENABLED",
        "true",
    ).strip().lower() in {"1", "true", "yes", "on"}
    ONLINE_API_BASE_URL: str = os.getenv("ONLINE_API_BASE_URL","")
    ONLINE_API_KEY: str = os.getenv("ONLINE_API_KEY", "")
    ONLINE_MODEL: str = os.getenv("ONLINE_MODEL", "")
    ONLINE_TIMEOUT_SECONDS: int = int(
        os.getenv("ONLINE_TIMEOUT_SECONDS", "20")
        )
    # Secondary Online Provider (Gemini — native API for AQ. keys)
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
    GEMINI_TIMEOUT_SECONDS: int = int(
        os.getenv("GEMINI_TIMEOUT_SECONDS", "25")
    )

    HYBRID_TTS_ONLINE_ENABLED: bool = os.getenv(
        "HYBRID_TTS_ONLINE_ENABLED",
        "true",
    ).strip().lower() in {"1", "true", "yes", "on"}
    ONLINE_TTS_ENGLISH_VOICE: str = os.getenv(
        "ONLINE_TTS_ENGLISH_VOICE",
        "en-US-AriaNeural",
    )
    ONLINE_TTS_HINDI_VOICE: str = os.getenv(
        "ONLINE_TTS_HINDI_VOICE",
        "hi-IN-SwaraNeural",
    )
    ONLINE_TTS_TIMEOUT_SECONDS: int = int(
        os.getenv("ONLINE_TTS_TIMEOUT_SECONDS", "8")
    )
    POCKET_HINDI_TTS_DIR: str = r"D:\Edith\models\tts\pocket_hindi"

    # Hybrid STT/TTS routing policy
    VOICE_ROUTING_MODE: str = os.getenv(
        "VOICE_ROUTING_MODE",
        "local-preferred",
    ).strip().lower()
    VOICE_ALLOW_CLOUD_FALLBACK: bool = os.getenv(
        "VOICE_ALLOW_CLOUD_FALLBACK",
        "false",
    ).strip().lower() in {"1", "true", "yes", "on"}
    VOICE_PREFERRED_STT_PROVIDER: str = os.getenv(
        "VOICE_PREFERRED_STT_PROVIDER",
        "",
    ).strip()
    VOICE_PREFERRED_TTS_PROVIDER: str = os.getenv(
        "VOICE_PREFERRED_TTS_PROVIDER",
        "",
    ).strip()
    VOICE_STT_PRIORITY: str = os.getenv(
        "VOICE_STT_PRIORITY",
        "",
    ).strip()
    VOICE_TTS_PRIORITY: str = os.getenv(
        "VOICE_TTS_PRIORITY",
        "",
    ).strip()
    VOICE_PREFERRED_LANGUAGE: str = os.getenv(
        "VOICE_PREFERRED_LANGUAGE",
        "",
    ).strip().lower()
    WAKE_WORD_MODEL_PATH: str = os.getenv(
        "WAKE_WORD_MODEL_PATH",
        r"D:\Edith\models\wakeword\hey_vesper.onnx",
    )
    WAKE_WORD_THRESHOLD: float = float(
        os.getenv("WAKE_WORD_THRESHOLD", "0.80")
    )
    WAKE_WORD_VAD_THRESHOLD: float = float(
        os.getenv("WAKE_WORD_VAD_THRESHOLD", "0.0")
    )
    WAKE_WORD_PATIENCE_FRAMES: int = int(
        os.getenv("WAKE_WORD_PATIENCE_FRAMES", "2")
    )
    WAKE_WORD_COOLDOWN_SECONDS: float = float(
        os.getenv("WAKE_WORD_COOLDOWN_SECONDS", "1.5")
    )
    WAKE_WORD_VERIFIER_PATH: str | None = os.getenv(
        "WAKE_WORD_VERIFIER_PATH"
    )
    WAKE_WORD_VERIFIER_THRESHOLD: float = float(
        os.getenv("WAKE_WORD_VERIFIER_THRESHOLD", "0.30")
    )

    AUDIO_DENOISER_MODE: str = os.getenv(
        "AUDIO_DENOISER_MODE",
        "deepfilternet",
    ).strip().lower()
    AUDIO_AGC_ENABLED: bool = os.getenv(
        "AUDIO_AGC_ENABLED",
        "true",
    ).strip().lower() in {"1", "true", "yes", "on"}
    AUDIO_AGC_TARGET_RMS: float = float(
        os.getenv("AUDIO_AGC_TARGET_RMS", "0.04")
    )
    AUDIO_AGC_MAX_GAIN: float = float(
        os.getenv("AUDIO_AGC_MAX_GAIN", "3.0")
    )
    AUDIO_AEC_ENABLED: bool = os.getenv(
        "AUDIO_AEC_ENABLED",
        "true",
    ).strip().lower() in {"1", "true", "yes", "on"}
    AUDIO_AEC_LOOPBACK_ENABLED: bool = os.getenv(
        "AUDIO_AEC_LOOPBACK_ENABLED",
        "true",
    ).strip().lower() in {"1", "true", "yes", "on"}
    AUDIO_AEC_STREAM_DELAY_MS: int = int(
        os.getenv("AUDIO_AEC_STREAM_DELAY_MS", "50")
    )
    AUDIO_SPEAKER_FILTER_ENABLED: bool = os.getenv(
        "AUDIO_SPEAKER_FILTER_ENABLED",
        "true",
    ).strip().lower() in {"1", "true", "yes", "on"}
    AUDIO_SPEAKER_VOICEPRINT_PATH: str = os.getenv(
        "AUDIO_SPEAKER_VOICEPRINT_PATH",
        "",
    ).strip()
    AUDIO_SPEAKER_MINIMUM_RMS: float = float(
        os.getenv("AUDIO_SPEAKER_MINIMUM_RMS", "0.001")
    )
    AUDIO_SPEAKER_MINIMUM_SNR_DB: float = float(
        os.getenv("AUDIO_SPEAKER_MINIMUM_SNR_DB", "4.0")
    )
    AUDIO_SPEAKER_SIMILARITY_THRESHOLD: float = float(
        os.getenv("AUDIO_SPEAKER_SIMILARITY_THRESHOLD", "0.82")
    )
    AUDIO_VAD_END_SILENCE_MS: int = int(
        os.getenv("AUDIO_VAD_END_SILENCE_MS", "700")
    )
    AUDIO_VAD_LONG_SPEECH_END_SILENCE_MS: int = int(
        os.getenv("AUDIO_VAD_LONG_SPEECH_END_SILENCE_MS", "1800")
    )
    AUDIO_VAD_ADAPTIVE_PAUSE_END_SILENCE_MS: int = int(
        os.getenv("AUDIO_VAD_ADAPTIVE_PAUSE_END_SILENCE_MS", "2000")
    )
    AUDIO_VAD_ADAPTIVE_AFTER_SPEECH_MS: int = int(
        os.getenv("AUDIO_VAD_ADAPTIVE_AFTER_SPEECH_MS", "1200")
    )
    AUDIO_VAD_NEAR_FIELD_RMS_FLOOR: float = float(
        os.getenv("AUDIO_VAD_NEAR_FIELD_RMS_FLOOR", "0.001")
    )

    if AUDIO_DENOISER_MODE not in {"deepfilternet", "rnnoise", "off"}:
        raise ValueError(
            "AUDIO_DENOISER_MODE must be deepfilternet, rnnoise, or off"
        )

settings = Settings()
