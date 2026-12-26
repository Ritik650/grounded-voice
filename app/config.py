"""Central settings. Everything tunable lives here so the eval harness can sweep
model sizes / thresholds without touching module code.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"


def model_source(name: str) -> tuple[str, str | None]:
    """Split "owner/model@commit" into its two parts. A folder or a size stays as it is."""
    if Path(name).is_dir():
        return name, None
    name, _, revision = name.partition("@")
    return name, revision or None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Audio ---------------------------------------------------------------
    # 16 kHz mono s16le is the lowest common denominator: Whisper, Silero VAD and
    # Piper all expect it, so the wire format never needs converting mid-pipeline.
    sample_rate: int = 16_000
    frame_ms: int = 32  # 512 samples @ 16 kHz -- the window size Silero v5+ requires

    # --- ASR -----------------------------------------------------------------
    asr_engine: str = "whisper"  # whisper (local) | sarvam (hosted, needs a key)
    asr_model_size: str = "small"  # must be multilingual unless asr_language is "en"
    # Confident English skips the multilingual model: a tiny model identifies the language
    # and base.en transcribes, in about a third of the time. On 100 FLEURS clips per
    # language cut to 3 s, 0.995 kept 99 English clips on the fast path and let no Hindi or
    # Tamil through; 0.97 let 2 Tamil clips through. On 2 s of speech it is less reliable
    # (2 Hindi and 4 Tamil through), so detection waits for 3 s when the user talks that
    # long. "" disables the fast path.
    asr_english_model: str = "base.en"
    asr_router_model: str = "tiny"
    asr_router_threshold: float = 0.995
    asr_router_seconds: float = 3.0
    # Whisper always encodes 30 s, however short the question. The English model gets 20 s:
    # on 120 LibriSpeech clips under 6 s that was 30% faster at the same WER (4.3 against
    # 4.6). Do not go lower. At 12 s real voices sent it into repetition loops (WER 16), which
    # synthesised speech did not show.
    asr_english_window_s: int = 20
    # Whisper small fine-tuned on Hindi (training/), downloaded on the first start. Pinned to one
    # commit, so that a later upload cannot change what the app hears. A folder works too. If it
    # cannot be loaded, or with "", the multilingual model does Hindi as well.
    asr_hindi_model: str = "Ritik1825/whisper-small-hi@343c59641d5ae342dcf0df8bbc07b2233e1d03e5"
    asr_threads: int = 0  # 0: half the logical cores, at most 8
    asr_device: str = "cpu"
    asr_compute_type: str = "int8"
    asr_beam_size: int = 1  # greedy; beam=5 roughly doubles latency for ~1% WER
    # "auto" detects per utterance, choosing only among supported_languages. Whisper
    # knows 99 languages and confuses close pairs (spoken Hindi and Urdu are nearly the
    # same language in different scripts), so an open choice loses turns for no benefit.
    asr_language: str = "auto"
    supported_languages: str = "en,hi,ta"

    # off | normalize | denoise -- see app/preprocess.py and eval/noise_eval.py.
    audio_preprocess: str = "normalize"
    # Below these the assistant asks the user to repeat instead of answering a guess.
    asr_min_logprob: float = -1.0
    asr_max_no_speech: float = 0.6

    # --- VAD -----------------------------------------------------------------
    vad_threshold: float = 0.5
    vad_min_speech_ms: int = 250  # ignore lip smacks / door clicks
    vad_min_silence_ms: int = 600  # end-of-utterance hangover
    # Recognition starts this far into a pause, before it is known to be the end. If the user
    # goes on talking the work is thrown away. Hosted recognition waits longer, because every
    # discarded attempt is a paid call. 0 disables it.
    asr_early_ms: int = 160
    asr_early_hosted_ms: int = 288
    vad_speech_pad_ms: int = 200  # pre-roll kept before speech onset
    vad_max_utterance_ms: int = 20_000  # hard cut so a hot mic can't buffer forever

    # --- Retrieval -----------------------------------------------------------
    qdrant_url: str = ":memory:"  # ":memory:" for local/CI, http://qdrant:6333 in compose
    # Renamed when the embedding model changed: vectors from two models can share a size,
    # and a persistent Qdrant would then mix them without any error.
    qdrant_collection: str = "manuals-e5"
    # Multilingual, so a Hindi question lands near the English passage that answers it.
    embed_model: str = "intfloat/multilingual-e5-small"
    retrieval_top_k: int = 4
    chunk_chars: int = 700
    chunk_overlap: int = 120

    # Below this best-passage cosine the assistant says it does not know. Calibrated on
    # the development questions in eval/ -- E5 cosines sit in a narrow, high band.
    min_similarity: float = 0.84
    # Hindi and Tamil questions searched as they are, against English passages, score lower.
    # Set on eight development questions, so treat it as a rough starting point.
    min_similarity_indic: float = 0.81
    tickets_path: Path = DATA_DIR / "tickets.jsonl"

    # Logs the transcript and the retrieved chunks with scores for every query, so a
    # wrong answer can be attributed to retrieval or to generation without guessing.
    # Off by default: it is per-turn output on a latency-sensitive path.
    debug_retrieval: bool = False

    # --- LLM -----------------------------------------------------------------
    # "extractive" needs no API key and no network -- it is the default so the
    # pipeline, the tests and CI all run out of the box.
    llm_backend: str = "extractive"  # extractive | gemini | ollama

    # Never hardcode the key; it comes from the environment or the gitignored .env.
    gemini_api_key: str = ""
    # Checked against the live API in Aug 2026: gemini-2.0-flash is shut down and
    # gemini-2.5-flash now 404s for new keys ("no longer available to new users"),
    # so neither works as a default any more. Measured time-to-first-token on this
    # free-tier key, median of 3: 3.5-flash-lite 730 ms, 3.5-flash 850 ms (thinking
    # off) / 2390 ms (on), 3.6-flash 2860 ms. Lite wins on latency, which is what a
    # voice loop is bottlenecked on; set GEMINI_MODEL=gemini-3.5-flash for better
    # reasoning at roughly +120 ms.
    gemini_model: str = "gemini-3.5-flash-lite"
    # 0 disables "thinking", which more than halves latency on the models that
    # support the switch and is the single biggest lever here. -1 leaves the model
    # default alone. 3.6-flash and 3.5-flash-lite reject the parameter outright, so
    # it is dropped automatically on first use -- see GeminiBackend.stream.
    gemini_thinking_budget: int = 0
    # Gemini once took 52 s to begin a reply. After either limit the manual's own text is used.
    gemini_timeout_s: float = 4.0  # one call
    turn_timeout_s: float = 6.0  # all calls of one turn, counted from the end of the question

    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:1b"
    llm_max_words: int = 60  # long replies destroy perceived latency via TTS

    # Turns of (question, answer) carried into the next prompt so follow-ups like
    # "and how much does that cost?" have a referent. Kept small on purpose: every
    # remembered turn is prompt tokens on the critical path of a live conversation,
    # and voice follow-ups rarely reach back further than a couple of exchanges.
    # 0 disables memory entirely.
    conversation_memory_turns: int = 3

    # --- Sarvam (optional, hosted Indian-language speech) ----------------------
    sarvam_api_key: str = ""
    sarvam_stt_model: str = "saaras:v4"
    sarvam_tts_model: str = "bulbul:v3"
    sarvam_speaker: str = "shubh"

    # --- Public demo -----------------------------------------------------------
    # Sarvam does all the speech, English included, and no local speech model is loaded or
    # needed in the image. See Dockerfile.hosted and docs/deploy.md.
    hosted_only: bool = False
    questions_per_visitor: int = 0  # a day; 0: no limit
    questions_per_day: int = 0
    question_counts_path: Path = DATA_DIR / "question-counts.json"
    # Close a connection after this long without a question. An open socket keeps a
    # pay-per-use server running. The page itself disconnects after three minutes. 0: never.
    idle_close_s: int = 0

    # --- TTS -----------------------------------------------------------------
    tts_engine: str = "auto"  # auto | piper | sarvam | null
    piper_voice: str = "en_US-lessac-medium"
    piper_voice_hi: str = "hi_IN-rohan-medium"
    piper_voice_ta: str = "ta_IN-google-medium"
    tts_chunk_ms: int = 200  # size of audio frames streamed back to the browser
    tts_threads: int = 0  # 0: half the logical cores, at most 6
    tts_length_scale: float = 1.0  # <1 speaks faster, shortening time-to-last-audio

    # --- Paths ---------------------------------------------------------------
    models_dir: Path = MODELS_DIR
    kb_dir: Path = DATA_DIR / "kb"
    # Where to keep the manuals' embeddings between starts; None embeds them every time.
    kb_vectors_path: Path | None = None
    samples_dir: Path = DATA_DIR / "samples"

    @property
    def vad_model_path(self) -> Path:
        return self.models_dir / "silero_vad.onnx"

    def piper_path(self, language: str = "en") -> Path:
        voice = {"hi": self.piper_voice_hi, "ta": self.piper_voice_ta}.get(
            language, self.piper_voice
        )
        return self.models_dir / "piper" / f"{voice}.onnx"

    @property
    def piper_model_path(self) -> Path:
        return self.piper_path("en")

    @property
    def languages(self) -> list[str]:
        return [code.strip() for code in self.supported_languages.split(",") if code.strip()]

    @property
    def frame_samples(self) -> int:
        return self.sample_rate * self.frame_ms // 1000


settings = Settings()
