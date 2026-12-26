<p align="center">
  <img src="./grounded-voice-banner.svg" alt="Real-Time Voice Assistant with Domain Grounding" width="100%"/>
</p>

# Real-Time Voice Assistant for Field Technicians

**[Demo (recorded)](https://ritik650.github.io/grounded-voice/)**: eight spoken questions in three languages, played back at the speed the real app answered them. A synthetic voice asks them. They are examples that the app hears and answers correctly; [the measured results](#measured-results) show how often it does not.

![A question about error E7 answered with the manual page, then the repair steps, then the same question in Hindi](docs/media/demo.gif)

Ask about a fault code out loud, in English, Hindi or Tamil, and hear an answer taken from the service manual. It walks you through a repair step by step, looks up parts, files service tickets, and reads codes from a photo. You can also type, and you can interrupt it.

| Result | | Measured on |
|---|---|---|
| Correct answers, agent | **93%** | 73 answerable questions in three languages |
| Correct answers, plain hybrid search | 89% | the same questions |
| Questions outside the manuals refused | 26 of 26 | the same run |
| Hindi: you stop talking, then first sound / the answer | 1.1 s / 2.7 s | 20 spoken questions, hosted speech |
| Tamil: the same | 1.2 s / 2.9 s | 20 spoken questions, hosted speech |
| English: to the answer | 1.4 s offline, 2.7 s with Gemini | 20 spoken questions |
| Word error rate, English / Hindi / Tamil | 4.6% / 7.4% / 24.4% | FLEURS, 100 clips each, hosted speech |

These are medians. The author wrote the questions and has seen the test results, so expect lower scores on someone else's questions. Details and older numbers are under [Measured results](#measured-results).

| | |
|---|---|
| ![Start page with example questions](docs/media/start.png) | ![Repair steps with a power-off warning](docs/media/steps.png) |
| ![An answer in Hindi](docs/media/hindi.png) | ![An answer in Tamil](docs/media/tamil.png) |
| ![Three codes that share a part, in dark mode](docs/media/dark.png) | <img src="docs/media/phone.png" alt="The page on a phone" width="260"> |

English runs offline on a CPU with no API key. Hindi and Tamil need two hosted services to be usable: Sarvam for speech and Gemini to word the answer. Without them the assistant shows the manual's English text instead of translating repair steps.

```mermaid
graph TD
    Browser["Browser<br/>mic, speaker, photo"]

    subgraph API["FastAPI WebSocket"]
        VAD["Silero VAD<br/>endpointing + barge-in"]
        Pre["Preprocess<br/>high-pass, loudness"]
        Route{"tiny Whisper:<br/>confident English?"}
        EN["base.en"]
        ML["Sarvam, or Whisper small<br/>(fine-tuned for Hindi)<br/>Hindi, Tamil, unsure"]
        Vision["Photo reader<br/>OCR or Gemini"]
        Agent["LangGraph agent"]
        Graph["Manual graph<br/>device, code, cause, part"]
        Search["Hybrid search<br/>multilingual E5 + BM25"]
        Tools["Guided steps, tickets"]
        Check["Gemini words it,<br/>each sentence checked"]
        TTS["Piper or Sarvam<br/>one voice per language"]

        VAD --> Pre --> Route
        Route -->|yes| EN --> Agent
        Route -->|no| ML --> Agent
        Vision --> Agent
        Agent --> Graph --> Check
        Agent --> Tools --> TTS
        Agent --> Search --> Check --> TTS
    end

    Browser --> VAD
    Browser --> Vision
    TTS --> Browser
```

---

## What I built vs. what I used

**Used (pretrained, off the shelf):** Whisper for ASR, Silero for VAD, Piper for TTS, multilingual-E5-small for embeddings, RapidOCR for photos, LangGraph to run the agent. Optional hosted services: Sarvam for Hindi and Tamil speech, Gemini for wording answers and reading photos.

**Trained:** one model. I fine-tuned Whisper `small` on Hindi with LoRA, on a free Kaggle GPU, for offline Hindi. [What it changed](#offline-hindi-a-fine-tuned-whisper) is below. Everything else is used as published.

**Built:** the streaming system around them — the VAD state machine and endpointing, the WebSocket protocol and its concurrency model, barge-in (including the part the obvious implementation gets wrong, below), sentence-level LLM→TTS pipelining, language routing, hybrid retrieval, the manual graph and the agent's routing and self-check, the latency instrumentation, the evaluation harnesses, and the deployment.

---

## Measured results

All numbers below were produced by the harnesses in [eval/](eval) on the machine described under [Test machine](#test-machine). Raw reports are in [eval/reports/](eval/reports).

### Speech recognition: every word error rate, with its dataset and clip count

Lower is better. Brackets are 95% bootstrap intervals. "Offline" runs on your machine; "hosted" sends the audio to Sarvam.

**FLEURS test split, 100 clips per language** (16, 20 and 23 minutes). The language is detected, not given.

| Model | English WER | Hindi WER | Tamil WER | English / Hindi / Tamil CER |
|---|---|---|---|---|
| Offline: Whisper `small` (default) | 6.4% [5.2, 7.7] | 65.6% [58.4, 74.2] | 80.6% [70.2, 96.6] | 2.9% / 30.6% / 28.6% |
| **Offline: Whisper `small`, fine-tuned on Hindi** (used for Hindi only) | - | **27.0%** [24.1, 30.2] | - | - / 10.9% / - |
| Offline: Whisper `large-v3-turbo` | 4.4% [3.4, 5.4] | 32.9% [29.3, 36.5] | 66.7% [63.4, 70.6] | 2.3% / 14.2% / 18.4% |
| Offline: Whisper `base.en` (the live English path) | 8.8% [7.3, 10.3] | - | - | 4.1% / - / - |
| **Hosted: Sarvam `saaras:v4`** | 4.6% [3.6, 5.7] | **7.4%** [6.0, 8.8] | **24.4%** [19.3, 30.8] | 2.4% / 2.3% / 10.2% |

- **Tamil is still the weakest.** Tamil joins words that a reference may write apart, so character error rate (10.2%) is the fairer figure. In 5 of the 100 clips the output is much longer than the reference; the recordings are long too, so the speaker seems to repeat the sentence. They are counted as errors. Without them Tamil WER is 18.4%.
- FLEURS is public, so Sarvam may have trained on it.
- Sarvam accepts 30 s per request, so 1 Hindi and 3 Tamil clips were cut.
- Vowel signs are kept when scoring. Whisper's own basic normaliser deletes them, which makes Indic error rates look lower than they are.

### Offline Hindi: a fine-tuned Whisper

Whisper `small`, fine-tuned with LoRA on the FLEURS Hindi training split (2,115 clips, 6.7 hours). The best of 8 epochs was picked on the dev split. The test clips were used only for scoring, and the three splits share no sentence.

**In the app.** The app's own int8 models and decoder. FLEURS is the same 100 clips and settings as the table above; the rest is the assistant's 20 spoken Hindi questions, on a CPU.

| | Whisper `small` | Fine-tuned |
|---|---|---|
| FLEURS, word error rate | 65.6% [58.4, 74.2] | **27.0%** [24.1, 30.2] |
| FLEURS, character error rate | 30.6% [25.8, 36.5] | **10.9%** [8.6, 13.6] |
| Spoken questions, word error rate | 38.5% [31.1, 47.9] | 30.4% [22.6, 38.6] |
| **Fault codes right / wrong, 20 new questions in a real voice** | 1 / 0 | **14 / 2** |
| The same recordings, word error rate | 127.4% [83.2, 191.2] | 38.9% [30.1, 49.0] |
| Decode time per question, median | **3.8 s** | 6.2 s |
| Memory of all the speech models | **0.6 GB** | 0.9 GB |
| Live app: you stop talking, then the answer, median | **5.5 s** (4.4-6.8) | 6.3 s (5.7-7.7) |

- **Fault codes: 14 of 20 right, 2 wrong, in a real voice.** `small` got 1 right and 0 wrong. One person read 20 new questions into a laptop microphone, using the 19 codes the older questions do not. The rules that read codes ([app/quantities.py](app/quantities.py)) were frozen before the first recording was heard and have not changed since.
- **What went wrong in those 20.** F03 was written "f 0,3" and read as F0, which is in no manual, so the assistant says it does not know. "एसी" in one question was heard as A6, next to a correct E6. A1, E1, E8, U2 and F29 were not recognised as codes. With 20 questions and one speaker, take 14 of 20 as a rough figure: the 95% interval is 48-85%.
- **The older ten codes are not a score.** The fine-tuned model usually hears a code but joins it up ("ईसात" for E7), so joined codes are read too, and so are English numbers ("एफ ट्वेंटी सिक्स" for F26). The first of those rules were written from these ten synthetic-voice codes, on which it now gets 8 right and 1 wrong.
- **The rule does not touch ordinary text.** It changed nothing in the 418 FLEURS test sentences, in what either model wrote for them, in the 2,780 lines of the three FLEURS transcript files, or in a list of 7,047 Hindi words and word pieces.
- **F60 is sometimes heard as F6.** The washer has both F06 and F60, so a spoken F6 is now answered with "Do you mean F06, blocked drum?". After a no it offers F60. It does not ask you to say the code again, because it would be misheard again. Both codes are also buttons. A typed F6 still means F06.
- **It is slower because two models listen.** Fine-tuning damaged the model's sense of language: it takes 54 of 100 Tamil clips for another language. So `small` still decides the language, and then the fine-tuned model starts again from the audio.
- On Windows each speech model also sets aside about 2 GB of swap space that it does not use.
- Except for the recorded codes, the spoken questions are read by a synthetic voice, and FLEURS is read speech from clean recordings. Neither is a technician next to a running machine.

**On Kaggle.** The notebook compares the two models with plain greedy decoding, half precision and the language fixed to Hindi. These numbers are not comparable with the app's.

| | Before | After |
|---|---|---|
| Full test split, 418 clips: WER | 82.4% [73.5, 92.9] | 25.5% [24.3, 26.7] |
| Full test split: CER | 48.4% [41.5, 56.2] | 9.2% [8.5, 9.8] |
| First 100 clips: WER | 82.1% [64.8, 102.8] | 25.7% [23.1, 28.6] |
| Fault codes right / wrong, of 10, before joined codes were read | 0 / 0 | 3 / 1 |

The "before" figure is higher here than in the app because plain decoding lets the old model repeat itself. On one 13-word sentence it wrote 148 words. The fixed language makes no difference: the app also detected Hindi on all 100 clips.

**The model downloads by itself** (245 MB) the first time the app starts, like the other models, and it is in the Docker image. It is public on Hugging Face: [Ritik1825/whisper-small-hi](https://huggingface.co/Ritik1825/whisper-small-hi). The app is pinned to one published commit, so a later upload cannot change what it hears. If the download fails, `small` does Hindi and the app still starts. To make the model yourself, run [training/whisper_hindi_lora.ipynb](training/whisper_hindi_lora.ipynb) on Kaggle, then `python training/merge_hindi.py whisper-hindi-lora.zip`, and set `ASR_HINDI_MODEL=models/whisper-small-hi`.

Reports: [Kaggle](eval/reports/kaggle-whisper-small-hi.json), [training log](eval/reports/kaggle-training-log.jsonl), [FLEURS](eval/reports/fleurs-small-hi.json), spoken questions [before](eval/reports/spoken-hindi-small.json) and [after](eval/reports/spoken-hindi-finetuned.json), recorded codes [before](eval/reports/recorded-codes-small.json) and [after](eval/reports/recorded-codes-finetuned.json). The recordings themselves are not published. Reproduce: `python -m eval.multilingual_wer --model Ritik1825/whisper-small-hi --languages hi` and `python -m eval.spoken_codes`.

### English on two datasets

**Why English was 3.3% before and 6.4% here.** The two figures use different recordings and different models. Running both models on both sets separates the causes:

| English WER | LibriSpeech test-clean, 300 clips | FLEURS English test, 100 clips |
|---|---|---|
| `base.en` (the live English path) | 3.4% [2.9, 4.0] | 8.8% [7.3, 10.3] |
| `small` | 2.6% [2.1, 3.1] | 6.4% [5.2, 7.7] |

On either model the error rate on FLEURS is about 2.5 times higher. Recognition itself did not get worse. The 6.4% is also `small`, while live English uses the faster `base.en`, so 8.8% is the figure to expect on speech like FLEURS. (The original 3.3% used a slightly different text normaliser; with it, `base.en` still scores 3.3% here.)

### Response time, 20 spoken questions per language

Median and range in milliseconds, counted from the last word spoken. "First sound" is any audio. In Hindi and Tamil that is usually a short "checking the manual" line, kept ready in memory. "The answer" is when the answer itself is heard.

| 26 December 2026, Sarvam + Gemini | First sound | The answer | Before: first sound and answer |
|---|---|---|---|
| **Hindi** | **1092** (934-1637) | **2687** (2085-18991) | 3950 (2453-5441) |
| **Tamil** | **1184** (948-1559) | **2922** (2323-12748) | 3980 (2434-54524) |
| English, Gemini | 2712 (1793-4090) | the same | 2006 (1391-2352) |

- **Hindi and Tamil answers come 1.1-1.3 s sooner** because Sarvam's speech is now played as it arrives. Its first audio takes 0.27 s instead of 1.24 s (medians of 9 requests).
- **English with Gemini was slower than before.** Gemini's own first sentence took 1310 ms against 725 ms in the earlier run. English speech is local and did not change.
- **The slowest turns are Gemini timeouts,** which hit 4 calls in 60 turns. The 19 s Hindi turn had a slow translation and then a timeout. Calls were cut off after 10 s then. The limit is now 4 s for a call and 6 s for all the calls of a turn, after which the manual's own text is used. These figures have not been measured again since.
- An earlier run the same day was thrown away: Gemini took up to 30 s to answer a one-word prompt, and 10 turns timed out.

Where the time goes, medians in ms:

| Stage | Hindi | Tamil | English, Gemini |
|---|---|---|---|
| Speech recognition | 493 | 522 | 433 |
| Finding the answer (Hindi and Tamil: with a Gemini translation when there is no fault code) | 554 | 793 | 24 |
| Gemini, first sentence | 860 | 701 | 1310 |

**Offline, from the earlier run.** The English and Tamil paths have not changed since. The Hindi row is Whisper `small`. With the fine-tuned model Hindi takes about 0.9 s longer: 6.3 s after you stop, against 5.5 s for `small` on the same, busier, day ([report](eval/reports/latency-offline-hindi.json)).

| | After you stop | After the endpoint |
|---|---|---|
| English, first version | 2950 (2429-3620) | 2354 (1835-3028) |
| **English** | **1366** (789-2296) | **784** (205-1715) |
| Hindi (English text after a short notice) | 3929 (3427-5993) | 3322 (2825-5413) |
| Tamil (English text after a short notice) | 3870 (3465-4286) | 3275 (2844-3691) |

"After the endpoint" counts from the server deciding you have finished, about 600 ms after you stop. Older versions of this page quoted it. On that clock the new figures are 494 / 2100 ms for Hindi (first sound / answer), 566 / 2322 ms for Tamil and 2118 ms for English.

What made English faster than the first version: decoding starts during the closing pause, `base.en` encodes a 20 s window instead of 30 s, and Piper runs on fewer threads. The hosted rows use `gemini-3.1-flash-lite`.

Reproduce: `python -m eval.live_latency`

### Decode time per spoken question (CPU, clips of about 3 s)

| | English | Hindi | Tamil |
|---|---|---|---|
| Whisper small for everything | 3.1 s | 3.4 s | 3.3 s |
| **Routed (what runs)** | **1.3 s** | 4.2 s | 4.1 s |

The fine-tuned Hindi model came later and is not in this table; its times are [above](#offline-hindi-a-fine-tuned-whisper).

`tiny` decides whether the speech is English, and only a verdict of 99.5% or more takes the fast `base.en` path. On 100 FLEURS clips per language, cut to 3 s, that kept 99 of the English clips and let no Hindi or Tamil through. (At the earlier 97% it let 2 Tamil clips through.) The price is slower Hindi and Tamil turns. These runs were minutes apart on a laptop, so treat differences under a second as noise.

### Noise, with and without preprocessing

FLEURS English test, 100 clips, Whisper `small`, offline.

![WER against noise level for three preprocessing modes](docs/noise-wer.svg)

| WER | Clean | 20 dB | 10 dB | 5 dB |
|---|---|---|---|---|
| Voices, no preprocessing | 6.4% | 7.0% | 10.3% | 17.3% |
| Voices, high-pass + loudness (default) | 6.2% | 6.9% | 10.2% | 17.3% |
| Voices, + denoising | 6.4% | 6.4% | 11.1% | 20.3% |
| Fan, no preprocessing | 6.4% | 6.9% | 12.9% | 22.6% |
| Fan, high-pass + loudness (default) | 6.2% | 7.1% | 12.6% | 21.9% |
| Fan, + denoising | 6.4% | 6.8% | 11.9% | 22.0% |

Preprocessing barely matters: every difference is inside the error bars. Denoising raises the signal-to-noise ratio by 3-4 dB on fan noise, yet Whisper gains little from it, and with background voices it tends to hurt. It is therefore off by default.

### Retrieval ablation with Gemini writing every answer (99 questions)

Each method finds passages; `gemini-3.5-flash-lite` words the answer from them; `gemini-3.1-flash-lite` judges it. When Gemini is rate limited the run waits and asks again. It never falls back to the extractive answer.

| Method | Correct, all 73 answerable | Single | Multi-hop | Hindi | Tamil | Faithful | Out-of-KB refused | Wrongly refused |
|---|---|---|---|---|---|---|---|---|
| Dense | 79% | 80% | 70% | 93% | 79% | 98.3% | 100% | 11% |
| BM25 | 62% | 80% | 85% | 29% | 29% | 98.5% | 100% | 32% |
| Hybrid | 89% | 84% | 90% | 100% | 86% | 100% | 100% | 4% |
| Graph only | 45% | 36% | 80% | 29% | 29% | 97.2% | 100% | 51% |
| **Agentic** | **93%** | 84% | **100%** | 100% | **93%** | 99.2% | 100% | **1%** |

"Correct" means the answer agrees with the manual and states every fact on a list. "Faithful" is the share of an answer's claims that the retrieved passages support; refusals make no claims and are left out.

**What changed since the last version of this table.** Two things, so they are shown apart:

| Correct, all 73 | Old prompt, old scoring | Old prompt, new scoring | New prompt, new scoring |
|---|---|---|---|
| Dense | 51% | 60% | 79% |
| BM25 | 38% | 44% | 62% |
| Hybrid | 58% | 66% | 89% |
| Graph only | 27% | 36% | 45% |
| Agentic | 85% | 93% | 93% |

- **New prompt:** Gemini is told it may combine facts from several passages. Before, it refused 13 of 20 multi-hop questions for hybrid with every needed section in front of it. Hybrid now gets 90% of them, up from 20%.
- **New scoring:** code looks for the listed facts, because the judge had failed answers that contained them word for word. Clear synonyms count, such as "too many suds" for "foam" or a fault's title for its code. The judge decides those once per question with every method's reply side by side.

How to read this fairly:

- **The agent's lead fell from 27 points to 4,** which is 3 questions out of 73. Most of the old gap was the prompt holding the plain methods back. **The agent's own gain is all scoring;** the new prompt did not raise its total.
- **The agent got one Tamil question wrong that it had right before** (`tamil-ta-12`, now a refusal).
- **The scoring rules were written after reading the old test misses.** They were not adjusted to raise a method, but this is not a blind test. The prompt was checked only on the 28 development questions, which contain no multi-hop questions, so they could show harm and not benefit.
- **The remaining agentic misses** are four incomplete answers (a listed cause, step or number left out) and that refusal.
- One of dense's passes, `single-en-03`, looks generous: the reply mentions the air passage and not the filter.

The old rows in full, with the replies, are in [rag-gemini-v1.json](eval/reports/rag-gemini-v1.json), and the new ones in [rag-gemini.json](eval/reports/rag-gemini.json).

Reproduce: `python -m eval.llm_ablation`

### The same ablation, offline

No language model: the reply is composed from the manual's fields. "Answered" is a word match, so it is not comparable with "correct" above.

| Method | Recall@5 single | Recall@5 multi-hop | Recall@5 Hindi | Recall@5 Tamil | Answered single | Answered multi-hop | Out-of-KB refused | Wrongly refused |
|---|---|---|---|---|---|---|---|---|
| Dense | 95% | 93% | 88% | 74% | 72% | 5% | 81% | 48% |
| BM25 | 93% | 99% | 29% | 29% | 72% | 15% | 81% | 53% |
| Hybrid | **99%** | 99% | **95%** | **81%** | 76% | 15% | 81% | 48% |
| Graph only | 40% | **100%** | 29% | 29% | 36% | **100%** | **100%** | 47% |
| **Agentic (default)** | 91% | **100%** | 81% | 64% | **80%** | **100%** | 81% | **11%** |
| Agentic, with the removed translation model | 91% | 100% | 83% | 90% | 80% | 100% | 88% | 7% |

- **Removing the non-commercial translation model made offline Tamil worse:** recall fell from 90% to 64%. With Gemini on, it is 98%.
- **The questions, the manual summaries and the rules have the same author.** Expect lower numbers on questions written by someone else.
- **The refusal thresholds were tuned for the agent,** on 28 separate development questions, only 8 of them in Hindi or Tamil.
- The last row was measured before unsourced claims were removed from the manuals, which also changed the expected answer of 3 questions.

Reproduce: `python -m eval.rag_eval`, `python -m eval.multilingual_wer --model small`, `python -m eval.noise_eval`, `python -m eval.asr_latency --models routed,small`

The numbers for the first, English-only version are in [docs/original-build.md](docs/original-build.md).

---

## Three things that were not obvious

**1. Silero VAD silently returns nothing without a context window.** The ONNX graph needs the last 64 samples of the previous window prepended to the current one (576 samples, not 512). Its input dimension is dynamic, so feeding a bare 512-sample window raises no error — it just returns near-zero probability for everything, and the assistant never hears you. Measured on clear speech: mean p = 0.002 without the context, **0.970** with it. ([app/vad.py](app/vad.py))

**2. Cancelling the generator does not implement barge-in.** TTS runs ~8× faster than real time, so the server finishes *sending* a reply long before the user finishes *hearing* it. By the time someone talks over the assistant there is usually nothing left to cancel and several seconds of audio are still queued in the browser. The server has to track how much audio it sent and when, infer that playback is probably still going, and tell the client to flush its own queue. ([app/server.py](app/server.py), `barge_in`)

**3. Splitting text into sentences before TTS buys nothing on its own.** Piper's `synthesize()` already yields audio sentence by sentence — first frame at ~76 ms whether the text is passed whole or pre-split. The sentence-level pipeline earns its place by overlapping TTS with a *slow* generator (a hosted LLM streaming tokens over a network), not by making Piper faster. The test asserts that property against a deliberately slow backend rather than racing two similar TTS calls.

---

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_models.py                    # every model, ~2 GB
uvicorn app.server:app --port 8000
```

Open http://localhost:8000, click **Start**, and talk. Startup takes a while before the server reports healthy: it ingests the knowledge base and warms every model first, because ONNX Runtime's first inference costs ~7.7 s for Piper alone and no user should pay that on their first question.

**Use headphones, or leave `echoCancellation` on.** Without one or the other the mic hears the assistant through the speakers, the VAD fires, and it interrupts itself in a loop.

Docker:

```bash
docker compose up --build        # app on :8000, Qdrant on :6333
```

Every model is baked into the image. The image was 3.8 GB on disk and 1.4 GB to download before the Hindi model added about 0.25 GB. It has been tested in Chrome with spoken English and Hindi and a photo, both offline and with the hosted services. Add `LLM_BACKEND=gemini`, `ASR_ENGINE=sarvam`, `TTS_ENGINE=sarvam` and the two keys to `.env` for the hosted setup.

### Sharing it

[Dockerfile.hosted](Dockerfile.hosted) builds a 0.9 GB image with no local speech model: Sarvam does all the speech. On one CPU it is ready 11 s after it starts. To show the real app to someone, `scripts/share_live.ps1` runs it here behind a temporary link. [docs/deploy.md](docs/deploy.md) covers both, and how the recorded demo is made.

### Other entry points

```bash
# Batch turn: audio file in, spoken answer out.
# No recording handy? Make one: python scripts/make_sample.py "what does error E7 mean on the Daikin"
curl -F file=@data/samples/question.wav http://localhost:8000/chat/wav -o answer.wav

# Watch the streaming protocol without a browser (also tests barge-in)
python scripts/ws_probe.py --barge-in

# Live latency percentiles
curl "http://localhost:8000/metrics?format=markdown"
```

---

## Configuration

Everything is in [app/config.py](app/config.py) and overridable by environment variable or `.env` (see [.env.example](.env.example)).

| Setting | Default | Notes |
|---|---|---|
| `LLM_BACKEND` | `extractive` | `extractive` \| `gemini` \| `ollama` |
| `ASR_MODEL_SIZE` | `small` | must be multilingual; see the WER table |
| `ASR_HINDI_MODEL` | `Ritik1825/whisper-small-hi@343c596...` | the fine-tuned model for offline Hindi, as `owner/model@commit` or a folder; empty disables it |
| `ASR_ROUTER_THRESHOLD` | `0.995` | how sure `tiny` must be before the English-only model is used |
| `ASR_ENGLISH_MODEL` | `base.en` | fast path for confident English; empty disables it |
| `ASR_ENGINE`, `TTS_ENGINE` | `whisper`, `auto` | `sarvam` uses the hosted models for Hindi and Tamil (needs `SARVAM_API_KEY`); confident English stays local |
| `SUPPORTED_LANGUAGES` | `en,hi,ta` | detection chooses only among these |
| `AUDIO_PREPROCESS` | `normalize` | `off` \| `normalize` \| `denoise` |
| `ASR_MIN_LOGPROB`, `ASR_MAX_NO_SPEECH` | `-1.0`, `0.6` | beyond these it asks you to repeat |
| `MIN_SIMILARITY`, `MIN_SIMILARITY_INDIC` | `0.84`, `0.81` | below this it says it does not know; the second is for Hindi and Tamil searched untranslated |
| `QDRANT_URL` | `:memory:` | or `http://localhost:6333` to persist |
| `VAD_MIN_SILENCE_MS` | `600` | end-of-utterance hangover; raise if it cuts you off |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | see the Gemini notes below |
| `GEMINI_TIMEOUT_S`, `TURN_TIMEOUT_S` | `4`, `6` | seconds for one Gemini call, and for all calls of one turn; after either, the manual's own text is used |
| `GEMINI_THINKING_BUDGET` | `0` | 0 disables thinking (halves latency); -1 model default |
| `CONVERSATION_MEMORY_TURNS` | `3` | follow-up context per session; 0 disables |
| `DEBUG_RETRIEVAL` | `false` | log transcript + retrieved chunks per query |
| `TTS_LENGTH_SCALE` | `1.0` | `<1` speaks faster |
| `HOSTED_ONLY` | `false` | for a small server: Sarvam does all the speech, and no local speech model is loaded |
| `QUESTIONS_PER_VISITOR`, `QUESTIONS_PER_DAY` | `0`, `0` | daily limits, reset at midnight in India; 0 means none |
| `QUESTION_COUNTS_PATH` | `data/question-counts.json` | where those counts are kept between restarts |
| `IDLE_CLOSE_S` | `0` | close a connection after this many seconds without a question; 0 means never |

### Diagnosing a wrong answer

A wrong spoken answer has three causes that are indistinguishable from the outside: ASR misheard the question, retrieval missed the passage, or the model ignored a passage it was given. `DEBUG_RETRIEVAL=true` prints all three inputs per turn. This example, and the Gemini and memory examples below, come from the earlier version's internet-provider knowledge base:

```
[retrieval] transcript: 'my router light is blinking amber'
  1. rrf=1.0000  troubleshooting.md  ## No connection at all First, check whether the router...
  2. rrf=0.5833  troubleshooting.md  Faults can be reported in the account portal or by calling...
  3. rrf=0.5333  troubleshooting.md  Run a speed test from a device connected by ethernet cable...
```

Read it top down. If the transcript is wrong, it is an ASR problem — try `ASR_ENGLISH_MODEL=small.en` for English or `ASR_MODEL_SIZE=large-v3-turbo` for Hindi and Tamil. If the transcript is right but the passage you expected is absent, it is retrieval — check chunking and the KB wording. If the right passage is sitting at rank 1 and the answer still ignored it, it is generation — switch backend or adjust the prompt.

Scores are Reciprocal Rank Fusion scores, not similarities: comparable *within* a query, meaningless as an absolute threshold across queries. A query the KB cannot answer shows up as a flat, low spread (the out-of-domain "what is the capital of France" tops out at 0.5000 here) rather than as a zero.

### The three LLM backends

`extractive` is the default so that the pipeline, the tests, and the latency numbers all run with no API key, no network, and no variance between runs. It ranks sentences from the retrieved passages and returns the best one or two verbatim. It therefore cannot hallucinate — every word it says came from the knowledge base — and it cannot paraphrase, combine two facts, or answer anything the KB does not state almost literally.

Its failure mode is lexical. Asked *"what are your support hours"* it answers *"Emergency outage support runs 24 hours a day"*, because that sentence contains both "support" and "hours" while the correct one ("Phone and chat support run from 7 a.m. to 11 p.m.") contains neither word in the queried form.

**`gemini` fixes exactly that.** Same question, same retrieved context, live:
> Phone and chat support are available from seven a.m. to eleven p.m. local time, seven days a week, and emergency outage support is available twenty-four hours a day.

It also still refuses out-of-KB questions ("I do not have that information"), so grounding survives the upgrade. Setup:

```bash
pip install -r requirements-llm.txt
echo "LLM_BACKEND=gemini"      >> .env
echo "GEMINI_API_KEY=your-key" >> .env      # .env is gitignored
```

Two things about Gemini that cost real latency and are handled in code:

- **Model naming moved on.** `gemini-2.0-flash` is shut down, and `gemini-2.5-flash` now returns 404 for new keys — *"no longer available to new users"*. The default is `gemini-3.5-flash-lite`; `GEMINI_MODEL` changes it without touching code.
- **Thinking is on by default and doubles latency.** Measured time-to-first-token on the free tier: `gemini-3.5-flash` 2390 ms with thinking, **850 ms** with `thinking_budget=0`; `gemini-3.5-flash-lite` **730 ms**; `gemini-3.6-flash` 2860 ms. There is nothing to reason about when reading one sentence out of retrieved context, so `GEMINI_THINKING_BUDGET` defaults to 0. Models that reject the parameter (3.6-flash, 3.5-flash-lite) are detected on first use and retried without it, once per process.

Free-tier Gemini has a low requests-per-minute ceiling, so **a 429 mid-conversation is expected, not exceptional**. Any hosted-backend failure — rate limit, DNS, timeout — degrades that single turn to the manual's own text and logs why; the WebSocket session survives. If tokens were already being spoken when the failure hit, the turn is truncated rather than restarted, because substituting a different answer would have the assistant contradict itself mid-sentence.

Budget roughly **+0.7–0.9 s** on top of the ~1 s local pipeline when using Gemini. The hosted call is then the largest single stage.

### Conversation memory

Spoken follow-ups are short and referential, so each turn carries the last `CONVERSATION_MEMORY_TURNS` exchanges (default 3) into the next prompt. Live, with `gemini-3.5-flash-lite`:

| | *"tell me about the starter plan"* → *"how much is it"* |
|---|---|
| Memory on | "The Starter plan costs thirty dollars a month." |
| Memory off | "I do not have that information." |

Three properties worth knowing:

- **Memory is per WebSocket session**, held on the `Session` object, never at module scope — two simultaneous callers cannot see each other's turns. Closing the socket forgets everything; so does the protocol's `{"type": "reset"}`.
- **It is bounded** by a `deque(maxlen=N)`, so a long conversation cannot grow the prompt without limit. Each stored turn is also length-capped.
- **History is framed as reference-resolution only**, not as a source of facts. Without that instruction the model starts treating its own earlier answers as evidence and re-asserts facts that have since dropped out of the retrieved context — which is precisely the grounding failure the retrieval layer exists to prevent.

The agent also remembers the fault being discussed, so *"which part do I order?"* is rewritten to name the device and code before anything is looked up. This works without a language model.

### The agent

Each turn runs a small LangGraph state machine ([app/agent.py](app/agent.py)):

| Route | Trigger | What happens |
|---|---|---|
| lookup | a fault code, or "which codes need part X" | graph traversal |
| guide | "walk me through it", then next / repeat / back / stop | one step at a time, position kept per session |
| ticket | "create a service ticket" | appended to `data/tickets.jsonl`, a stand-in for a real ticketing API |
| confirm | a spoken code that sounds like another on the same device (F6 for F06 or F60) | asks "do you mean F06, blocked drum?", and offers the other after a no |
| clarify | a code two devices share (F3 and F03 sound the same), or a code that was misheard | asks which device, or asks you to repeat it |
| search | anything else | hybrid search, retried more widely if empty |
| refuse | an unknown brand or code, or nothing close enough | says it does not know |

Routing is rules rather than an LLM call: every trigger is concrete, it costs a few milliseconds, and it works offline. With Gemini on, it words the answer from the sections the agent found. Generated answers go through a self-check before they are spoken. Every number and code must appear in the retrieved text, and so must half of the content words in English. If the first sentence is unsupported, the manual's own text is used instead; when there is none, one wider search follows, then a refusal. For Hindi and Tamil only codes, and numbers written as digits, can be checked.

### Photos

The page's **Send photo** button reads a code or model number from a display or label and asks the agent about it. Without a key it uses local OCR, which reads printed and on-screen text but not seven-segment displays or blinking lights. With `GEMINI_API_KEY` set the photo is sent to Gemini. Both have been tested on rendered labels, not yet on real photographs: `python -m eval.photo_eval data/photos` runs a folder of them.

### Page references

Every fault and every repair step carries the page of the official manual it came from, and the page shows a link that opens the PDF there. `python -m eval.check_sources` downloads the manuals and checks that each cited page exists and contains the code and numbers quoted from it. It cannot judge wording; that was done by hand. Claims with no page behind them were deleted.

---

## Design notes

**Torch-free by construction.** faster-whisper runs on CTranslate2; Silero VAD, Piper, and the embedding models run on ONNX Runtime. Nothing in the stack needs PyTorch, which keeps several gigabytes out of the image and cuts cold start substantially. This is why the code talks to Silero's ONNX graph directly instead of using the `silero-vad` package, which pulls in torch + torchaudio (~2.5 GB) to wrap a 2 MB file, and why embeddings come from `fastembed` rather than `sentence-transformers`.

**Retrieval is hybrid.** Voice queries arrive through ASR, so they carry transcription noise and conversational phrasing while the KB is written in documentation register. Dense embeddings bridge that paraphrase gap; BM25 catches the exact identifiers — fault codes, model numbers — that dense vectors blur. Reciprocal Rank Fusion merges the two rankings without needing a calibrated score mapping between them.

**Grounding starts at ASR, not at the LLM.** The KB's proper nouns are extracted and passed to Whisper as an `initial_prompt`. If ASR writes "a roar of bank" for "Aurora Bank", no amount of retrieval quality recovers that turn. The worst LibriSpeech utterances in the eval above are all proper nouns, which is the same failure in the open domain.

**Receiving and responding are separate tasks.** If the socket loop blocked while a reply was being spoken, the server would be deaf during exactly the window in which a user is most likely to interrupt. Model calls are blocking C extensions, so they run in the executor and the response thread checks a cancel flag between audio frames — which bounds barge-in reaction to one frame (~200 ms).

---

## Testing

```bash
pytest tests/ -v          # 376 tests, a few minutes
ruff check app eval tests scripts
```

The suite covers the parts that are wrong in a naive implementation rather than the parts that are easy to assert: that the VAD ignores room tone but not speech, that it does not split one sentence at its internal pauses, that segmentation is identical whether audio arrives in 100-sample or 5000-sample chunks, that a hard-wrapped markdown sentence is not truncated mid-answer, that the extractive backend never emits a word absent from its context, and that barge-in fires when the server has already finished sending but the client is still playing.

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) lints, runs the suite, gates on a synthetic-speech WER threshold, builds both images, and health-checks the containers. The synthetic gate is a regression check, not an accuracy claim — TTS speech is unrealistically clean, and the honest accuracy number is the LibriSpeech one.

---

## Limitations

- **Hindi and Tamil need the hosted services.** Offline Hindi gets about one word in four wrong with the fine-tuned model (27.0% WER; 65.6% without it) and misses or mishears about 3 fault codes in 10. Offline Tamil gets most words wrong (80.6%). Offline answers are the manual's English text after a short notice. Machine-translated repair steps were removed because they were sometimes wrong, and the translation model's licence was non-commercial.
- **The default answer backend is extractive**, with the lexical failure mode shown above. Use Gemini or Ollama for answer quality.
- **For Hindi and Tamil the self-check covers only codes, and numbers written as digits.** A wrongly worded sentence, or a quantity written in words, can get through.
- **Photos have not been tested on real devices**, only on rendered labels.
- **All 99 test questions were written by the author.** A blank set of 30 for someone else to fill in is in [eval/questions/](eval/questions); it must never be used for tuning.
- **Text appears while you speak only for clear English,** which is recognised on this computer, and it switches itself off on slower CPUs, often including the test machine. Hindi and Tamil appear when you stop.
- **No order numbers.** The manuals name the part but give no catalogue number, so neither does the assistant.
- **Barge-in depends on echo cancellation.** No server-side AEC; the browser's `echoCancellation` or headphones do that job.
- **Whisper is not a streaming model.** Partial transcripts are re-decodes of the growing buffer, so earlier words can be rewritten as more audio arrives. Only the endpointed final transcript drives an answer.
- **One worker.** Each worker loads its own copy of every model, and a WebSocket session is pinned to the worker that accepted it. Scaling means more containers, not more workers.

## Test machine

Windows 11, Python 3.13, CPU only for the app and all latency figures. The FLEURS and noise accuracy runs used an RTX 3050 with the same models in int8_float16. Numbers on a GPU or a different CPU will differ; rerun the harnesses rather than quoting these.

## Knowledge base

[data/kb/](data/kb) covers three devices: Daikin FTK-B air conditioners, Whirlpool WFW3090 and WFW5090 washers, and the TP-Link Archer C6 router. The text restates facts from the manufacturers' public manuals, linked at the top of each file, and covers a selection of their fault codes. It is not affiliated with or endorsed by them.

To add a device, follow the same layout (`Device:`, `Models:`, then a `##` section per fault with Meaning, Causes, Steps and Parts) and it joins the graph on restart. Ordinary `.md` and `.txt` files are indexed for search only.
