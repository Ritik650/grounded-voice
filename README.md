<p align="center">
  <img src="./grounded-voice-banner.svg" alt="Real-Time Voice Assistant with Domain Grounding" width="100%"/>
</p>

# Real-Time Voice Assistant for Field Technicians

Ask about a fault code out loud, in English, Hindi or Tamil, and hear an answer taken from the service manual. It walks you through a repair step by step, looks up parts, files service tickets, and reads codes from a photo.

English runs offline on a CPU with no API key. Hindi and Tamil need two hosted services to be usable: Sarvam for speech and Gemini to word the answer. Without them the assistant shows the manual's English text instead of translating repair steps.

```mermaid
graph TD
    Browser["Browser<br/>mic, speaker, photo"]

    subgraph API["FastAPI WebSocket"]
        VAD["Silero VAD<br/>endpointing + barge-in"]
        Pre["Preprocess<br/>high-pass, loudness"]
        Route{"tiny Whisper:<br/>confident English?"}
        EN["base.en"]
        ML["Sarvam, or Whisper small<br/>Hindi, Tamil, unsure"]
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

**Used (pretrained, off the shelf):** Whisper for ASR, Silero for VAD, Piper for TTS, multilingual-E5-small for embeddings, RapidOCR for photos, LangGraph to run the agent. Optional hosted services: Sarvam for Hindi and Tamil speech, Gemini for wording answers and reading photos. I did not train or fine-tune any of the models.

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
| Offline: Whisper `large-v3-turbo` | 4.4% [3.4, 5.4] | 32.9% [29.3, 36.5] | 66.7% [63.4, 70.6] | 2.3% / 14.2% / 18.4% |
| Offline: Whisper `base.en` (the live English path) | 8.8% [7.3, 10.3] | - | - | 4.1% / - / - |
| **Hosted: Sarvam `saaras:v4`** | 4.6% [3.6, 5.7] | **7.4%** [6.0, 8.8] | **24.4%** [19.3, 30.8] | 2.4% / 2.3% / 10.2% |

- **Tamil is still the weakest.** Tamil joins words that a reference may write apart, so character error rate (10.2%) is the fairer figure. In 5 of the 100 clips the output is much longer than the reference; the recordings are long too, so the speaker seems to repeat the sentence. They are counted as errors. Without them Tamil WER is 18.4%.
- FLEURS is public, so Sarvam may have trained on it.
- Sarvam accepts 30 s per request, so 1 Hindi and 3 Tamil clips were cut.
- Vowel signs are kept when scoring. Whisper's own basic normaliser deletes them, which makes Indic error rates look lower than they are.

**Why English was 3.3% before and 6.4% here.** The two figures use different recordings and different models. Running both models on both sets separates the causes:

| English WER | LibriSpeech test-clean, 300 clips | FLEURS English test, 100 clips |
|---|---|---|
| `base.en` (the live English path) | 3.4% [2.9, 4.0] | 8.8% [7.3, 10.3] |
| `small` | 2.6% [2.1, 3.1] | 6.4% [5.2, 7.7] |

On either model the error rate on FLEURS is about 2.5 times higher. Recognition itself did not get worse. The 6.4% is also `small`, while live English uses the faster `base.en`, so 8.8% is the figure to expect on speech like FLEURS. (The original 3.3% used a slightly different text normaliser; with it, `base.en` still scores 3.3% here.)

### Response time, 20 spoken questions per language

Median and range in milliseconds, all measured on the same laptop on the same night. "After you stop" counts from the last word spoken. "After the endpoint" counts from the server deciding you have finished, about 600 ms later; it is the figure older versions of this page quoted. Both are given because this version starts work during that pause, which flatters the second.

| | After the endpoint | After you stop |
|---|---|---|
| `main`, English (offline) | 2354 (1835-3028) | 2950 (2429-3620) |
| **English, offline** | **784** (205-1715) | **1366** (789-2296) |
| Hindi, offline (English text after a short notice) | 3322 (2825-5413) | 3929 (3427-5993) |
| Tamil, offline (English text after a short notice) | 3275 (2844-3691) | 3870 (3465-4286) |
| English, Gemini | 1406 (811-1771) | 2006 (1391-2352) |
| Hindi, Sarvam + Gemini | 3364 (1854-4840) | 3950 (2453-5441) |
| Tamil, Sarvam + Gemini | 3384 (1833-53914) | 3980 (2434-54524) |

`main` was quoted at 981 ms, from 6 questions. That does not reproduce here: with 20 questions of its own knowledge base it takes 2354 ms, so compare against that row.

Where the time goes, medians in ms, first audio only:

| Stage | `main` English | English offline | Hindi offline | Tamil offline | English Gemini | Hindi hosted | Tamil hosted |
|---|---|---|---|---|---|---|---|
| Speech recognition | 1042 | 476 | 3044 | 2950 | 415 | 657 | 687 |
| ...of which after the endpoint | 1042 | 392 | 2892 | 2858 | 303 | 581 | 612 |
| Finding the answer | 29 | 30 | 29 | 31 | 27 | 724 | 746 |
| Gemini, first sentence | - | - | - | - | 725 | 806 | 796 |

The rest is speech synthesis. What made English faster: decoding starts during the closing pause, `base.en` encodes a 20 s window instead of 30 s, and Piper runs on fewer threads.

- **The 54 s Tamil turn** was one Gemini call that stalled. Calls are now cut off after 10 s and the manual's own text is used.
- For Hindi and Tamil, "finding the answer" includes a Gemini translation of the question when it contains no fault code.
- The hosted rows used `gemini-3.1-flash-lite`. The default `gemini-3.5-flash-lite` was slower that night: 3404 ms (816-5466) for English. It then ran out of its 500 free requests a day, so its Hindi and Tamil figures were discarded.

Reproduce: `python -m eval.live_latency`

### Decode time per spoken question (CPU, clips of about 3 s)

| | English | Hindi | Tamil |
|---|---|---|---|
| Whisper small for everything | 3.1 s | 3.4 s | 3.3 s |
| **Routed (what runs)** | **1.3 s** | 4.2 s | 4.1 s |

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
| Dense | 51% | 56% | 20% | 71% | 64% | 96.3% | 100% | 33% |
| BM25 | 38% | 68% | 15% | 29% | 29% | 96.8% | 100% | 49% |
| Hybrid | 58% | **68%** | 20% | 79% | 71% | 92.7% | 100% | 25% |
| Graph only | 27% | 20% | 35% | 29% | 29% | 98.2% | 100% | 62% |
| **Agentic** | **85%** | 64% | **100%** | **93%** | **93%** | **98.4%** | 100% (25 of 25) | **1%** |
| Agentic, before the fixes below | 79% | 64% | 80% | 93% | 93% | 96.9% | 96% | 7% |

"Correct" means the answer agrees with the manual and states every fact on a list. "Faithful" is the share of an answer's claims that the retrieved passages support; refusals make no claims and are left out.

**Who wrote the answers.** Gemini wrote 99 of 99 for dense and hybrid, 66 for BM25 and 39 for graph; in the remaining 33 and 60 nothing was found, so the reply was a refusal with no model involved. For the agent:

| Agentic replies | Count |
|---|---|
| Written by Gemini | 81 |
| Gemini's answer rejected by the self-check, manual text used | 8 |
| Rule-based reply, such as an unknown brand | 9 |
| Not run: the daily quota ended first (an out-of-KB question) | 1 |

How to read this fairly:

- **The agentic row was improved after seeing these questions.** The first run exposed two bugs. Gemini refused questions the graph had already answered when a model number was not in the passage, and "how do I fix a cracked phone screen" started the router's reset steps. Both rows are shown. Only questions nobody has tuned on can confirm the gain.
- **The judge is strict about the fact list.** I read all 11 agentic misses. Six are right answers that left out a listed word, such as "ice" for "icing". Four are incomplete: one omits the cause, three name one of several possible faults. One is a wrong refusal.
- **Hybrid beats the agent on single-fact questions** (68% against 64%), though that is one question out of 25.
- Search finds the multi-hop passages (93-99% recall) but Gemini still answers only 15-20% of those questions from them. Joining sections is what the graph adds.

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

### The original English-only build

The LibriSpeech, latency and before/after numbers from here to the end of this section were measured on the earlier version (`base.en` only, BGE-small embeddings, no agent). They still describe the English fast path's accuracy, but not today's latency, which is in the tables above.

### ASR accuracy — LibriSpeech test-clean

LibriSpeech test-clean, 300 clips (44 minutes of real human speech), int8 quantized, CPU, offline.

| Model | WER | CER | Median decode | Real-time factor |
|---|---|---|---|---|
| tiny.en | 4.43% | 3.76% | 256 ms | 0.030× |
| **base.en** (default) | **3.30%** | **3.35%** | **466 ms** | **0.054×** |
| small.en | 2.71% | 3.27% | 1485 ms | 0.172× |

`small.en` buys 0.59 points of WER for 3.2× the decode time. In a conversation that trade is bad: the extra second of silence is more noticeable than the occasional misheard word, and the errors it fixes are mostly proper nouns, which the KB vocabulary hint (below) already helps with. **base.en** is the English model for that reason.

Reproduce: `python -m eval.wer_eval --dataset librispeech --limit 300 --model base.en`

### Latency — per stage

Streaming path, measured client-side against a live server over six different spoken questions: wall clock from *the VAD detecting end of speech* to *the first byte of audio arriving at the client*. This is the pause a user actually sits through.

| Stage | Median |
|---|---|
| VAD, per 32 ms frame | 0.15 ms (215× faster than real time) |
| ASR queue wait | 0.0 ms |
| ASR (final transcript) | 447 ms |
| Retrieval (hybrid + RRF) | 5.9 ms |
| LLM (extractive backend) | 0.3 ms |
| TTS, to first audio frame | ~530 ms |
| **End of speech → first audio** | **981 ms** (range 876–1089, n = 6) |

ASR and TTS are 97% of it. Retrieval and the extractive backend are rounding errors — worth knowing before optimizing the wrong stage.

The batch endpoint (`/chat`, no streaming) is slower by construction, because it synthesizes the whole reply before returning anything: **1.22 s** median end to end (24 turns, `eval/latency_eval.py`).

Reproduce: `python -m eval.latency_eval --runs 4` and `python scripts/ws_probe.py`

### One optimization, before and after

Partial transcripts and the final transcript share a single Whisper model, so they contend for it. Partials were being launched on any frame classified as speech — including frames inside the end-of-utterance pause. The result: roughly one turn in two had a partial still decoding when the endpoint fired, and the answer queued behind it.

The fix is one condition — never start a partial once the user has stopped making sound, so any partial in flight has the full 600 ms hangover to finish in.

A/B on a fixed question, six turns each, everything else identical:

| | Median response latency |
|---|---|
| Before | 1379 ms |
| After | **1142 ms** |

−237 ms (−17%), and `asr_queue` reads 0.0 ms on every turn afterwards. (The 981 ms headline above is the same build measured across six *different* questions, which are shorter on average than this one — hence the lower figure. The A/B holds the question fixed so the comparison means something.)

The `asr_queue` stage exists in the metrics table specifically so this class of problem cannot hide inside an inflated ASR number. It was found by noticing that the reported stages summed to ~250 ms less than the latency the client observed.

That was not the end of it. The same build in a CPU-limited container showed `asr_queue` back at **856 ms**: partial decodes there take longer than the 600 ms hangover, so avoiding the pause is not enough — the decode simply cannot finish in time. The condition is therefore adaptive rather than a constant tuned on a fast laptop. The server measures what a partial actually costs on the machine it is running on and stops starting them when that exceeds 80% of the hangover, since partials are a nicety and the final transcript is the product. In the container that restored `asr_queue` to 0.0 ms while still delivering live partials, at 846–939 ms end to end.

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
python scripts/download_models.py                    # every model, ~1.8 GB
uvicorn app.server:app --port 8000
```

Open http://localhost:8000, click **Start**, and talk. Startup takes a while before the server reports healthy: it ingests the knowledge base and warms every model first, because ONNX Runtime's first inference costs ~7.7 s for Piper alone and no user should pay that on their first question.

**Use headphones, or leave `echoCancellation` on.** Without one or the other the mic hears the assistant through the speakers, the VAD fires, and it interrupts itself in a loop.

Docker:

```bash
docker compose up --build        # app on :8000, Qdrant on :6333
```

Every model is baked into the image. The image is 3.8 GB on disk and 1.4 GB to download. It has been tested in Chrome with spoken English and Hindi and a photo, both offline and with the hosted services. Add `LLM_BACKEND=gemini`, `ASR_ENGINE=sarvam`, `TTS_ENGINE=sarvam` and the two keys to `.env` for the hosted setup.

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
| `GEMINI_TIMEOUT_S` | `10` | after this the manual's own text is used; the service allows no less |
| `GEMINI_THINKING_BUDGET` | `0` | 0 disables thinking (halves latency); -1 model default |
| `CONVERSATION_MEMORY_TURNS` | `3` | follow-up context per session; 0 disables |
| `DEBUG_RETRIEVAL` | `false` | log transcript + retrieved chunks per query |
| `TTS_LENGTH_SCALE` | `1.0` | `<1` speaks faster |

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
pytest tests/ -v          # 204 tests, a few minutes
ruff check app eval tests scripts
```

The suite covers the parts that are wrong in a naive implementation rather than the parts that are easy to assert: that the VAD ignores room tone but not speech, that it does not split one sentence at its internal pauses, that segmentation is identical whether audio arrives in 100-sample or 5000-sample chunks, that a hard-wrapped markdown sentence is not truncated mid-answer, that the extractive backend never emits a word absent from its context, and that barge-in fires when the server has already finished sending but the client is still playing.

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) lints, runs the suite, gates on a synthetic-speech WER threshold, builds the image, and health-checks the container. The synthetic gate is a regression check, not an accuracy claim — TTS speech is unrealistically clean, and the honest accuracy number is the LibriSpeech one.

---

## Limitations

- **Hindi and Tamil need the hosted services.** Offline recognition gets most words wrong (65.6% and 80.6% WER on 100 FLEURS clips each), and offline answers are the manual's English text after a short notice. Machine-translated repair steps were removed because they were sometimes wrong, and the translation model's licence was non-commercial.
- **The default answer backend is extractive**, with the lexical failure mode shown above. Use Gemini or Ollama for answer quality.
- **For Hindi and Tamil the self-check covers only codes, and numbers written as digits.** A wrongly worded sentence, or a quantity written in words, can get through.
- **Photos have not been tested on real devices**, only on rendered labels.
- **All 99 test questions were written by the author.** A blank set of 30 for someone else to fill in is in [eval/questions/](eval/questions); it must never be used for tuning.
- **Live partial transcripts switch themselves off** on slower CPUs, including the test machine.
- **No order numbers.** The manuals name the part but give no catalogue number, so neither does the assistant.
- **Barge-in depends on echo cancellation.** No server-side AEC; the browser's `echoCancellation` or headphones do that job.
- **Whisper is not a streaming model.** Partial transcripts are re-decodes of the growing buffer, so earlier words can be rewritten as more audio arrives. Only the endpointed final transcript drives an answer.
- **One worker.** Each worker loads its own copy of every model, and a WebSocket session is pinned to the worker that accepted it. Scaling means more containers, not more workers.

## Test machine

Windows 11, Python 3.13, CPU only for the app and all latency figures. The FLEURS and noise accuracy runs used an RTX 3050 with the same models in int8_float16. Numbers on a GPU or a different CPU will differ; rerun the harnesses rather than quoting these.

## Knowledge base

[data/kb/](data/kb) covers three devices: Daikin FTK-B air conditioners, Whirlpool WFW3090 and WFW5090 washers, and the TP-Link Archer C6 router. The text restates facts from the manufacturers' public manuals, linked at the top of each file, and covers a selection of their fault codes. It is not affiliated with or endorsed by them.

To add a device, follow the same layout (`Device:`, `Models:`, then a `##` section per fault with Meaning, Causes, Steps and Parts) and it joins the graph on restart. Ordinary `.md` and `.txt` files are indexed for search only.
