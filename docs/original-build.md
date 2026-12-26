# The original English-only build

The LibriSpeech, latency and before/after numbers on this page were measured on the earlier version (`base.en` only, BGE-small embeddings, no agent). They still describe the English fast path's accuracy, but not today's latency, which is in the [README](../README.md#measured-results).

## ASR accuracy — LibriSpeech test-clean

LibriSpeech test-clean, 300 clips (44 minutes of real human speech), int8 quantized, CPU, offline.

| Model | WER | CER | Median decode | Real-time factor |
|---|---|---|---|---|
| tiny.en | 4.43% | 3.76% | 256 ms | 0.030× |
| **base.en** (default) | **3.30%** | **3.35%** | **466 ms** | **0.054×** |
| small.en | 2.71% | 3.27% | 1485 ms | 0.172× |

`small.en` buys 0.59 points of WER for 3.2× the decode time. In a conversation that trade is bad: the extra second of silence is more noticeable than the occasional misheard word, and the errors it fixes are mostly proper nouns, which the KB vocabulary hint (see the README) already helps with. **base.en** is the English model for that reason.

Reproduce: `python -m eval.wer_eval --dataset librispeech --limit 300 --model base.en`

## Latency — per stage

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

## One optimization, before and after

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
