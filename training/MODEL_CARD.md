---
language: hi
license: apache-2.0
base_model: openai/whisper-small
base_model_relation: finetune
datasets:
  - google/fleurs
metrics:
  - wer
  - cer
pipeline_tag: automatic-speech-recognition
library_name: ctranslate2
tags:
  - whisper
  - faster-whisper
  - hindi
  - lora
---

# Whisper small, fine-tuned on Hindi (int8, for faster-whisper)

[openai/whisper-small](https://huggingface.co/openai/whisper-small) fine-tuned on Hindi with LoRA. The adapter is merged into the model, which is converted to CTranslate2 int8 (245 MB) and runs on a CPU. It transcribes offline Hindi in [grounded-voice](https://github.com/Ritik650/grounded-voice), a voice assistant for repair technicians.

```python
from faster_whisper import WhisperModel

model = WhisperModel("REPO_ID", device="cpu", compute_type="int8")
segments, _ = model.transcribe("question.wav", language="hi")  # always give the language
print(" ".join(s.text.strip() for s in segments))
```

## Scores

FLEURS Hindi test split. Lower is better, brackets are 95% bootstrap intervals, and vowel signs are kept when scoring. The two rows use different decoding and are not comparable with each other.

| | Clips | WER before | WER after | CER before | CER after |
|---|---|---|---|---|---|
| This int8 model in the assistant, greedy with one retry | first 100 | 65.6% [58.4, 74.2] | **27.0%** [24.1, 30.2] | 30.6% | 10.9% |
| Before conversion, half precision, plain greedy decoding | all 418 | 82.4% [73.5, 92.9] | **25.5%** [24.3, 26.7] | 48.4% | 9.2% |

"Before" is `openai/whisper-small` under the same conditions.

## Limits

- **Always set `language="hi"`.** Fine-tuning damaged language detection: the model takes 54 of 100 Tamil clips for another language. Use another model to detect the language.
- **Hindi only.** On Tamil it is much worse than the base model.
- **About one word in four is still wrong.**
- **Short codes are unreliable.** In 20 recorded questions from one speaker, with the assistant's own rules for reading codes, 14 of 20 error codes came out right and 2 wrong codes appeared (the base model: 1 and 0). Codes such as E7 are often written as one Hindi word (ईसात), and F60 has come out as F6. Confirm a code before acting on it.
- **It was trained and tested on read speech** in clean recordings. It has not been tested on noisy rooms, phone calls, strong regional accents or Hindi mixed with much English.
- Like every Whisper model, it can invent words in silence.

## Training

- Data: the FLEURS `hi_in` training split, 2,115 clips. The best of 8 epochs was chosen on the dev split. The test split was used only for scoring, and the three splits share no sentence.
- LoRA rank 32, alpha 64, dropout 0.05, learning rate 0.001, batch size 8, on one Kaggle T4.
- [Notebook](https://github.com/Ritik650/grounded-voice/blob/main/training/whisper_hindi_lora.ipynb) and [conversion script](https://github.com/Ritik650/grounded-voice/blob/main/training/merge_hindi.py).

## Licence and attribution

The model is released under Apache 2.0, the licence of `openai/whisper-small`.

It was trained on [FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau et al., 2022, "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech"), which is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset is not included here.
