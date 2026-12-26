# Showing it to other people

There is no permanent live server. There is a recorded demo that is always up, and a script that shares the real app for as long as you need it.

## The recorded demo

<https://ritik650.github.io/grounded-voice/> is the app's own page, playing back what the real server sent, at the speed it sent it. It needs no server and no keys.

- **Publish:** merging to `main` publishes it, through [demo.yml](../.github/workflows/demo.yml).
- **Try it locally:** `bash scripts/build_demo.sh _site`, then `python -m http.server -d _site`.
- **Record it again** after a change to the answers, the voice or the timing. Start the app with `LLM_BACKEND=gemini`, `ASR_ENGINE=sarvam` and `TTS_ENGINE=sarvam`, leave the computer alone, and run:

```bash
python scripts/record_demo.py --url ws://127.0.0.1:8000/ws
python scripts/record_demo.py --url ws://127.0.0.1:8000/ws --only hi-f29    # one question
```

The 8 questions are examples that work. If one is misheard or answered wrongly, change its wording and record it again. The recorder asks them aloud and presses every button their answers show. That takes about 15 minutes and around 40 Gemini requests. `pytest tests/test_demo.py` checks that no button is a dead end and that the site is under 10 MB.

## The real app, for an interview

```powershell
winget install Cloudflare.cloudflared      # once
powershell -ExecutionPolicy Bypass -File scripts\share_live.ps1
```

It starts the app on your computer, opens a free Cloudflare tunnel and prints an `https` link that works on any phone or laptop. Press Enter to stop both. The link is different every time.

- **Limits:** 30 questions a day for each visitor and 150 in all. Change them with `-PerVisitor` and `-PerDay`. People behind one address, such as an office, share one visitor limit.
- **Your computer does the work,** so keep it awake and plugged in.
- **Anyone with the link can use it,** and so can spend your Sarvam credit up to the limits.
- Visitors see a notice that their voice, text and photos go to Sarvam and Google.

## Hosting it yourself

[Dockerfile.hosted](../Dockerfile.hosted) builds a 0.9 GB image in which Sarvam does all the speech, so there is no Whisper or Piper. It is not deployed anywhere.

```bash
docker build -f Dockerfile.hosted -t grounded-voice:hosted .
docker run -p 8080:8080 --env-file .env -e QUESTIONS_PER_VISITOR=30 -e QUESTIONS_PER_DAY=150 grounded-voice:hosted
```

- **Give it 1 GB of memory and a whole CPU.** It is then ready about 11 s after it starts.
- **Render's free plan is too small** (512 MB, 0.1 CPU). At 512 MB it ran out of memory while starting. With more memory and 0.1 CPU, it took over two minutes to be ready and a median of 12 s to answer (5 questions).
- The page is served while the models load. `/health` returns 503 until they are ready.
- Question counts are kept in the file at `QUESTION_COUNTS_PATH`. Put it on a volume if they should survive a restart.
- The limits trust the last address in `X-Forwarded-For`, which must be the one your proxy adds.
