// Stands in for the voice server on the published demo. It sends the page the messages and the
// audio that the real server sent, at the moments it sent them, and the page cannot tell the
// difference. scripts/record_demo.py makes the recording.
//
// recording.json:
//   ready      the server's handshake
//   questions  [{ turn, text, note }], the list on the start page
//   turns      { id: { question, audio, events, next } }
//     question  sound file of the question being asked, for turns that were spoken
//     audio     sound file of every audio message of the turn, joined
//     events    [ms, message], or [ms, n] for an audio message of n samples
//     next      { text of a button: id of the turn it leads to }

export async function openRecording(url, playQuestion) {
  // An iPhone in silent mode mutes Web Audio unless the page says it is a player. Only here:
  // the live app needs the microphone, which this setting rules out.
  if (navigator.audioSession) navigator.audioSession.type = "playback";

  const load = async (file) => {
    const response = await fetch(new URL(file, new URL(url, location.href)));
    if (!response.ok) throw new Error(`${file}: ${response.status}`);
    return response;
  };
  const recording = await (await load("recording.json")).json();
  const rate = recording.ready.tts_sample_rate;

  const sounds = new Map();
  function sound(file) {
    if (!file) return null;
    if (!sounds.has(file)) {
      const decoded = load(file).then((r) => r.arrayBuffer()).then((data) => new OfflineAudioContext(1, 1, rate).decodeAudioData(data));
      decoded.catch(() => sounds.delete(file));  // so that the next tap tries again
      sounds.set(file, decoded);
    }
    return sounds.get(file);
  }

  class ReplaySocket {
    readyState = WebSocket.OPEN;
    #here = null;   // the turn whose buttons are on the page
    #timers = [];
    #plays = 0;

    constructor() { this.#timers.push(setTimeout(() => this.#emit(recording.ready))); }

    send(data) {
      const message = JSON.parse(data);
      if (message.type === "question") this.#play(message.turn);
      else if (message.type === "text") this.#play(recording.turns[this.#here]?.next?.[message.text]);
      else this.#stop();
      if (message.type === "reset") this.#here = null;
    }
    close() { this.#stop(); this.readyState = WebSocket.CLOSED; }

    #emit(message) { this.onmessage?.({ data: message instanceof ArrayBuffer ? message : JSON.stringify(message) }); }
    #stop() { this.#plays++; this.#timers.splice(0).forEach(clearTimeout); playQuestion(null); }

    async #play(id) {
      this.#stop();
      const play = this.#plays, turn = recording.turns[id];
      if (!turn) return this.#emit({ type: "error", message: "That was not recorded. Start over to pick another question." });
      this.#here = id;
      let question, audio;
      try {
        [question, audio] = await Promise.all([sound(turn.question), sound(turn.audio)]);
      } catch {
        if (play === this.#plays) this.#emit({ type: "error", message: "The recording could not be loaded. Check your connection and try again." });
        return;
      }
      if (play !== this.#plays) return;  // something else was tapped meanwhile
      if (question) playQuestion(question);
      let from = 0;
      for (const [ms, what] of turn.events) {
        const message = typeof what === "number" ? pcm(audio, from, from += what) : what;
        this.#timers.push(setTimeout(() => this.#emit(message), ms));
      }
      // Fetched ahead, so that a tap is not slower here than it was in the app.
      for (const next of new Set(Object.values(turn.next || {}))) sound(recording.turns[next].audio)?.catch(() => {});
    }
  }
  return { Socket: ReplaySocket, questions: recording.questions };
}

function pcm(audio, from, to) {
  return Int16Array.from(audio.getChannelData(0).subarray(from, to), (v) => Math.max(-1, Math.min(1, v)) * 32767).buffer;
}
