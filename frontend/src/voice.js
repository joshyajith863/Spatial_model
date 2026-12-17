// Push-to-talk for the assistant: Whisper on the server when it is installed
// (offline; the same path the VR viewer uses), else the browser's own
// SpeechRecognition. Replies are spoken with speechSynthesis.

const SR = typeof window !== "undefined" && (window.SpeechRecognition || window.webkitSpeechRecognition);
export const lang = (navigator.language || "en-US").startsWith("en") ? navigator.language : "en-US";

export async function voiceStatus() {
  try {
    const response = await fetch("/api/voice/status");
    const status = await response.json();
    const engine = status.stt.engine === "whisper" ? "whisper" : SR ? "browser" : "none";
    return { engine, model: status.stt.model, hint: status.stt.hint, llm: status.llm };
  } catch {
    return { engine: SR ? "browser" : "none", model: null, hint: null, llm: null };
  }
}

export function speak(text) {
  if (!("speechSynthesis" in window) || !text) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = lang;
  window.speechSynthesis.speak(utterance);
}

export function stopSpeaking() {
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
}

function pickMime() {
  for (const m of ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"]) {
    if (window.MediaRecorder && MediaRecorder.isTypeSupported(m)) return m;
  }
  return "";
}

// A listener: start() when the button goes down, stop() when it comes up.
// stop() resolves to { audio: Blob, ext } (whisper) or { text } (browser).
export function createListener(engine, onInterim) {
  let stream = null;
  let recorder = null;
  let chunks = [];
  let recognition = null;
  let finalText = "";
  let ended = null;

  return {
    async start() {
      stopSpeaking();
      if (engine === "whisper") {
        stream = stream || (await navigator.mediaDevices.getUserMedia({ audio: true }));
        const mime = pickMime();
        recorder = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
        chunks = [];
        recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
        recorder.start();
        return;
      }
      if (!SR) throw new Error("This browser has no speech recognition; type instead.");
      recognition = new SR();
      recognition.lang = lang;
      recognition.interimResults = true;
      finalText = "";
      recognition.onresult = (e) => {
        let interim = "";
        for (const r of e.results) {
          if (r.isFinal) finalText = r[0].transcript;
          else interim = r[0].transcript;
        }
        onInterim?.(finalText || interim);
      };
      ended = new Promise((resolve) => {
        recognition.onend = () => resolve();
        recognition.onerror = () => resolve();
      });
      recognition.start();
    },
    async stop() {
      if (recognition) {
        recognition.stop();
        await ended;
        recognition = null;
        return { text: finalText.trim() };
      }
      if (!recorder) return {};
      const rec = recorder;
      recorder = null;
      const audio = await new Promise((resolve) => {
        rec.onstop = () => resolve(new Blob(chunks, { type: rec.mimeType || "audio/webm" }));
        rec.stop();
      });
      const type = rec.mimeType || "";
      return { audio, ext: type.includes("mp4") ? "mp4" : type.includes("ogg") ? "ogg" : "webm" };
    },
    close() {
      stream?.getTracks().forEach((t) => t.stop());
      stream = null;
    },
  };
}
