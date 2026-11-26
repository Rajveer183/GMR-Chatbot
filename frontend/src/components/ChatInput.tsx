import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { Mic, Send, Square } from "lucide-react";
import SpeechRecognition, { useSpeechRecognition } from "react-speech-recognition";
import { apiClient } from "../api/client";
import { toSpeechWav } from "../utils/wav";

// The question box lives in its own component so a keystroke (or a live speech
// transcript update) re-renders only this input bar. When the text state sat in
// AIWorkspace, every character re-rendered the whole chat -- every past answer's
// charts and full result tables -- which made typing visibly lag in long sessions.

export interface ChatInputHandle {
  clear: () => void;
  focus: () => void;
  /** Put text back in the box (a stopped question, so it can be edited and sent again). */
  setText: (text: string) => void;
}

interface ChatInputProps {
  loading: boolean;
  onSubmit: (text: string) => void;
  placeholder: string;
  micOnLabel: string;
  micOffLabel: string;
  /** BCP-47 locale for speech recognition. */
  speechLocale: string;
  /** Answer language is Auto-detect: record the audio and let the server (Whisper) hear the
   * language, since the browser recognizer only transcribes the one locale it is given. */
  autoDetectSpeech?: boolean;
  transcribingLabel?: string;
  /** Stop button (shown in place of Send while an answer is running). */
  onStop?: () => void;
  stopLabel?: string;
  /** Voice-input errors in the screen language. */
  speechUnsupportedLabel?: string;
  speechFailedLabel?: string;
  /** Render in the page flow (inside the welcome card) instead of the fixed bottom bar. */
  inline?: boolean;
  /** Shown just above the input box (the "continue previous analysis" banner). */
  above?: React.ReactNode;
}

export const ChatInput = forwardRef<ChatInputHandle, ChatInputProps>(
  ({ loading, onSubmit, onStop, stopLabel = "Stop", speechUnsupportedLabel = "Speech recognition is not supported in this browser.", speechFailedLabel = "Unable to start speech recognition.", placeholder, micOnLabel, micOffLabel, speechLocale, autoDetectSpeech = false, transcribingLabel = "Transcribing...", inline = false, above }, ref) => {
    const [question, setQuestion] = useState("");
    const [speechError, setSpeechError] = useState<string | null>(null);
    const inputRef = useRef<HTMLTextAreaElement>(null);
    const { transcript, listening, resetTranscript, browserSupportsSpeechRecognition } = useSpeechRecognition();
    // Auto-detect voice input: a MediaRecorder clip, transcribed by the server when the mic stops.
    const [recording, setRecording] = useState(false);
    const [transcribing, setTranscribing] = useState(false);
    const recorderRef = useRef<MediaRecorder | null>(null);
    const recordTimerRef = useRef<number | null>(null);
    const speechActive = listening || recording;

    // Start at one line and grow with the text (up to the CSS max-height).
    useEffect(() => {
      const el = inputRef.current;
      if (!el) return;
      el.style.height = "auto";
      el.style.height = `${el.scrollHeight}px`;
    }, [question]);

    useImperativeHandle(ref, () => ({
      clear: () => setQuestion(""),
      setText: (text: string) => setQuestion(text),
      focus: () => {
        const el = inputRef.current;
        if (!el) return;
        try {
          el.focus({ preventScroll: true });
        } catch {
          el.focus();
        }
      },
    }));

    // react-speech-recognition keeps the live transcript in its own internal
    // state; mirror it into the question box as it updates so typing/voice
    // input share the same field.
    useEffect(() => {
      if (listening) setQuestion(transcript);
    }, [transcript, listening]);

    useEffect(() => {
      return () => {
        SpeechRecognition.stopListening();
        if (recordTimerRef.current) window.clearTimeout(recordTimerRef.current);
        const recorder = recorderRef.current;
        if (recorder) {
          recorder.onstop = null;
          if (recorder.state !== "inactive") recorder.stop();
          recorder.stream.getTracks().forEach((track) => track.stop());
        }
      };
    }, []);

    // Auto-detect: the Web Speech API has no language detection (it hears every voice as
    // the one locale it is given -- Telugu came out as English-sounding words), so the clip
    // is recorded and sent to /api/speech-to-text, where Whisper picks the language.
    const toggleRecording = async () => {
      if (transcribing) return;
      const active = recorderRef.current;
      if (active && active.state !== "inactive") {
        active.stop();
        return;
      }
      if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
        setSpeechError(speechUnsupportedLabel);
        return;
      }
      setSpeechError(null);
      let stream: MediaStream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      } catch {
        setSpeechError(speechFailedLabel);
        return;
      }
      const recorder = new MediaRecorder(stream);
      const chunks: Blob[] = [];
      recorder.ondataavailable = (e) => {
        if (e.data.size) chunks.push(e.data);
      };
      recorder.onstop = () => {
        if (recordTimerRef.current) window.clearTimeout(recordTimerRef.current);
        stream.getTracks().forEach((track) => track.stop());
        recorderRef.current = null;
        setRecording(false);
        const clip = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
        if (!clip.size) return;
        setTranscribing(true);
        toSpeechWav(clip)
          .then((wav) => apiClient.speechToText(wav))
          .then(({ text }) => {
            setQuestion(text);
            inputRef.current?.focus({ preventScroll: true });
          })
          .catch(() => setSpeechError(speechFailedLabel))
          .finally(() => setTranscribing(false));
      };
      recorderRef.current = recorder;
      recorder.start();
      setQuestion("");
      setRecording(true);
      // A forgotten mic stops itself after a minute (one question, not a meeting).
      recordTimerRef.current = window.setTimeout(() => {
        if (recorder.state !== "inactive") recorder.stop();
      }, 60_000);
    };

    // Voice input runs on react-speech-recognition, a wrapper around the
    // browser's built-in Web Speech API (SpeechRecognition).
    const toggleSpeech = () => {
      if (listening) {
        SpeechRecognition.stopListening();
        return;
      }
      if (autoDetectSpeech || recording) {
        void toggleRecording();
        return;
      }
      if (!browserSupportsSpeechRecognition) {
        setSpeechError(speechUnsupportedLabel);
        return;
      }
      if (speechActive) {
        SpeechRecognition.stopListening();
        return;
      }
      setSpeechError(null);
      resetTranscript();
      setQuestion("");
      SpeechRecognition.startListening({ continuous: true, language: speechLocale }).catch(() => {
        setSpeechError(speechFailedLabel);
      });
    };

    return (
      <div className={`chat-input-bar${inline ? " inline" : ""}`}>
        <div className="chat-input-inner">
          {above}
          <div className="chat-input-shell">
            <textarea
              ref={inputRef}
              className="chat-textarea"
              rows={1}
              value={question}
              disabled={loading}
              placeholder={placeholder}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  onSubmit(question);
                }
              }}
            />
            <button
              className={`chat-icon-btn mic-btn ${transcribing ? "transcribing" : speechActive ? "active" : ""}`}
              type="button"
              onClick={toggleSpeech}
              disabled={transcribing}
              title={transcribing ? transcribingLabel : speechActive ? micOffLabel : micOnLabel}
              aria-label={transcribing ? transcribingLabel : speechActive ? micOffLabel : micOnLabel}
            >
              <Mic size={18} />
            </button>
            {loading && onStop ? (
              <button className="chat-send-btn stop" type="button" onClick={onStop} title={stopLabel} aria-label={stopLabel}>
                <Square size={12} fill="currentColor" />
              </button>
            ) : (
              <button className="chat-send-btn" type="button" onClick={() => onSubmit(question)} disabled={loading || speechActive || transcribing}>
                <Send size={14} />
              </button>
            )}
          </div>
        </div>
        {speechError ? <div className="chat-speech-error">{speechError}</div> : null}
      </div>
    );
  }
);
ChatInput.displayName = "ChatInput";
