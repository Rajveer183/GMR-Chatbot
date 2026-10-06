import React, { useEffect, useMemo, useRef, useState } from "react";
import { Play, Pause, Copy, Check, Loader2 } from "lucide-react";
import { apiClient } from "../api/client";

interface SummaryCardProps {
  summary: string;
  interpretedIntent?: string;
  interpretedQuery?: string;
}

function renderInlineMarkdown(text: string): React.ReactNode[] {
  const parts = text.split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={idx}>{part.slice(2, -2)}</strong>;
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

function stripMarkdown(text: string) {
  return text.replace(/\*\*(.*?)\*\*/g, "$1").replace(/\[(.*?)\]\((.*?)\)/g, "$1");
}

export const SummaryCard: React.FC<SummaryCardProps> = ({ summary, interpretedIntent, interpretedQuery }) => {
  const [playing, setPlaying] = useState(false);
  const [loadingAudio, setLoadingAudio] = useState(false);
  const [audioError, setAudioError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  // Caches the fetched clip against the exact text it was generated for, so
  // pause/play on the same summary never re-hits the API, but a genuinely
  // different summary (a different message) always fetches fresh audio.
  const cachedAudioRef = useRef<{ text: string; url: string } | null>(null);
  const copyTimerRef = useRef<number | null>(null);

  const plainTextSummary = useMemo(() => stripMarkdown(summary), [summary]);

  useEffect(() => {
    return () => {
      if (audioRef.current) {
        audioRef.current.pause();
        audioRef.current = null;
      }
      if (cachedAudioRef.current) {
        URL.revokeObjectURL(cachedAudioRef.current.url);
        cachedAudioRef.current = null;
      }
      if (copyTimerRef.current) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

  // Text-to-speech now renders through the backend (Groq PlayAI TTS) instead
  // of the browser's built-in speechSynthesis -- that API's voice quality and
  // availability varies a lot browser-to-browser, whereas this always sounds
  // the same and works anywhere `<audio>` does.
  const toggleSpeech = async () => {
    setAudioError(null);

    if (playing && audioRef.current) {
      audioRef.current.pause();
      setPlaying(false);
      return;
    }

    if (audioRef.current && cachedAudioRef.current?.text === plainTextSummary) {
      audioRef.current.play();
      setPlaying(true);
      return;
    }

    setLoadingAudio(true);
    try {
      if (cachedAudioRef.current) {
        URL.revokeObjectURL(cachedAudioRef.current.url);
        cachedAudioRef.current = null;
      }
      const blob = await apiClient.textToSpeech(plainTextSummary);
      const url = URL.createObjectURL(blob);
      cachedAudioRef.current = { text: plainTextSummary, url };

      const audio = new Audio(url);
      audio.onended = () => setPlaying(false);
      audio.onerror = () => {
        setPlaying(false);
        setAudioError("Could not play the generated audio.");
      };
      audioRef.current = audio;
      await audio.play();
      setPlaying(true);
    } catch (err: any) {
      setAudioError(err?.message || "Could not generate audio for this summary.");
    } finally {
      setLoadingAudio(false);
    }
  };

  const copySummary = async () => {
    try {
      await navigator.clipboard.writeText(plainTextSummary);
    } catch {
      // Fallback for browsers/contexts where the async Clipboard API is
      // unavailable (e.g. non-HTTPS): select-and-copy via a hidden textarea.
      const textarea = document.createElement("textarea");
      textarea.value = plainTextSummary;
      textarea.style.position = "fixed";
      textarea.style.opacity = "0";
      document.body.appendChild(textarea);
      textarea.select();
      try {
        document.execCommand("copy");
      } catch {
        // give up silently -- copied state simply won't show
      }
      document.body.removeChild(textarea);
    }
    setCopied(true);
    if (copyTimerRef.current) window.clearTimeout(copyTimerRef.current);
    copyTimerRef.current = window.setTimeout(() => setCopied(false), 1800);
  };

  return (
    <section className="chat-result-section chat-summary-section">
      <div className="summary-header-row">
        <h4 className="chat-section-heading">Summary</h4>
        <div className="summary-header-actions">
          <button
            type="button"
            className={`summary-audio-btn ${copied ? "copied" : ""}`}
            onClick={copySummary}
            aria-label={copied ? "Copied" : "Copy summary"}
            title={copied ? "Copied" : "Copy summary"}
          >
            {copied ? <Check size={16} /> : <Copy size={16} />}
            <span>{copied ? "Copied" : "Copy"}</span>
          </button>
          <button
            type="button"
            className={`summary-audio-btn ${playing ? "playing" : ""}`}
            onClick={toggleSpeech}
            disabled={loadingAudio}
            aria-label={playing ? "Pause summary audio" : "Play summary audio"}
            title={loadingAudio ? "Loading audio..." : playing ? "Pause audio" : "Play audio"}
          >
            {loadingAudio ? (
              <Loader2 size={16} className="spin" />
            ) : playing ? (
              <Pause size={16} />
            ) : (
              <Play size={16} />
            )}
            <span>{loadingAudio ? "Loading..." : playing ? "Pause" : "Play"}</span>
          </button>
        </div>
      </div>
      {interpretedQuery ? <p className="chat-meta-line">Interpreted query: {interpretedQuery}</p> : null}
      {!interpretedQuery && interpretedIntent ? (
        <p className="chat-meta-line">Interpreted intent: {interpretedIntent}</p>
      ) : null}
      <div className="chat-summary-text">{renderInlineMarkdown(summary)}</div>
      {audioError ? <p className="chat-speech-error">{audioError}</p> : null}
    </section>
  );
};
