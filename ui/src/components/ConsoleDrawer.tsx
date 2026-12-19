import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  ArrowDownToLine,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  SlidersHorizontal,
  Terminal,
  Trash2,
} from "lucide-react";
import { formatLogTimestamp } from "../lib/format";
import type { ConsoleLogEntry } from "../types/pipeline";

interface ConsoleDrawerProps {
  logs: ConsoleLogEntry[];
  lastCommand: string | null;
  isRunning: boolean;
  hasError: boolean;
  onClear: () => void;
}

type CopyTarget = "command" | "all" | "errors";
type LogDisplayKind = "command" | "error" | "warn" | "system" | "info";

const DISPLAY_TAGS: Record<LogDisplayKind, string> = {
  command: "CMD",
  error: "ERR",
  warn: "WARN",
  system: "SYS",
  info: "LOG",
};

function resolveDisplayKind(entry: ConsoleLogEntry): LogDisplayKind {
  if (entry.stream === "command") {
    return "command";
  }
  if (entry.level === "error") {
    return "error";
  }
  if (entry.level === "warn") {
    return "warn";
  }
  if (entry.stream === "system") {
    return "system";
  }
  return "info";
}

async function copyToClipboard(text: string): Promise<boolean> {
  if (!text) {
    return false;
  }
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fallback below for restricted webview contexts.
  }

  try {
    const textarea = document.createElement("textarea");
    textarea.value = text;
    textarea.style.position = "fixed";
    textarea.style.opacity = "0";
    textarea.style.pointerEvents = "none";
    document.body.appendChild(textarea);
    textarea.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(textarea);
    return ok;
  } catch {
    return false;
  }
}

export function ConsoleDrawer({
  logs,
  lastCommand,
  isRunning,
  hasError,
  onClear,
}: ConsoleDrawerProps) {
  const [expanded, setExpanded] = useState(false);
  const [showFfmpegDetails, setShowFfmpegDetails] = useState(false);
  const [copiedTarget, setCopiedTarget] = useState<CopyTarget | null>(null);
  const [scrollPaused, setScrollPaused] = useState(false);

  const logViewportRef = useRef<HTMLDivElement | null>(null);
  const autoScrollRef = useRef(true);
  const prevErrorAlertRef = useRef(false);
  const copyTimerRef = useRef<number | null>(null);

  const errorLogs = useMemo(
    () => logs.filter((entry) => entry.level === "error"),
    [logs],
  );
  const warnLogs = useMemo(
    () => logs.filter((entry) => entry.level === "warn"),
    [logs],
  );
  const ffmpegDetailCount = useMemo(
    () => logs.filter((entry) => Boolean(entry.isFfmpegDetail)).length,
    [logs],
  );
  const visibleLogs = useMemo(
    () =>
      showFfmpegDetails
        ? logs
        : logs.filter((entry) => !entry.isFfmpegDetail),
    [logs, showFfmpegDetails],
  );

  const latestEntry =
    visibleLogs.length > 0 ? visibleLogs[visibleLogs.length - 1] : null;
  const hasContent = Boolean(lastCommand) || logs.length > 0;
  const hasGenuineError = hasError || errorLogs.length > 0;

  useEffect(() => {
    if (hasGenuineError && !prevErrorAlertRef.current) {
      setExpanded(true);
    }
    prevErrorAlertRef.current = hasGenuineError;
  }, [hasGenuineError]);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (!expanded || !autoScrollRef.current) {
      return;
    }
    const el = logViewportRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [visibleLogs, expanded]);

  const handleViewportScroll = useCallback(() => {
    const el = logViewportRef.current;
    if (!el) {
      return;
    }
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    const atBottom = distanceFromBottom <= 24;
    autoScrollRef.current = atBottom;
    setScrollPaused(!atBottom);
  }, []);

  const handleJumpToBottom = useCallback(() => {
    const el = logViewportRef.current;
    autoScrollRef.current = true;
    setScrollPaused(false);
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, []);

  const triggerCopy = useCallback(async (target: CopyTarget, text: string) => {
    const copied = await copyToClipboard(text);
    if (!copied) {
      return;
    }
    setCopiedTarget(target);
    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
    }
    copyTimerRef.current = window.setTimeout(() => {
      setCopiedTarget(null);
      copyTimerRef.current = null;
    }, 1500);
  }, []);

  const handleCopyCommand = useCallback(() => {
    if (!lastCommand) {
      return;
    }
    void triggerCopy("command", lastCommand);
  }, [lastCommand, triggerCopy]);

  const handleCopyAll = useCallback(() => {
    const sections: string[] = [];
    if (lastCommand) {
      sections.push(`# Comando ejecutado\n${lastCommand}`);
    }
    if (logs.length > 0) {
      const formatted = logs
        .map((entry) => {
          const kind = resolveDisplayKind(entry);
          return `[${formatLogTimestamp(entry.timestamp)}] [${DISPLAY_TAGS[kind]}] ${entry.text}`;
        })
        .join("\n");
      sections.push(formatted);
    }
    if (sections.length === 0) {
      return;
    }
    void triggerCopy("all", sections.join("\n\n"));
  }, [lastCommand, logs, triggerCopy]);

  const handleCopyErrors = useCallback(() => {
    if (errorLogs.length === 0) {
      return;
    }
    const text = errorLogs.map((entry) => entry.text).join("\n");
    void triggerCopy("errors", text);
  }, [errorLogs, triggerCopy]);

  const previewText = latestEntry
    ? latestEntry.text
    : lastCommand ?? "Sin salida registrada";
  const previewKind: LogDisplayKind | null = latestEntry
    ? resolveDisplayKind(latestEntry)
    : lastCommand
      ? "command"
      : null;

  return (
    <section
      className={`console-drawer ${expanded ? "expanded" : "collapsed"} ${
        hasGenuineError ? "has-error" : ""
      }`}
      aria-label="Consola y registros del pipeline"
    >
      <div className="console-bar">
        <button
          type="button"
          className="console-toggle-main"
          onClick={() => setExpanded((prev) => !prev)}
          aria-expanded={expanded}
        >
          <Terminal size={13} className="console-icon" />
          <span className="console-title">Consola / Logs</span>
          {isRunning && <span className="console-live-dot" title="Proceso en ejecución" />}
          {visibleLogs.length > 0 && (
            <span className="console-count-pill mono">{visibleLogs.length}</span>
          )}
          {warnLogs.length > 0 && (
            <span className="console-warn-badge mono">
              <AlertTriangle size={11} />
              {warnLogs.length}
            </span>
          )}
          {errorLogs.length > 0 && (
            <span className="console-error-badge mono">
              <AlertCircle size={11} />
              {errorLogs.length} {errorLogs.length === 1 ? "error" : "errores"}
            </span>
          )}
          {!expanded && (
            <span
              className={`console-preview mono ${
                previewKind ? `kind-${previewKind}` : ""
              }`}
            >
              {previewText}
            </span>
          )}
        </button>

        <div className="console-bar-actions">
          {expanded && (
            <>
              <button
                type="button"
                className={`btn btn-compact console-action-btn console-toggle-btn ${
                  showFfmpegDetails ? "active" : ""
                }`}
                aria-pressed={showFfmpegDetails}
                onClick={() => setShowFfmpegDetails((prev) => !prev)}
                title="Mostrar u ocultar líneas de compilación y librerías de FFmpeg"
              >
                <SlidersHorizontal size={11} />
                Mostrar detalles FFmpeg
                {ffmpegDetailCount > 0 && (
                  <span className="mono">({ffmpegDetailCount})</span>
                )}
              </button>
              <button
                type="button"
                className={`btn btn-compact console-action-btn ${
                  copiedTarget === "all" ? "copied" : ""
                }`}
                disabled={!hasContent}
                onClick={handleCopyAll}
                title="Copiar comando y registro completo (incluye detalles FFmpeg)"
              >
                {copiedTarget === "all" ? <Check size={12} /> : <Copy size={12} />}
                {copiedTarget === "all" ? "Copiado" : "Copiar todo"}
              </button>
              <button
                type="button"
                className={`btn btn-compact console-action-btn ${
                  errorLogs.length > 0 ? "error-copy" : ""
                } ${copiedTarget === "errors" ? "copied" : ""}`}
                disabled={errorLogs.length === 0}
                onClick={handleCopyErrors}
                title="Copiar solo errores y tracebacks"
              >
                {copiedTarget === "errors" ? (
                  <Check size={12} />
                ) : (
                  <AlertCircle size={12} />
                )}
                {copiedTarget === "errors" ? "Copiado" : "Copiar errores"}
              </button>
              <button
                type="button"
                className="btn btn-compact console-action-btn"
                disabled={!hasContent}
                onClick={onClear}
                title="Limpiar consola"
              >
                <Trash2 size={12} />
                Limpiar
              </button>
            </>
          )}
          <button
            type="button"
            className="icon-btn console-chevron-btn"
            onClick={() => setExpanded((prev) => !prev)}
            aria-expanded={expanded}
            aria-label={expanded ? "Contraer consola" : "Expandir consola"}
            title={expanded ? "Contraer consola" : "Expandir consola"}
          >
            {expanded ? <ChevronDown size={14} /> : <ChevronUp size={14} />}
          </button>
        </div>
      </div>

      {expanded && (
        <div className="console-panel">
          <div className="console-command-bar">
            <span className="console-command-label">Comando ejecutado</span>
            <code
              className={`console-command-text mono ${
                !lastCommand ? "empty" : ""
              }`}
              title={lastCommand ?? undefined}
            >
              {lastCommand ?? "Ningún comando ejecutado en esta sesión"}
            </code>
            <button
              type="button"
              className={`btn btn-compact console-action-btn ${
                copiedTarget === "command" ? "copied" : ""
              }`}
              disabled={!lastCommand}
              onClick={handleCopyCommand}
              title="Copiar comando listo para PowerShell"
            >
              {copiedTarget === "command" ? <Check size={12} /> : <Copy size={12} />}
              {copiedTarget === "command" ? "Copiado" : "Copiar comando"}
            </button>
          </div>

          <div className="console-viewport-wrap">
            <div
              ref={logViewportRef}
              className="console-viewport mono"
              onScroll={handleViewportScroll}
              role="log"
              aria-live="polite"
            >
              {visibleLogs.length === 0 ? (
                <div className="console-empty">
                  La salida de PowerShell, yt-dlp, FFmpeg y errores aparecerá aquí en tiempo real.
                </div>
              ) : (
                visibleLogs.map((entry) => {
                  const kind = resolveDisplayKind(entry);
                  return (
                    <div
                      key={entry.id}
                      className={`console-line kind-${kind} ${
                        entry.isFfmpegDetail ? "ffmpeg-detail" : ""
                      }`}
                    >
                      <span className="console-ts">
                        {formatLogTimestamp(entry.timestamp)}
                      </span>
                      <span className={`console-tag tag-${kind}`}>
                        {DISPLAY_TAGS[kind]}
                      </span>
                      <span className="console-text">{entry.text}</span>
                    </div>
                  );
                })
              )}
            </div>

            {scrollPaused && visibleLogs.length > 0 && (
              <button
                type="button"
                className="console-scroll-pill"
                onClick={handleJumpToBottom}
                title="Reanudar desplazamiento automático"
              >
                <ArrowDownToLine size={11} />
                Ir al final
              </button>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
