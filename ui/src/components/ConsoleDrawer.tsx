import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowDownToLine,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Terminal,
  Trash2,
} from "lucide-react";
import { formatLogTimestamp } from "../lib/format";
import type { ConsoleLogEntry, LogStream } from "../types/pipeline";

interface ConsoleDrawerProps {
  logs: ConsoleLogEntry[];
  lastCommand: string | null;
  isRunning: boolean;
  hasError: boolean;
  onClear: () => void;
}

type CopyTarget = "command" | "all" | "errors";

const STREAM_LABELS: Record<LogStream, string> = {
  command: "CMD",
  stdout: "OUT",
  stderr: "ERR",
  system: "SYS",
};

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
  const [copiedTarget, setCopiedTarget] = useState<CopyTarget | null>(null);
  const [scrollPaused, setScrollPaused] = useState(false);

  const logViewportRef = useRef<HTMLDivElement | null>(null);
  const autoScrollRef = useRef(true);
  const prevHasErrorRef = useRef(false);
  const copyTimerRef = useRef<number | null>(null);

  const errorLogs = useMemo(
    () => logs.filter((entry) => entry.stream === "stderr"),
    [logs],
  );
  const latestEntry = logs.length > 0 ? logs[logs.length - 1] : null;
  const hasContent = Boolean(lastCommand) || logs.length > 0;

  useEffect(() => {
    if (hasError && !prevHasErrorRef.current) {
      setExpanded(true);
    }
    prevHasErrorRef.current = hasError;
  }, [hasError]);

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
  }, [logs, expanded]);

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
        .map(
          (entry) =>
            `[${formatLogTimestamp(entry.timestamp)}] [${STREAM_LABELS[entry.stream]}] ${entry.text}`,
        )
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
  const previewStream: LogStream | null = latestEntry
    ? latestEntry.stream
    : lastCommand
      ? "command"
      : null;

  return (
    <section
      className={`console-drawer ${expanded ? "expanded" : "collapsed"} ${
        hasError ? "has-error" : ""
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
          {logs.length > 0 && (
            <span className="console-count-pill mono">{logs.length}</span>
          )}
          {errorLogs.length > 0 && (
            <span className="console-error-badge mono">
              <AlertTriangle size={11} />
              {errorLogs.length} {errorLogs.length === 1 ? "error" : "errores"}
            </span>
          )}
          {!expanded && (
            <span
              className={`console-preview mono ${
                previewStream ? `stream-${previewStream}` : ""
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
                className={`btn btn-compact console-action-btn ${
                  copiedTarget === "all" ? "copied" : ""
                }`}
                disabled={!hasContent}
                onClick={handleCopyAll}
                title="Copiar comando y registro completo"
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
                title="Copiar solo líneas de stderr y errores"
              >
                {copiedTarget === "errors" ? (
                  <Check size={12} />
                ) : (
                  <AlertTriangle size={12} />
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
              {logs.length === 0 ? (
                <div className="console-empty">
                  La salida de PowerShell, stdout y stderr aparecerá aquí en tiempo real.
                </div>
              ) : (
                logs.map((entry) => (
                  <div
                    key={entry.id}
                    className={`console-line stream-${entry.stream}`}
                  >
                    <span className="console-ts">
                      {formatLogTimestamp(entry.timestamp)}
                    </span>
                    <span className={`console-tag tag-${entry.stream}`}>
                      {STREAM_LABELS[entry.stream]}
                    </span>
                    <span className="console-text">{entry.text}</span>
                  </div>
                ))
              )}
            </div>

            {scrollPaused && logs.length > 0 && (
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
