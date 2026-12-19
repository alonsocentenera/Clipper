import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { isTauriRuntime, translateStageMessage } from "../lib/format";
import type {
  ConsoleLogEntry,
  PipelineEvent,
  PipelineLogEvent,
  PipelineOptions,
  RenderedClip,
  StageId,
  StageState,
} from "../types/pipeline";

const MAX_CONSOLE_LOGS = 5000;

const STAGE_WEIGHTS: Record<StageId, number> = {
  download: 15,
  transcribe: 30,
  analyze: 20,
  render: 35,
};

function createInitialStages(): Record<StageId, StageState> {
  return {
    download: { status: "idle", percent: 0, cached: false, detail: "" },
    transcribe: { status: "idle", percent: 0, cached: false, detail: "" },
    analyze: { status: "idle", percent: 0, cached: false, detail: "" },
    render: { status: "idle", percent: 0, cached: false, detail: "" },
  };
}

function computeOverallPercent(
  stages: Record<StageId, StageState>,
  onlyRender: boolean,
): number {
  if (onlyRender) {
    const dl = stages.download.status === "completed" ? 10 : 0;
    const renderPart = Math.round(stages.render.percent * 0.9);
    return Math.min(100, dl + renderPart);
  }
  const weighted =
    (stages.download.percent * STAGE_WEIGHTS.download +
      stages.transcribe.percent * STAGE_WEIGHTS.transcribe +
      stages.analyze.percent * STAGE_WEIGHTS.analyze +
      stages.render.percent * STAGE_WEIGHTS.render) /
    100;
  return Math.max(0, Math.min(100, Math.round(weighted)));
}

export function usePipeline() {
  const [isRunning, setIsRunning] = useState(false);
  const [isCancelling, setIsCancelling] = useState(false);
  const [onlyRenderRun, setOnlyRenderRun] = useState(false);
  const [stages, setStages] = useState<Record<StageId, StageState>>(createInitialStages);
  const [statusMessage, setStatusMessage] = useState("Listo para procesar");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [wasCancelled, setWasCancelled] = useState(false);
  const [projectDir, setProjectDir] = useState<string | null>(null);
  const [clips, setClips] = useState<RenderedClip[]>([]);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [logs, setLogs] = useState<ConsoleLogEntry[]>([]);
  const [lastCommand, setLastCommand] = useState<string | null>(null);
  const [completedRunCount, setCompletedRunCount] = useState(0);

  const startedAtRef = useRef<number | null>(null);
  const onlyRenderRef = useRef(false);
  const logIdRef = useRef(0);

  const appendLog = useCallback((entry: PipelineLogEvent) => {
    if (entry.stream === "command") {
      setLastCommand(entry.text);
    }
    setLogs((prev) => {
      if (entry.progressKey && prev.length > 0) {
        const last = prev[prev.length - 1];
        if (last.progressKey === entry.progressKey) {
          const updated = prev.slice(0, -1);
          updated.push({
            ...entry,
            id: last.id,
          });
          return updated;
        }
      }

      logIdRef.current += 1;
      const item: ConsoleLogEntry = {
        id: logIdRef.current,
        ...entry,
      };
      if (prev.length >= MAX_CONSOLE_LOGS) {
        return [...prev.slice(prev.length - MAX_CONSOLE_LOGS + 1), item];
      }
      return [...prev, item];
    });
  }, []);

  useEffect(() => {
    if (!isRunning) {
      return;
    }
    if (startedAtRef.current === null) {
      startedAtRef.current = Date.now();
    }
    const timer = window.setInterval(() => {
      if (startedAtRef.current !== null) {
        setElapsedMs(Date.now() - startedAtRef.current);
      }
    }, 500);
    return () => window.clearInterval(timer);
  }, [isRunning]);

  useEffect(() => {
    if (!isTauriRuntime()) {
      return;
    }

    let disposed = false;
    let unlistenEventFn: (() => void) | null = null;
    let unlistenLogFn: (() => void) | null = null;

    const handleEvent = (event: PipelineEvent) => {
      const { stage, status, percent, data } = event;
      const translated = translateStageMessage(event);
      setStatusMessage(translated);

      if (typeof data.project_dir === "string" && data.project_dir.length > 0) {
        setProjectDir(data.project_dir);
      }

      if (stage === "done") {
        setIsRunning(false);
        setIsCancelling(false);
        setCompletedRunCount((n) => n + 1);
        if (startedAtRef.current !== null) {
          setElapsedMs(Date.now() - startedAtRef.current);
        }
        return;
      }

      setStages((prev) => {
        const next = { ...prev };
        const current = next[stage];
        if (!current) {
          return prev;
        }

        if (status === "started") {
          next[stage] = {
            ...current,
            status: "active",
            percent: Math.max(current.percent, percent),
            detail: translated,
          };
          if (stage === "render" && onlyRenderRef.current) {
            next.transcribe = {
              status: "skipped",
              percent: 0,
              cached: false,
              detail: "Omitido",
            };
            next.analyze = {
              status: "skipped",
              percent: 0,
              cached: false,
              detail: "Omitido",
            };
          }
        } else if (status === "progress") {
          next[stage] = {
            ...current,
            status: "active",
            percent,
            detail: translated,
          };
        } else if (status === "completed") {
          next[stage] = {
            status: "completed",
            percent: 100,
            cached: Boolean(data.cached),
            detail: translated,
          };
          if (stage === "download" && onlyRenderRef.current) {
            next.transcribe = {
              status: "skipped",
              percent: 0,
              cached: false,
              detail: "Omitido",
            };
            next.analyze = {
              status: "skipped",
              percent: 0,
              cached: false,
              detail: "Omitido",
            };
          }
        } else if (status === "error") {
          next[stage] = {
            ...current,
            status: "error",
            detail: translated,
          };
        } else if (status === "cancelled") {
          next[stage] = {
            ...current,
            status: "cancelled",
            detail: translated,
          };
        }
        return next;
      });

      if (stage === "render" && status === "progress" && typeof data.path === "string") {
        const path = data.path;
        const index =
          typeof data.current_clip === "number" ? data.current_clip : 1;
        const total =
          typeof data.total_clips === "number" ? data.total_clips : index;
        const title =
          typeof data.title === "string" && data.title.trim().length > 0
            ? data.title
            : `Clip ${String(index).padStart(2, "0")}`;
        const start = typeof data.start === "number" ? data.start : 0;
        const end = typeof data.end === "number" ? data.end : start;
        const rawScore = data.viral_score ?? data.score;
        const viralScore =
          typeof rawScore === "number" && Number.isFinite(rawScore)
            ? rawScore
            : null;
        const topic = typeof data.topic === "string" ? data.topic : null;

        const clip: RenderedClip = {
          index,
          total,
          path,
          title,
          start,
          end,
          viralScore,
          topic,
          renderedAt: Date.now(),
        };

        setClips((prev) => {
          const existingIdx = prev.findIndex(
            (item) => item.index === clip.index || item.path === clip.path,
          );
          if (existingIdx >= 0) {
            const copy = [...prev];
            copy[existingIdx] = clip;
            return copy;
          }
          return [...prev, clip].sort((a, b) => a.index - b.index);
        });
      }

      if (status === "error") {
        setErrorMessage(event.message || "Error inesperado en el pipeline");
        setIsRunning(false);
        setIsCancelling(false);
      } else if (status === "cancelled") {
        setWasCancelled(true);
        setIsRunning(false);
        setIsCancelling(false);
      }
    };

    listen<PipelineEvent>("pipeline-event", (msg) => {
      handleEvent(msg.payload);
    }).then((unlisten) => {
      if (disposed) {
        unlisten();
      } else {
        unlistenEventFn = unlisten;
      }
    });

    listen<PipelineLogEvent>("pipeline-log", (msg) => {
      appendLog(msg.payload);
    }).then((unlisten) => {
      if (disposed) {
        unlisten();
      } else {
        unlistenLogFn = unlisten;
      }
    });

    return () => {
      disposed = true;
      if (unlistenEventFn) {
        unlistenEventFn();
      }
      if (unlistenLogFn) {
        unlistenLogFn();
      }
    };
  }, [appendLog]);

  const start = useCallback(async (options: PipelineOptions) => {
    if (!isTauriRuntime()) {
      setErrorMessage(
        "El runtime de Tauri no está disponible en esta vista previa del navegador.",
      );
      return;
    }

    onlyRenderRef.current = options.onlyRender;
    setOnlyRenderRun(options.onlyRender);
    setStages(createInitialStages());
    setClips([]);
    setProjectDir(null);
    setErrorMessage(null);
    setWasCancelled(false);
    setElapsedMs(0);
    setLogs([]);
    setLastCommand(null);
    startedAtRef.current = Date.now();
    setStatusMessage("Iniciando pipeline...");
    setIsRunning(true);
    setIsCancelling(false);

    try {
      await invoke("start_pipeline", { options });
    } catch (err) {
      const msg = typeof err === "string" ? err : err instanceof Error ? err.message : String(err);
      appendLog({
        timestamp: new Date().toISOString(),
        stream: "stderr",
        level: "error",
        text: msg,
      });
      setErrorMessage(msg);
      setStatusMessage("No se pudo iniciar el pipeline");
      setIsRunning(false);
      setIsCancelling(false);
    }
  }, [appendLog]);

  const cancel = useCallback(async () => {
    if (!isTauriRuntime()) {
      return;
    }
    setIsCancelling(true);
    setStatusMessage("Cancelando proceso...");
    try {
      await invoke<boolean>("cancel_pipeline");
    } catch (err) {
      const msg = typeof err === "string" ? err : err instanceof Error ? err.message : String(err);
      setErrorMessage(msg);
      setIsCancelling(false);
    }
  }, []);

  const clearError = useCallback(() => {
    setErrorMessage(null);
    setWasCancelled(false);
  }, []);

  const clearLogs = useCallback(() => {
    setLogs([]);
    setLastCommand(null);
  }, []);

  const overallPercent = computeOverallPercent(stages, onlyRenderRun);

  return {
    isRunning,
    isCancelling,
    stages,
    overallPercent,
    statusMessage,
    errorMessage,
    wasCancelled,
    projectDir,
    clips,
    elapsedMs,
    logs,
    lastCommand,
    completedRunCount,
    start,
    cancel,
    clearError,
    clearLogs,
  };
}
