import type { PipelineEvent } from "../types/pipeline";

export function formatTimestamp(seconds: number): string {
  const safe = Math.max(0, Math.floor(seconds));
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = safe % 60;
  const mm = String(mins).padStart(2, "0");
  const ss = String(secs).padStart(2, "0");
  if (hrs > 0) {
    return `${String(hrs).padStart(2, "0")}:${mm}:${ss}`;
  }
  return `${mm}:${ss}`;
}

export function formatDuration(start: number, end: number): string {
  const duration = Math.max(0, end - start);
  return `${duration.toFixed(1)}s`;
}

export function formatElapsed(ms: number): string {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function isYouTubeSource(source: string): boolean {
  const trimmed = source.trim().toLowerCase();
  return (
    trimmed.startsWith("http://") ||
    trimmed.startsWith("https://") ||
    trimmed.includes("youtube.com") ||
    trimmed.includes("youtu.be")
  );
}

export function translateStageMessage(event: PipelineEvent): string {
  const { stage, status, data, message } = event;

  if (status === "error") {
    return message || "Error en la ejecución del pipeline";
  }
  if (status === "cancelled") {
    return "Proceso cancelado";
  }

  switch (stage) {
    case "download":
      if (status === "started") return "Preparando vídeo y audio...";
      if (status === "completed") {
        return data.cached ? "Fuente recuperada de caché" : "Descarga completada";
      }
      return message;
    case "transcribe":
      if (status === "started") return "Iniciando transcripción con Faster-Whisper...";
      if (status === "progress") {
        const secs = typeof data.seconds === "number" ? Math.round(data.seconds) : null;
        const total = typeof data.total_seconds === "number" ? Math.round(data.total_seconds) : null;
        if (secs !== null && total !== null) {
          return `Transcribiendo ${formatTimestamp(secs)} / ${formatTimestamp(total)}`;
        }
        return `Transcribiendo (${event.percent}%)`;
      }
      if (status === "completed") {
        return data.cached ? "Transcripción recuperada de caché" : "Transcripción completada";
      }
      return message;
    case "analyze":
      if (status === "started") return "Analizando mejores clips con Ollama...";
      if (status === "progress") {
        const cur = data.current_chunk;
        const total = data.total_chunks;
        if (typeof cur === "number" && typeof total === "number") {
          return `Analizando bloque ${cur} / ${total}`;
        }
        return `Analizando (${event.percent}%)`;
      }
      if (status === "completed") {
        return data.cached ? "Análisis recuperado de caché" : "Selección de clips completada";
      }
      return message;
    case "render":
      if (status === "started") {
        const total = typeof data.total_clips === "number" ? data.total_clips : 0;
        return total > 0 ? `Renderizando ${total} clip${total === 1 ? "" : "s"}...` : "Sin clips para renderizar";
      }
      if (status === "progress") {
        const cur = data.current_clip;
        const total = data.total_clips;
        if (typeof cur === "number" && typeof total === "number") {
          return `Clip ${cur} / ${total} renderizado`;
        }
        return `Renderizando (${event.percent}%)`;
      }
      if (status === "completed") return "Renderizado completado";
      return message;
    case "done":
      return "Pipeline finalizado";
    default:
      return message;
  }
}

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export function joinPath(base: string, child: string): string {
  const sep = base.includes("\\") ? "\\" : "/";
  const trimmed = base.replace(/[\\/]+$/, "");
  return `${trimmed}${sep}${child}`;
}

export function formatLogTimestamp(raw: string): string {
  const parsed = new Date(raw);
  if (Number.isNaN(parsed.getTime())) {
    return raw.slice(0, 8);
  }
  const hh = String(parsed.getHours()).padStart(2, "0");
  const mm = String(parsed.getMinutes()).padStart(2, "0");
  const ss = String(parsed.getSeconds()).padStart(2, "0");
  return `${hh}:${mm}:${ss}`;
}

export function formatProjectDate(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return iso;
  }
  const dd = String(parsed.getDate()).padStart(2, "0");
  const mo = String(parsed.getMonth() + 1).padStart(2, "0");
  const yyyy = parsed.getFullYear();
  const hh = String(parsed.getHours()).padStart(2, "0");
  const mm = String(parsed.getMinutes()).padStart(2, "0");
  return `${dd}/${mo}/${yyyy} ${hh}:${mm}`;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) {
    return "0 B";
  }

  const kb = 1024;
  const mb = kb * 1024;
  const gb = mb * 1024;
  const tb = gb * 1024;

  if (bytes < kb) {
    return `${Math.round(bytes)} B`;
  }
  if (bytes < mb) {
    const val = bytes / kb;
    return `${val < 10 ? val.toFixed(1) : Math.round(val)} KB`;
  }
  if (bytes < gb) {
    const val = bytes / mb;
    return `${val < 100 ? val.toFixed(1) : Math.round(val)} MB`;
  }
  if (bytes < tb) {
    return `${(bytes / gb).toFixed(2)} GB`;
  }
  return `${(bytes / tb).toFixed(2)} TB`;
}
