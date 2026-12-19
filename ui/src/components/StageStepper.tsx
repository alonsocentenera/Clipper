import { AlertCircle, Check, FolderOpen, Loader2, Minus, Square } from "lucide-react";
import { formatElapsed } from "../lib/format";
import type { StageId, StageState } from "../types/pipeline";

interface StageStepperProps {
  stages: Record<StageId, StageState>;
  overallPercent: number;
  statusMessage: string;
  isRunning: boolean;
  elapsedMs: number;
  projectDir: string | null;
  hasError: boolean;
  onOpenProjectFolder: () => void;
}

const STAGE_ITEMS: { id: StageId; num: string; label: string }[] = [
  { id: "download", num: "01", label: "Descarga" },
  { id: "transcribe", num: "02", label: "Transcripción" },
  { id: "analyze", num: "03", label: "Análisis IA" },
  { id: "render", num: "04", label: "Renderizado" },
];

export function StageStepper({
  stages,
  overallPercent,
  statusMessage,
  isRunning,
  elapsedMs,
  projectDir,
  hasError,
  onOpenProjectFolder,
}: StageStepperProps) {
  const fillClass = hasError
    ? "error"
    : !isRunning && overallPercent === 100
      ? "completed"
      : "";

  return (
    <section className="stepper-panel">
      <div className="stepper-grid">
        {STAGE_ITEMS.map(({ id, num, label }) => {
          const st = stages[id];
          const statusLabel =
            st.status === "skipped"
              ? "Omitido"
              : st.status === "cancelled"
                ? "Cancelado"
                : st.status === "error"
                  ? "Error"
                  : st.status === "completed"
                    ? "Listo"
                    : st.status === "active"
                      ? "En curso"
                      : "Pendiente";

          return (
            <div key={id} className={`stage-card ${st.status}`}>
              <div className="stage-top">
                <div className="stage-index-name">
                  <span className="stage-num">{num}</span>
                  <span className="stage-name">{label}</span>
                </div>
                {st.status === "active" && (
                  <Loader2 size={13} color="#F59E0B" className="spin" />
                )}
                {st.status === "completed" && <Check size={13} color="#22C55E" />}
                {st.status === "error" && <AlertCircle size={13} color="#EF4444" />}
                {st.status === "cancelled" && <Square size={10} color="#F59E0B" />}
                {st.status === "skipped" && <Minus size={13} color="#7E8696" />}
              </div>

              <div className="stage-meta">
                <span>{statusLabel}</span>
                <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  {st.cached && <span className="cached-badge">CACHÉ</span>}
                  <span className="stage-pct">
                    {st.status === "skipped" ? "—" : `${st.percent}%`}
                  </span>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      <div className="progress-track" role="progressbar" aria-valuenow={overallPercent} aria-valuemin={0} aria-valuemax={100}>
        <div
          className={`progress-fill ${fillClass}`}
          style={{ width: `${overallPercent}%` }}
        />
      </div>

      <div className="telemetry-bar">
        <div className="telemetry-left">
          <span className="telemetry-status" title={statusMessage}>
            {statusMessage}
          </span>
        </div>

        <div className="telemetry-right">
          <span className="telemetry-metric">
            <strong>{overallPercent}%</strong>
          </span>
          {(isRunning || elapsedMs > 0) && (
            <span className="telemetry-metric">{formatElapsed(elapsedMs)}</span>
          )}
          <button
            type="button"
            className="btn btn-compact"
            disabled={!projectDir}
            onClick={onOpenProjectFolder}
            title={projectDir ?? "Disponible tras iniciar la descarga"}
          >
            <FolderOpen size={12} />
            Abrir carpeta
          </button>
        </div>
      </div>
    </section>
  );
}
