import { useState, type KeyboardEvent } from "react";
import { FolderOpen, Minus, Play, Plus, Square, X } from "lucide-react";
import { isYouTubeSource } from "../lib/format";
import type { LayoutMode, PipelineOptions } from "../types/pipeline";

interface ControlRailProps {
  isRunning: boolean;
  isCancelling: boolean;
  onStart: (options: PipelineOptions) => void;
  onCancel: () => void;
  onPickFile: () => Promise<string | null>;
}

const LAYOUT_OPTIONS: { value: LayoutMode; label: string; hint: string }[] = [
  {
    value: "auto",
    label: "Auto",
    hint: "Detecta webcam automáticamente para elegir split o estándar.",
  },
  {
    value: "standard",
    label: "Estándar",
    hint: "Vídeo 16:9 centrado sobre fondo difuminado en formato 9:16.",
  },
  {
    value: "split",
    label: "Split",
    hint: "Pantalla dividida vertical con webcam arriba y contenido abajo.",
  },
];

export function ControlRail({
  isRunning,
  isCancelling,
  onStart,
  onCancel,
  onPickFile,
}: ControlRailProps) {
  const [source, setSource] = useState("");
  const [layout, setLayout] = useState<LayoutMode>("auto");
  const [minScore, setMinScore] = useState(7);
  const [maxClipsText, setMaxClipsText] = useState("");
  const [prompt, setPrompt] = useState("");
  const [onlyRender, setOnlyRender] = useState(false);

  const trimmedSource = source.trim();
  const sourceType =
    trimmedSource.length === 0
      ? null
      : isYouTubeSource(trimmedSource)
        ? "YOUTUBE"
        : "LOCAL";

  const activeLayout =
    LAYOUT_OPTIONS.find((opt) => opt.value === layout) ?? LAYOUT_OPTIONS[0];

  const trimmedMaxClips = maxClipsText.trim();
  const isMaxClipsEmpty = trimmedMaxClips.length === 0;
  const parsedMaxClips = isMaxClipsEmpty
    ? null
    : /^\d+$/.test(trimmedMaxClips)
      ? Number.parseInt(trimmedMaxClips, 10)
      : Number.NaN;
  const maxClipsValid =
    parsedMaxClips === null ||
    (Number.isSafeInteger(parsedMaxClips) && parsedMaxClips >= 1);

  const canSubmit = trimmedSource.length > 0 && maxClipsValid && !isRunning;
  const maxClipsDisabled = isRunning || onlyRender;
  const canDecrementMaxClips =
    !maxClipsDisabled && parsedMaxClips !== null && maxClipsValid;

  const handleIncrementMaxClips = () => {
    if (maxClipsDisabled) {
      return;
    }
    if (parsedMaxClips === null || !maxClipsValid) {
      setMaxClipsText("1");
      return;
    }
    setMaxClipsText(String(parsedMaxClips + 1));
  };

  const handleDecrementMaxClips = () => {
    if (maxClipsDisabled || parsedMaxClips === null || !maxClipsValid) {
      return;
    }
    if (parsedMaxClips <= 1) {
      setMaxClipsText("");
      return;
    }
    setMaxClipsText(String(parsedMaxClips - 1));
  };

  const handleMaxClipsKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "ArrowUp") {
      e.preventDefault();
      handleIncrementMaxClips();
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      handleDecrementMaxClips();
    }
  };

  const handleBrowse = async () => {
    const selected = await onPickFile();
    if (selected) {
      setSource(selected);
    }
  };

  const handleSubmit = () => {
    if (!canSubmit) {
      return;
    }
    onStart({
      source: trimmedSource,
      layout,
      minScore,
      maxClips: parsedMaxClips,
      prompt: prompt.trim().length > 0 ? prompt.trim() : null,
      onlyRender,
    });
  };

  return (
    <aside className="control-rail">
      <div className="rail-scroll">
        <section className="panel-section">
          <div className="section-header">
            <span className="section-title">Fuente</span>
            {sourceType && (
              <span
                className={`source-badge ${sourceType === "YOUTUBE" ? "youtube" : ""}`}
              >
                {sourceType}
              </span>
            )}
          </div>

          <div className="source-row">
            <input
              type="text"
              className="text-input"
              value={source}
              disabled={isRunning}
              onChange={(e) => setSource(e.target.value)}
              placeholder="URL de YouTube o ruta local..."
            />
            <button
              type="button"
              className="btn"
              onClick={handleBrowse}
              disabled={isRunning}
              title="Seleccionar vídeo local"
            >
              <FolderOpen size={14} />
              Archivo
            </button>
          </div>
          <p className="field-hint">Formatos locales: .mp4, .mkv, .mov, .webm</p>
        </section>

        <section className="panel-section">
          <div className="section-header">
            <span className="section-title">Composición</span>
            <span className="source-badge">9:16</span>
          </div>

          <div className="segmented" role="radiogroup" aria-label="Layout de vídeo">
            {LAYOUT_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                role="radio"
                aria-checked={layout === opt.value}
                disabled={isRunning}
                className={`segmented-btn ${layout === opt.value ? "active" : ""}`}
                onClick={() => setLayout(opt.value)}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <p className="field-hint">{activeLayout.hint}</p>
        </section>

        <section className={`panel-section ${onlyRender ? "dimmed" : ""}`}>
          <div className="section-header">
            <span className="section-title">Selección IA</span>
            {onlyRender && <span className="source-badge">OMITIDO</span>}
          </div>

          <div className="field-group">
            <div className="field-label-row">
              <label htmlFor="min-score-slider" className="field-label">
                Puntuación mínima
              </label>
              <span className="field-readout">{minScore} / 10</span>
            </div>
            <input
              id="min-score-slider"
              type="range"
              className="range-slider"
              min={1}
              max={10}
              step={1}
              value={minScore}
              disabled={isRunning || onlyRender}
              onChange={(e) => setMinScore(Number(e.target.value))}
            />
            <div className="range-ticks">
              <span>1</span>
              <span>5</span>
              <span>10</span>
            </div>
          </div>

          <div className="field-group">
            <div className="field-label-row">
              <label htmlFor="max-clips-input" className="field-label">
                Máximo de clips
              </label>
              {isMaxClipsEmpty ? (
                <span className="stepper-status-pill">Sin límite</span>
              ) : (
                <button
                  type="button"
                  className="stepper-reset-btn"
                  disabled={maxClipsDisabled}
                  onClick={() => setMaxClipsText("")}
                  title="Restablecer a sin límite"
                >
                  Sin límite
                </button>
              )}
            </div>
            <div
              className={`studio-stepper ${!maxClipsValid ? "invalid" : ""} ${
                maxClipsDisabled ? "disabled" : ""
              }`}
            >
              <button
                type="button"
                className="stepper-btn"
                disabled={!canDecrementMaxClips}
                onClick={handleDecrementMaxClips}
                aria-label="Disminuir máximo de clips"
                title={
                  parsedMaxClips === 1
                    ? "Volver a sin límite"
                    : "Disminuir en 1"
                }
              >
                <Minus size={13} />
              </button>
              <div className="stepper-value-wrap">
                <input
                  id="max-clips-input"
                  type="number"
                  inputMode="numeric"
                  className={`stepper-input mono ${!isMaxClipsEmpty ? "has-clear" : ""}`}
                  min={1}
                  step={1}
                  value={maxClipsText}
                  disabled={maxClipsDisabled}
                  onChange={(e) => setMaxClipsText(e.target.value)}
                  onKeyDown={handleMaxClipsKeyDown}
                  placeholder="Sin límite"
                />
                {!isMaxClipsEmpty && (
                  <button
                    type="button"
                    className="stepper-clear-btn"
                    disabled={maxClipsDisabled}
                    onClick={() => setMaxClipsText("")}
                    aria-label="Limpiar límite de clips"
                    title="Limpiar límite"
                  >
                    <X size={11} />
                  </button>
                )}
              </div>
              <button
                type="button"
                className="stepper-btn"
                disabled={maxClipsDisabled}
                onClick={handleIncrementMaxClips}
                aria-label="Aumentar máximo de clips"
                title={isMaxClipsEmpty ? "Establecer en 1" : "Aumentar en 1"}
              >
                <Plus size={13} />
              </button>
            </div>
            {!maxClipsValid && (
              <p className="field-hint field-error">
                Debe ser un número entero mayor o igual a 1.
              </p>
            )}
          </div>

          <div className="field-group">
            <div className="field-label-row">
              <label htmlFor="prompt-input" className="field-label">
                Instrucción personalizada
              </label>
              <span className="field-hint">--prompt</span>
            </div>
            <textarea
              id="prompt-input"
              className="text-area"
              value={prompt}
              disabled={isRunning || onlyRender}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Ej: 0:00 al 0:45 o momentos de risa..."
            />
          </div>
        </section>

        <section className="panel-section">
          <div className="section-header">
            <span className="section-title">Opciones</span>
          </div>

          <div
            className="toggle-row"
            onClick={() => {
              if (!isRunning) {
                setOnlyRender((v) => !v);
              }
            }}
          >
            <div className="toggle-text">
              <span className="field-label">Solo renderizar</span>
              <span className="field-hint">
                Reutiliza clips.json y words.json existentes
              </span>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={onlyRender}
              disabled={isRunning}
              className={`toggle-switch ${onlyRender ? "checked" : ""}`}
              onClick={(e) => {
                e.stopPropagation();
                setOnlyRender((v) => !v);
              }}
            >
              <span className="toggle-knob" />
            </button>
          </div>
        </section>
      </div>

      <div className="rail-footer">
        {!isRunning ? (
          <button
            type="button"
            className="btn btn-primary"
            disabled={!canSubmit}
            onClick={handleSubmit}
          >
            <Play size={14} fill="currentColor" />
            Generar clips
          </button>
        ) : (
          <button
            type="button"
            className="btn btn-danger"
            disabled={isCancelling}
            onClick={onCancel}
          >
            <Square size={12} fill="currentColor" />
            {isCancelling ? "Cancelando..." : "Cancelar"}
          </button>
        )}
      </div>
    </aside>
  );
}
