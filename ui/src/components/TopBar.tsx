import { RefreshCw } from "lucide-react";
import type { EnvironmentStatus, StudioTab } from "../types/pipeline";

interface TopBarProps {
  env: EnvironmentStatus | null;
  checkingEnv: boolean;
  onRefreshEnv: () => void;
  activeTab: StudioTab;
  onTabChange: (tab: StudioTab) => void;
  projectCount: number;
  isRunning: boolean;
}

export function TopBar({
  env,
  checkingEnv,
  onRefreshEnv,
  activeTab,
  onTabChange,
  projectCount,
  isRunning,
}: TopBarProps) {
  const pythonLabel = !env
    ? "Verificando..."
    : env.pythonAvailable
      ? env.pythonVersion ?? "Disponible"
      : "No encontrado";

  const ollamaLabel = !env
    ? "Verificando..."
    : env.ollamaReachable
      ? `Activo (${env.ollamaModels.length} ${env.ollamaModels.length === 1 ? "modelo" : "modelos"})`
      : "Desconectado";

  return (
    <header className="topbar">
      <div className="topbar-left">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <svg width="14" height="14" viewBox="0 0 16 16" fill="none">
              <rect
                x="4.25"
                y="1.75"
                width="7.5"
                height="12.5"
                rx="1"
                stroke="#F59E0B"
                strokeWidth="1.5"
              />
              <path d="M1.5 9.6L14.5 6.4" stroke="#F59E0B" strokeWidth="1.4" strokeLinecap="square" />
            </svg>
          </div>
          <span className="brand-title">CLIPPER STUDIO</span>
          <span className="brand-version">V1</span>
        </div>

        <nav className="topbar-tabs" role="tablist" aria-label="Vistas de Clipper Studio">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "studio"}
            className={`topbar-tab ${activeTab === "studio" ? "active" : ""}`}
            onClick={() => onTabChange("studio")}
          >
            {isRunning && <span className="topbar-tab-dot" title="Proceso en ejecución" />}
            Estudio
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "library"}
            className={`topbar-tab ${activeTab === "library" ? "active" : ""}`}
            onClick={() => onTabChange("library")}
          >
            Biblioteca
            <span className="topbar-tab-count mono">{projectCount}</span>
          </button>
        </nav>
      </div>

      <div className="env-strip">
        <div
          className="env-pill"
          title={env?.pythonPath ?? "Entorno virtual .venv Python"}
        >
          <span
            className={`env-led ${env ? (env.pythonAvailable ? "ok" : "warn") : ""}`}
          />
          <span className="env-pill-label">.venv</span>
          <span className="mono">{pythonLabel}</span>
        </div>

        <div
          className="env-pill"
          title={
            env?.ollamaModels.length
              ? env.ollamaModels.join(", ")
              : "http://localhost:11434/api/tags"
          }
        >
          <span
            className={`env-led ${env ? (env.ollamaReachable ? "ok" : "warn") : ""}`}
          />
          <span className="env-pill-label">Ollama</span>
          <span className="mono">{ollamaLabel}</span>
        </div>

        <button
          type="button"
          className="icon-btn"
          onClick={onRefreshEnv}
          disabled={checkingEnv}
          title="Comprobar entorno"
          aria-label="Comprobar entorno"
        >
          <RefreshCw size={13} className={checkingEnv ? "spin" : undefined} />
        </button>
      </div>
    </header>
  );
}
