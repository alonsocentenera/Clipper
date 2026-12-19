import { convertFileSrc } from "@tauri-apps/api/core";
import { Film, FolderOpen } from "lucide-react";
import { formatDuration, formatTimestamp, isTauriRuntime } from "../lib/format";
import type { RenderedClip } from "../types/pipeline";

interface ClipGalleryProps {
  clips: RenderedClip[];
  isRunning: boolean;
  onOpenClipFolder: (clipPath: string) => void;
  hideHeader?: boolean;
}

export function ClipGallery({
  clips,
  isRunning,
  onOpenClipFolder,
  hideHeader = false,
}: ClipGalleryProps) {
  return (
    <main className="gallery-pane">
      {!hideHeader && (
        <div className="gallery-header">
          <div className="gallery-title-row">
            <h2 className="gallery-title">Clips generados</h2>
            <span className="count-pill">{clips.length}</span>
          </div>
        </div>
      )}

      {clips.length === 0 ? (
        <div className="empty-state">
          <Film size={28} strokeWidth={1.5} />
          <p className="empty-title">
            {isRunning ? "Esperando el primer clip renderizado" : "Sin clips en esta sesión"}
          </p>
          <p className="empty-subtitle">
            {isRunning
              ? "Cada clip aparecerá aquí en cuanto finalice su renderizado NVENC."
              : "Introduce una URL de YouTube o selecciona un vídeo local en el panel izquierdo y pulsa Generar clips."}
          </p>
        </div>
      ) : (
        <div className="gallery-grid">
          {clips.map((clip) => {
            const videoSrc = isTauriRuntime()
              ? convertFileSrc(clip.path)
              : clip.path;
            const numLabel = `#${String(clip.index).padStart(2, "0")}`;

            return (
              <article key={`${clip.index}-${clip.path}`} className="clip-card">
                <header className="clip-card-header">
                  <div className="clip-card-badges">
                    <span className="clip-index">{numLabel}</span>
                    {clip.viralScore !== null && (
                      <span className="score-badge">{clip.viralScore}/10</span>
                    )}
                  </div>
                  <h3 className="clip-title" title={clip.title}>
                    {clip.title}
                  </h3>
                </header>

                <div className="clip-monitor">
                  <video
                    key={`${clip.path}-${clip.renderedAt}`}
                    className="clip-video"
                    src={videoSrc}
                    controls
                    preload="metadata"
                    playsInline
                  />
                </div>

                <footer className="clip-card-footer">
                  <div className="clip-times">
                    <span>
                      {formatTimestamp(clip.start)}–{formatTimestamp(clip.end)}
                    </span>
                    <span className="clip-duration">
                      ({formatDuration(clip.start, clip.end)})
                    </span>
                  </div>
                  <button
                    type="button"
                    className="btn btn-compact"
                    onClick={() => onOpenClipFolder(clip.path)}
                    title="Mostrar en el Explorador"
                  >
                    <FolderOpen size={12} />
                    Carpeta
                  </button>
                </footer>
              </article>
            );
          })}
        </div>
      )}
    </main>
  );
}
