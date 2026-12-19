import { useMemo, useState } from "react";
import {
  ArrowLeft,
  Folder,
  FolderOpen,
  RefreshCw,
  Search,
  X,
} from "lucide-react";
import { ClipGallery } from "./ClipGallery";
import { formatProjectDate } from "../lib/format";
import type { ProjectSummary } from "../types/pipeline";

interface LibraryViewProps {
  projects: ProjectSummary[];
  loading: boolean;
  onRefresh: () => void;
  onOpenFolder: (path: string) => void;
}

export function LibraryView({
  projects,
  loading,
  onRefresh,
  onOpenFolder,
}: LibraryViewProps) {
  const [selectedProjectId, setSelectedProjectId] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");

  const selectedProject = useMemo(
    () =>
      selectedProjectId
        ? projects.find((project) => project.id === selectedProjectId) ?? null
        : null,
    [projects, selectedProjectId],
  );

  const normalizedQuery = searchQuery.trim().toLowerCase();
  const filteredProjects = useMemo(() => {
    if (!normalizedQuery) {
      return projects;
    }
    return projects.filter(
      (project) =>
        project.title.toLowerCase().includes(normalizedQuery) ||
        project.id.toLowerCase().includes(normalizedQuery),
    );
  }, [projects, normalizedQuery]);

  if (selectedProject) {
    const clipLabel = `${selectedProject.clipCount} ${
      selectedProject.clipCount === 1 ? "clip" : "clips"
    }`;

    return (
      <div className="library-shell">
        <div className="library-detail-header">
          <div className="library-detail-left">
            <button
              type="button"
              className="btn btn-compact"
              onClick={() => setSelectedProjectId(null)}
            >
              <ArrowLeft size={13} />
              Volver a Biblioteca
            </button>

            <h2 className="library-detail-title" title={selectedProject.title}>
              {selectedProject.title}
            </h2>

            <span
              className={`source-badge ${
                selectedProject.sourceType === "youtube" ? "youtube" : ""
              }`}
            >
              {selectedProject.sourceType === "youtube" ? "YouTube" : "Local"}
            </span>

            <span className="count-pill">{clipLabel}</span>

            <span className="library-detail-date mono">
              {formatProjectDate(selectedProject.updatedAt)}
            </span>
          </div>

          <div className="library-detail-right">
            <button
              type="button"
              className="btn btn-compact"
              onClick={() => onOpenFolder(selectedProject.clipsDir)}
              title="Abrir carpeta de clips en el Explorador"
            >
              <FolderOpen size={13} />
              Abrir carpeta
            </button>
            <button
              type="button"
              className="icon-btn"
              onClick={onRefresh}
              disabled={loading}
              title="Actualizar biblioteca"
              aria-label="Actualizar biblioteca"
            >
              <RefreshCw size={13} className={loading ? "spin" : undefined} />
            </button>
          </div>
        </div>

        <ClipGallery
          clips={selectedProject.clips}
          isRunning={false}
          onOpenClipFolder={onOpenFolder}
          hideHeader
        />
      </div>
    );
  }

  const countLabel = normalizedQuery
    ? `${filteredProjects.length} / ${projects.length}`
    : `${projects.length} ${projects.length === 1 ? "proyecto" : "proyectos"}`;

  return (
    <div className="library-shell">
      <div className="library-toolbar">
        <div className="library-toolbar-left">
          <h2 className="gallery-title">Biblioteca de proyectos</h2>
          <span className="count-pill">{countLabel}</span>
        </div>

        <div className="library-toolbar-right">
          <div className="library-search-wrap">
            <Search size={13} className="library-search-icon" aria-hidden="true" />
            <input
              type="text"
              className="library-search-input"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Buscar por título..."
              aria-label="Buscar proyectos por título"
            />
            {searchQuery && (
              <button
                type="button"
                className="library-search-clear"
                onClick={() => setSearchQuery("")}
                aria-label="Limpiar búsqueda"
              >
                <X size={12} />
              </button>
            )}
          </div>

          <button
            type="button"
            className="btn btn-compact"
            onClick={onRefresh}
            disabled={loading}
            title="Actualizar biblioteca de proyectos"
          >
            <RefreshCw size={13} className={loading ? "spin" : undefined} />
            Actualizar
          </button>
        </div>
      </div>

      <main className="library-pane">
        {filteredProjects.length === 0 ? (
          <div className="empty-state">
            <Folder size={28} strokeWidth={1.5} />
            <p className="empty-title">
              {projects.length === 0
                ? loading
                  ? "Escaneando proyectos..."
                  : "No hay proyectos con clips renderizados"
                : "Sin coincidencias para la búsqueda"}
            </p>
            <p className="empty-subtitle">
              {projects.length === 0
                ? "Genera clips desde la pestaña Estudio y cada proyecto aparecerá aquí organizado por carpeta."
                : `Ningún proyecto coincide con "${searchQuery.trim()}".`}
            </p>
          </div>
        ) : (
          <div className="library-grid">
            {filteredProjects.map((project) => {
              const clipLabel = `${project.clipCount} ${
                project.clipCount === 1 ? "clip" : "clips"
              }`;
              const isYouTube = project.sourceType === "youtube";

              return (
                <article
                  key={project.id}
                  className="project-card"
                  role="button"
                  tabIndex={0}
                  onClick={() => setSelectedProjectId(project.id)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      setSelectedProjectId(project.id);
                    }
                  }}
                >
                  <div className="project-card-main">
                    <div className="project-card-top">
                      <span className="project-folder-icon" aria-hidden="true">
                        <Folder size={15} />
                      </span>
                      <div className="project-card-badges">
                        <span
                          className={`source-badge ${isYouTube ? "youtube" : ""}`}
                        >
                          {isYouTube ? "YouTube" : "Local"}
                        </span>
                        <span className="count-pill">{clipLabel}</span>
                      </div>
                    </div>

                    <h3 className="project-card-title" title={project.title}>
                      {project.title}
                    </h3>

                    <span className="project-card-id mono" title={project.source ?? project.id}>
                      {project.id}
                    </span>
                  </div>

                  <footer className="project-card-footer">
                    <span className="project-date mono">
                      {formatProjectDate(project.updatedAt)}
                    </span>
                    <button
                      type="button"
                      className="btn btn-compact"
                      onClick={(e) => {
                        e.stopPropagation();
                        onOpenFolder(project.clipsDir);
                      }}
                      title="Abrir carpeta en el Explorador"
                    >
                      <FolderOpen size={12} />
                      Abrir
                    </button>
                  </footer>
                </article>
              );
            })}
          </div>
        )}
      </main>
    </div>
  );
}
