import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  ArrowLeft,
  Check,
  Folder,
  FolderOpen,
  Pencil,
  RefreshCw,
  Search,
  Trash2,
  X,
} from "lucide-react";
import { ClipGallery } from "./ClipGallery";
import { formatBytes, formatProjectDate } from "../lib/format";
import type { ProjectSourceType, ProjectSummary } from "../types/pipeline";

const MAX_TITLE_LENGTH = 160;

interface LibraryViewProps {
  projects: ProjectSummary[];
  loading: boolean;
  isRunning: boolean;
  onRefresh: () => void;
  onOpenFolder: (path: string) => void;
  onRenameProject: (projectId: string, newTitle: string) => Promise<void>;
  onDeleteProject: (projectId: string) => Promise<void>;
}

function sourceTypeLabel(sourceType: ProjectSourceType): string {
  if (sourceType === "youtube") return "YouTube";
  if (sourceType === "local") return "Local";
  return "Desconocido";
}

function extractErrorMessage(err: unknown): string {
  if (typeof err === "string") return err;
  if (err instanceof Error) return err.message;
  return String(err);
}

export function LibraryView({
  projects,
  loading,
  isRunning,
  onRefresh,
  onOpenFolder,
  onRenameProject,
  onDeleteProject,
}: LibraryViewProps) {
  const [selectedProjectId, setSelectedProjectId] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [actionError, setActionError] = useState<string | null>(null);

  const [editingProjectId, setEditingProjectId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState("");
  const [savingRename, setSavingRename] = useState(false);

  const [deleteTarget, setDeleteTarget] = useState<ProjectSummary | null>(null);
  const [deleting, setDeleting] = useState(false);

  const renameInputRef = useRef<HTMLInputElement | null>(null);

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

  useEffect(() => {
    if (editingProjectId && renameInputRef.current) {
      renameInputRef.current.focus();
      renameInputRef.current.select();
    }
  }, [editingProjectId, selectedProjectId]);

  useEffect(() => {
    if (!deleteTarget) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !deleting) {
        setDeleteTarget(null);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [deleteTarget, deleting]);

  const startRename = (project: ProjectSummary) => {
    setActionError(null);
    setEditingProjectId(project.id);
    setEditingTitle(project.title);
  };

  const cancelRename = () => {
    if (savingRename) return;
    setEditingProjectId(null);
    setEditingTitle("");
  };

  const submitRename = async (project: ProjectSummary) => {
    if (savingRename) return;
    const trimmed = editingTitle.trim();
    if (!trimmed) {
      setActionError("El título del proyecto no puede estar vacío.");
      renameInputRef.current?.focus();
      return;
    }
    if (trimmed.length > MAX_TITLE_LENGTH) {
      setActionError(`El título no puede superar los ${MAX_TITLE_LENGTH} caracteres.`);
      renameInputRef.current?.focus();
      return;
    }
    if (trimmed === project.title) {
      setEditingProjectId(null);
      setEditingTitle("");
      return;
    }

    setSavingRename(true);
    setActionError(null);
    try {
      await onRenameProject(project.id, trimmed);
      setEditingProjectId(null);
      setEditingTitle("");
    } catch (err) {
      setActionError(`No se pudo renombrar el proyecto: ${extractErrorMessage(err)}`);
    } finally {
      setSavingRename(false);
    }
  };

  const openDeleteModal = (project: ProjectSummary) => {
    if (isRunning) return;
    setActionError(null);
    setDeleteTarget(project);
  };

  const confirmDelete = async () => {
    if (!deleteTarget || deleting || isRunning) return;
    const targetId = deleteTarget.id;

    setDeleting(true);
    setActionError(null);
    try {
      await onDeleteProject(targetId);
      if (editingProjectId === targetId) {
        setEditingProjectId(null);
        setEditingTitle("");
      }
      if (selectedProjectId === targetId) {
        setSelectedProjectId(null);
      }
      setDeleteTarget(null);
    } catch (err) {
      setDeleteTarget(null);
      setActionError(`No se pudo eliminar el proyecto: ${extractErrorMessage(err)}`);
    } finally {
      setDeleting(false);
    }
  };

  const renderDeleteModal = () => {
    if (!deleteTarget) return null;
    const clipCountText = `${deleteTarget.clipCount} ${
      deleteTarget.clipCount === 1 ? "clip" : "clips"
    }`;
    const sizeText = formatBytes(deleteTarget.sizeBytes);

    return (
      <div
        className="studio-modal-backdrop"
        role="presentation"
        onClick={() => {
          if (!deleting) {
            setDeleteTarget(null);
          }
        }}
      >
        <div
          className="studio-modal"
          role="dialog"
          aria-modal="true"
          aria-labelledby="delete-project-modal-title"
          onClick={(e) => e.stopPropagation()}
        >
          <div className="studio-modal-header">
            <div className="studio-modal-title-group">
              <span className="studio-modal-danger-icon" aria-hidden="true">
                <AlertTriangle size={15} />
              </span>
              <h3 id="delete-project-modal-title" className="studio-modal-title">
                Eliminar proyecto
              </h3>
            </div>
            <button
              type="button"
              className="icon-btn"
              onClick={() => setDeleteTarget(null)}
              disabled={deleting}
              aria-label="Cerrar diálogo"
            >
              <X size={13} />
            </button>
          </div>

          <div className="studio-modal-body">
            <div className="studio-modal-target">
              <span className="studio-modal-target-title">{deleteTarget.title}</span>
              <span className="studio-modal-target-id mono">{deleteTarget.id}</span>
            </div>

            <p className="studio-modal-impact">
              Se eliminarán{" "}
              <strong className="mono">{clipCountText}</strong> y{" "}
              <strong className="mono">{sizeText}</strong> del disco.
            </p>

            <p className="studio-modal-note">
              Se borrará de forma permanente toda la carpeta del proyecto, los clips
              renderizados y los archivos en caché. Esta acción no se puede deshacer.
            </p>

            {isRunning && (
              <p className="studio-modal-blocked">
                Hay un pipeline en ejecución. Espera a que termine o cancélalo antes de eliminar.
              </p>
            )}
          </div>

          <div className="studio-modal-footer">
            <button
              type="button"
              className="btn"
              onClick={() => setDeleteTarget(null)}
              disabled={deleting}
            >
              Cancelar
            </button>
            <button
              type="button"
              className="btn btn-vermilion"
              onClick={() => void confirmDelete()}
              disabled={deleting || isRunning}
            >
              <Trash2 size={13} />
              {deleting ? "Eliminando..." : "Eliminar proyecto"}
            </button>
          </div>
        </div>
      </div>
    );
  };

  const renderNoticeBanner = () =>
    actionError ? (
      <div className="notice-strip" role="alert">
        <div className="notice-content">
          <AlertCircle size={14} />
          <span className="notice-text">{actionError}</span>
        </div>
        <button
          type="button"
          className="input-clear-btn"
          style={{ position: "static" }}
          onClick={() => setActionError(null)}
          aria-label="Cerrar aviso"
        >
          <X size={13} />
        </button>
      </div>
    ) : null;

  if (selectedProject) {
    const clipLabel = `${selectedProject.clipCount} ${
      selectedProject.clipCount === 1 ? "clip" : "clips"
    }`;
    const isEditingSelected = editingProjectId === selectedProject.id;

    return (
      <div className="library-shell">
        <div className="library-detail-header">
          <div className="library-detail-left">
            <button
              type="button"
              className="btn btn-compact"
              onClick={() => {
                cancelRename();
                setSelectedProjectId(null);
              }}
            >
              <ArrowLeft size={13} />
              Volver a Biblioteca
            </button>

            {isEditingSelected ? (
              <form
                className="project-rename-form detail"
                onSubmit={(e) => {
                  e.preventDefault();
                  void submitRename(selectedProject);
                }}
              >
                <input
                  ref={renameInputRef}
                  type="text"
                  className="project-rename-input"
                  value={editingTitle}
                  onChange={(e) => setEditingTitle(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Escape") {
                      e.preventDefault();
                      cancelRename();
                    }
                  }}
                  maxLength={MAX_TITLE_LENGTH}
                  disabled={savingRename}
                  aria-label="Nuevo título del proyecto"
                />
                <button
                  type="submit"
                  className="icon-btn project-rename-confirm"
                  disabled={savingRename}
                  title="Guardar título (Enter)"
                  aria-label="Guardar título"
                >
                  <Check size={13} />
                </button>
                <button
                  type="button"
                  className="icon-btn"
                  onClick={cancelRename}
                  disabled={savingRename}
                  title="Cancelar (Esc)"
                  aria-label="Cancelar edición"
                >
                  <X size={13} />
                </button>
              </form>
            ) : (
              <h2 className="library-detail-title" title={selectedProject.title}>
                {selectedProject.title}
              </h2>
            )}

            <span
              className={`source-badge ${
                selectedProject.sourceType === "youtube" ? "youtube" : ""
              }`}
            >
              {sourceTypeLabel(selectedProject.sourceType)}
            </span>

            <span className="count-pill">{clipLabel}</span>

            <span className="project-size-pill mono" title="Espacio ocupado en disco">
              {formatBytes(selectedProject.sizeBytes)}
            </span>

            <span className="library-detail-date mono">
              {formatProjectDate(selectedProject.updatedAt)}
            </span>
          </div>

          <div className="library-detail-right">
            <button
              type="button"
              className="btn btn-compact"
              onClick={() => startRename(selectedProject)}
              disabled={savingRename}
              title="Renombrar proyecto"
            >
              <Pencil size={12} />
              Renombrar
            </button>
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
              className="btn btn-compact btn-subtle-danger"
              onClick={() => openDeleteModal(selectedProject)}
              disabled={isRunning || deleting}
              title={
                isRunning
                  ? "No se puede eliminar mientras hay un pipeline en ejecución"
                  : "Eliminar proyecto del disco"
              }
            >
              <Trash2 size={12} />
              Eliminar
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

        {renderNoticeBanner()}

        <ClipGallery
          clips={selectedProject.clips}
          isRunning={false}
          onOpenClipFolder={onOpenFolder}
          hideHeader
        />

        {renderDeleteModal()}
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

      {renderNoticeBanner()}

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
              const isEditing = editingProjectId === project.id;

              return (
                <article
                  key={project.id}
                  className={`project-card ${isEditing ? "editing" : ""}`}
                  role="button"
                  tabIndex={0}
                  onClick={() => {
                    if (!isEditing) {
                      setSelectedProjectId(project.id);
                    }
                  }}
                  onKeyDown={(e) => {
                    if (isEditing || e.target !== e.currentTarget) {
                      return;
                    }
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
                          {sourceTypeLabel(project.sourceType)}
                        </span>
                        <span className="count-pill">{clipLabel}</span>
                        <span
                          className="project-size-pill mono"
                          title="Espacio ocupado en disco"
                        >
                          {formatBytes(project.sizeBytes)}
                        </span>
                      </div>
                    </div>

                    {isEditing ? (
                      <form
                        className="project-rename-form card"
                        onClick={(e) => e.stopPropagation()}
                        onSubmit={(e) => {
                          e.preventDefault();
                          void submitRename(project);
                        }}
                      >
                        <input
                          ref={renameInputRef}
                          type="text"
                          className="project-rename-input"
                          value={editingTitle}
                          onChange={(e) => setEditingTitle(e.target.value)}
                          onKeyDown={(e) => {
                            e.stopPropagation();
                            if (e.key === "Escape") {
                              e.preventDefault();
                              cancelRename();
                            }
                          }}
                          maxLength={MAX_TITLE_LENGTH}
                          disabled={savingRename}
                          aria-label="Nuevo título del proyecto"
                        />
                        <button
                          type="submit"
                          className="icon-btn project-rename-confirm"
                          disabled={savingRename}
                          title="Guardar título (Enter)"
                          aria-label="Guardar título"
                        >
                          <Check size={12} />
                        </button>
                        <button
                          type="button"
                          className="icon-btn"
                          onClick={(e) => {
                            e.stopPropagation();
                            cancelRename();
                          }}
                          disabled={savingRename}
                          title="Cancelar (Esc)"
                          aria-label="Cancelar edición"
                        >
                          <X size={12} />
                        </button>
                      </form>
                    ) : (
                      <h3 className="project-card-title" title={project.title}>
                        {project.title}
                      </h3>
                    )}

                    <span className="project-card-id mono" title={project.source ?? project.id}>
                      {project.id}
                    </span>
                  </div>

                  <footer className="project-card-footer">
                    <span className="project-date mono">
                      {formatProjectDate(project.updatedAt)}
                    </span>

                    <div className="project-card-actions">
                      <button
                        type="button"
                        className="icon-btn project-action-btn"
                        onClick={(e) => {
                          e.stopPropagation();
                          startRename(project);
                        }}
                        disabled={savingRename}
                        title="Renombrar proyecto"
                        aria-label={`Renombrar ${project.title}`}
                      >
                        <Pencil size={12} />
                      </button>

                      <button
                        type="button"
                        className="icon-btn project-action-btn danger"
                        onClick={(e) => {
                          e.stopPropagation();
                          openDeleteModal(project);
                        }}
                        disabled={isRunning || deleting}
                        title={
                          isRunning
                            ? "No se puede eliminar mientras hay un pipeline en ejecución"
                            : "Eliminar proyecto"
                        }
                        aria-label={`Eliminar ${project.title}`}
                      >
                        <Trash2 size={12} />
                      </button>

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
                    </div>
                  </footer>
                </article>
              );
            })}
          </div>
        )}
      </main>

      {renderDeleteModal()}
    </div>
  );
}
