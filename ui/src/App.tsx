import { useCallback, useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { AlertCircle, X } from "lucide-react";
import { ClipGallery } from "./components/ClipGallery";
import { ConsoleDrawer } from "./components/ConsoleDrawer";
import { ControlRail } from "./components/ControlRail";
import { LibraryView } from "./components/LibraryView";
import { StageStepper } from "./components/StageStepper";
import { TopBar } from "./components/TopBar";
import { usePipeline } from "./hooks/usePipeline";
import { isTauriRuntime, joinPath } from "./lib/format";
import type {
  EnvironmentStatus,
  ProjectRenameResult,
  ProjectSummary,
  StudioTab,
} from "./types/pipeline";

export default function App() {
  const [env, setEnv] = useState<EnvironmentStatus | null>(null);
  const [checkingEnv, setCheckingEnv] = useState(false);
  const [uiNotice, setUiNotice] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<StudioTab>("studio");
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [loadingProjects, setLoadingProjects] = useState(false);

  const pipeline = usePipeline();

  const refreshEnvironment = useCallback(async () => {
    if (!isTauriRuntime()) {
      setEnv({
        pythonAvailable: false,
        pythonPath: null,
        pythonVersion: null,
        ollamaReachable: false,
        ollamaModels: [],
        projectRoot: "",
        error: "Vista previa fuera de Tauri",
      });
      return;
    }

    setCheckingEnv(true);
    try {
      const status = await invoke<EnvironmentStatus>("check_environment");
      setEnv(status);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setUiNotice(`No se pudo verificar el entorno: ${msg}`);
    } finally {
      setCheckingEnv(false);
    }
  }, []);

  const refreshProjects = useCallback(async () => {
    if (!isTauriRuntime()) {
      setProjects([]);
      return;
    }

    setLoadingProjects(true);
    try {
      const list = await invoke<ProjectSummary[]>("list_projects");
      setProjects(list);
    } catch (err) {
      const msg = typeof err === "string" ? err : err instanceof Error ? err.message : String(err);
      setUiNotice(`No se pudo cargar la biblioteca: ${msg}`);
    } finally {
      setLoadingProjects(false);
    }
  }, []);

  useEffect(() => {
    void refreshEnvironment();
    void refreshProjects();
  }, [refreshEnvironment, refreshProjects]);

  useEffect(() => {
    if (pipeline.completedRunCount > 0) {
      void refreshProjects();
    }
  }, [pipeline.completedRunCount, refreshProjects]);

  const handleTabChange = useCallback(
    (tab: StudioTab) => {
      setActiveTab(tab);
      if (tab === "library") {
        void refreshProjects();
      }
    },
    [refreshProjects],
  );

  const handlePickFile = useCallback(async (): Promise<string | null> => {
    if (!isTauriRuntime()) {
      setUiNotice("El selector de archivos nativo solo funciona en la app de escritorio Tauri.");
      return null;
    }
    try {
      return await invoke<string | null>("pick_video_file");
    } catch (err) {
      const msg = typeof err === "string" ? err : err instanceof Error ? err.message : String(err);
      setUiNotice(msg);
      return null;
    }
  }, []);

  const handleOpenFolder = useCallback(async (path: string) => {
    if (!isTauriRuntime()) {
      return;
    }
    try {
      await invoke("open_folder", { path });
    } catch (err) {
      const msg = typeof err === "string" ? err : err instanceof Error ? err.message : String(err);
      setUiNotice(msg);
    }
  }, []);

  const handleOpenProjectClipsFolder = useCallback(() => {
    if (!pipeline.projectDir) {
      return;
    }
    void handleOpenFolder(joinPath(pipeline.projectDir, "clips"));
  }, [pipeline.projectDir, handleOpenFolder]);

  const handleRenameProject = useCallback(async (projectId: string, newTitle: string) => {
    if (!isTauriRuntime()) {
      throw new Error("Renombrar proyectos solo funciona en la app de escritorio Tauri.");
    }
    const updated = await invoke<ProjectRenameResult>("rename_project", {
      projectId,
      newTitle,
    });
    setProjects((prev) => {
      const next = prev.map((project) =>
        project.id === updated.id
          ? { ...project, title: updated.title, updatedAt: updated.updatedAt }
          : project,
      );
      next.sort(
        (a, b) => b.updatedAt.localeCompare(a.updatedAt) || a.id.localeCompare(b.id),
      );
      return next;
    });
  }, []);

  const handleDeleteProject = useCallback(
    async (projectId: string) => {
      if (!isTauriRuntime()) {
        throw new Error("Eliminar proyectos solo funciona en la app de escritorio Tauri.");
      }
      await invoke("delete_project", { projectId });
      setProjects((prev) => prev.filter((project) => project.id !== projectId));
      await refreshProjects();
    },
    [refreshProjects],
  );

  const activeError = uiNotice ?? pipeline.errorMessage;
  const showCancelled = !activeError && pipeline.wasCancelled;

  return (
    <div className="studio-shell">
      <TopBar
        env={env}
        checkingEnv={checkingEnv}
        onRefreshEnv={() => void refreshEnvironment()}
        activeTab={activeTab}
        onTabChange={handleTabChange}
        projectCount={projects.length}
        isRunning={pipeline.isRunning}
      />

      <div className={`workstation ${activeTab !== "studio" ? "tab-hidden" : ""}`}>
        <ControlRail
          isRunning={pipeline.isRunning}
          isCancelling={pipeline.isCancelling}
          onStart={(opts) => {
            setUiNotice(null);
            void pipeline.start(opts);
          }}
          onCancel={() => void pipeline.cancel()}
          onPickFile={handlePickFile}
        />

        <div className="workspace">
          <StageStepper
            stages={pipeline.stages}
            overallPercent={pipeline.overallPercent}
            statusMessage={pipeline.statusMessage}
            isRunning={pipeline.isRunning}
            elapsedMs={pipeline.elapsedMs}
            projectDir={pipeline.projectDir}
            hasError={Boolean(pipeline.errorMessage)}
            onOpenProjectFolder={handleOpenProjectClipsFolder}
          />

          {(activeError || showCancelled) && (
            <div className={`notice-strip ${showCancelled ? "warn" : ""}`} role="alert">
              <div className="notice-content">
                <AlertCircle size={14} />
                <span className="notice-text">
                  {activeError ?? "Ejecución cancelada. Los procesos secundarios han sido terminados."}
                </span>
              </div>
              <button
                type="button"
                className="input-clear-btn"
                style={{ position: "static" }}
                onClick={() => {
                  setUiNotice(null);
                  pipeline.clearError();
                }}
                aria-label="Cerrar aviso"
              >
                <X size={13} />
              </button>
            </div>
          )}

          <ClipGallery
            clips={pipeline.clips}
            isRunning={pipeline.isRunning}
            onOpenClipFolder={(path) => void handleOpenFolder(path)}
          />

          <ConsoleDrawer
            logs={pipeline.logs}
            lastCommand={pipeline.lastCommand}
            isRunning={pipeline.isRunning}
            hasError={Boolean(pipeline.errorMessage)}
            onClear={pipeline.clearLogs}
          />
        </div>
      </div>

      {activeTab === "library" && (
        <LibraryView
          projects={projects}
          loading={loadingProjects}
          isRunning={pipeline.isRunning}
          onRefresh={() => void refreshProjects()}
          onOpenFolder={(path) => void handleOpenFolder(path)}
          onRenameProject={handleRenameProject}
          onDeleteProject={handleDeleteProject}
        />
      )}
    </div>
  );
}
