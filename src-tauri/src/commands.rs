use std::collections::VecDeque;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_dialog::DialogExt;

use crate::models::{
    EnvironmentStatus, LogLevel, LogStream, PipelineEvent, PipelineLogEvent, PipelineOptions,
    ProjectRenameResult, ProjectSummary,
};
use crate::process::{
    build_pipeline_args, delete_project_in_root, enrich_render_event, format_powershell_command,
    normalize_explorer_path, now_iso_timestamp, rename_project_in_root, resolve_python_executable,
    resolve_repo_root, scan_projects, PipelineState, StderrClassifier,
};

const OLLAMA_TAGS_URL: &str = "http://localhost:11434/api/tags";
const MAX_STDERR_TAIL_LINES: usize = 50;

fn emit_log(app: &AppHandle, stream: LogStream, level: LogLevel, text: impl Into<String>) {
    let payload = PipelineLogEvent {
        timestamp: now_iso_timestamp(),
        stream,
        level,
        text: text.into(),
        progress_key: None,
        is_ffmpeg_detail: false,
    };
    let _ = app.emit("pipeline-log", &payload);
}

fn read_python_version(python_path: &Path) -> Option<String> {
    let mut cmd = Command::new(python_path);
    cmd.arg("--version");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(crate::process::CREATE_NO_WINDOW);
    }
    let output = cmd.output().ok()?;
    let raw = if output.stdout.is_empty() {
        String::from_utf8_lossy(&output.stderr).into_owned()
    } else {
        String::from_utf8_lossy(&output.stdout).into_owned()
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn load_clips_metadata(project_dir: &Path) -> Vec<Value> {
    let clips_path = project_dir.join("clips.json");
    let Ok(content) = fs::read_to_string(clips_path) else {
        return Vec::new();
    };
    serde_json::from_str::<Vec<Value>>(&content).unwrap_or_default()
}

fn allow_asset_path(app: &AppHandle, path: &Path, is_dir: bool) {
    let scope = app.asset_protocol_scope();
    if is_dir {
        let _ = scope.allow_directory(path, true);
    } else {
        let _ = scope.allow_file(path);
    }
}

#[tauri::command]
pub async fn check_environment() -> EnvironmentStatus {
    let repo_root = resolve_repo_root();
    let python_exe = resolve_python_executable(&repo_root);
    let python_available = python_exe.is_some();
    let python_path_str = python_exe.as_ref().map(|p| normalize_explorer_path(p));

    let python_version = match python_exe.clone() {
        Some(exe) => tauri::async_runtime::spawn_blocking(move || read_python_version(&exe))
            .await
            .ok()
            .flatten(),
        None => None,
    };

    let mut ollama_reachable = false;
    let mut ollama_models = Vec::new();
    let mut error = None;

    match reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
    {
        Ok(client) => match client.get(OLLAMA_TAGS_URL).send().await {
            Ok(resp) if resp.status().is_success() => {
                ollama_reachable = true;
                if let Ok(body) = resp.json::<Value>().await {
                    if let Some(models) = body.get("models").and_then(Value::as_array) {
                        ollama_models = models
                            .iter()
                            .filter_map(|item| item.get("name").and_then(Value::as_str))
                            .map(str::to_string)
                            .collect();
                    }
                }
            }
            Ok(resp) => {
                error = Some(format!("Ollama respondió con estado HTTP {}", resp.status()));
            }
            Err(_) => {
                ollama_reachable = false;
            }
        },
        Err(err) => {
            error = Some(format!("No se pudo inicializar el cliente HTTP: {err}"));
        }
    }

    EnvironmentStatus {
        python_available,
        python_path: python_path_str,
        python_version,
        ollama_reachable,
        ollama_models,
        project_root: normalize_explorer_path(&repo_root),
        error,
    }
}

#[tauri::command]
pub async fn pick_video_file(app: AppHandle) -> Result<Option<String>, String> {
    let picked = tauri::async_runtime::spawn_blocking(move || {
        app.dialog()
            .file()
            .set_title("Seleccionar vídeo local")
            .add_filter("Vídeos", &["mp4", "mkv", "mov", "webm"])
            .blocking_pick_file()
    })
    .await
    .map_err(|err| format!("Error abriendo el selector de archivos: {err}"))?;

    match picked {
        Some(file_path) => {
            let path = file_path
                .into_path()
                .map_err(|err| format!("Ruta de archivo no válida: {err}"))?;
            Ok(Some(normalize_explorer_path(&path)))
        }
        None => Ok(None),
    }
}

#[tauri::command]
pub fn open_folder(path: String) -> Result<(), String> {
    let target = Path::new(path.trim());
    if !target.exists() {
        return Err(format!("La ruta no existe: {}", target.display()));
    }

    let clean_path = normalize_explorer_path(target);

    #[cfg(windows)]
    {
        let mut cmd = Command::new("explorer");
        if target.is_file() {
            cmd.arg(format!("/select,{clean_path}"));
        } else {
            cmd.arg(clean_path);
        }
        cmd.spawn()
            .map_err(|err| format!("No se pudo abrir el Explorador: {err}"))?;
        return Ok(());
    }

    #[cfg(target_os = "macos")]
    {
        let mut cmd = Command::new("open");
        if target.is_file() {
            cmd.arg("-R").arg(clean_path);
        } else {
            cmd.arg(clean_path);
        }
        cmd.spawn()
            .map_err(|err| format!("No se pudo abrir Finder: {err}"))?;
        return Ok(());
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let dir = if target.is_file() {
            target.parent().unwrap_or(target)
        } else {
            target
        };
        Command::new("xdg-open")
            .arg(dir)
            .spawn()
            .map_err(|err| format!("No se pudo abrir el gestor de archivos: {err}"))?;
        Ok(())
    }
}

#[tauri::command]
pub fn start_pipeline(
    app: AppHandle,
    state: State<'_, PipelineState>,
    options: PipelineOptions,
) -> Result<(), String> {
    let args = build_pipeline_args(&options)?;

    if state.is_running() {
        return Err("Ya hay un proceso de Clipper en ejecución".to_string());
    }

    let repo_root = resolve_repo_root();
    let Some(python_exe) = resolve_python_executable(&repo_root) else {
        return Err(format!(
            "No se encontró .venv\\Scripts\\python.exe en {}",
            normalize_explorer_path(&repo_root)
        ));
    };

    let command_line = format_powershell_command(&python_exe, &args);

    let mut cmd = Command::new(&python_exe);
    cmd.args(&args)
        .current_dir(&repo_root)
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(crate::process::CREATE_NO_WINDOW);
    }

    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(err) => {
            let msg = format!("No se pudo iniciar el pipeline de Python: {err}");
            emit_log(&app, LogStream::Command, LogLevel::Info, command_line);
            emit_log(&app, LogStream::Stderr, LogLevel::Error, msg.clone());
            return Err(msg);
        }
    };

    let pid = child.id();
    let run_id = state.next_run_id();
    if let Err(err) = state.try_acquire(run_id, pid) {
        let _ = crate::process::kill_process_tree(pid);
        let _ = child.wait();
        return Err(err);
    }

    emit_log(&app, LogStream::Command, LogLevel::Info, command_line);
    emit_log(
        &app,
        LogStream::System,
        LogLevel::Info,
        format!(
            "Proceso iniciado (PID {pid}) en {}",
            normalize_explorer_path(&repo_root)
        ),
    );

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    thread::spawn(move || {
        let stderr_app = app.clone();
        let stderr_handle = stderr.map(|pipe| {
            thread::spawn(move || {
                let mut classifier = StderrClassifier::default();
                let mut tail: VecDeque<String> = VecDeque::with_capacity(MAX_STDERR_TAIL_LINES);
                let mut saw_error_line = false;

                for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                    for chunk in line.split('\r') {
                        if chunk.trim().is_empty() {
                            continue;
                        }
                        let classified = classifier.classify(chunk);
                        if classified.level == LogLevel::Error {
                            saw_error_line = true;
                        }

                        let payload = PipelineLogEvent {
                            timestamp: now_iso_timestamp(),
                            stream: LogStream::Stderr,
                            level: classified.level,
                            text: chunk.to_string(),
                            progress_key: classified.progress_key.map(str::to_string),
                            is_ffmpeg_detail: classified.is_ffmpeg_detail,
                        };
                        let _ = stderr_app.emit("pipeline-log", &payload);

                        if !classified.is_ffmpeg_detail && classified.progress_key.is_none() {
                            if tail.len() >= MAX_STDERR_TAIL_LINES {
                                tail.pop_front();
                            }
                            tail.push_back(chunk.trim().to_string());
                        }
                    }
                }
                (tail, saw_error_line)
            })
        });

        let mut last_stage = "download".to_string();
        let mut saw_terminal = false;
        let mut saw_json_error = false;
        let mut project_dir: Option<PathBuf> = None;
        let mut clips_meta: Vec<Value> = Vec::new();
        let mut clips_meta_loaded = false;

        if let Some(pipe) = stdout {
            for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                let raw = line.trim_end_matches('\r');
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    continue;
                }

                let Ok(mut event) = serde_json::from_str::<PipelineEvent>(trimmed) else {
                    emit_log(&app, LogStream::Stdout, LogLevel::Info, raw.to_string());
                    continue;
                };

                if !event.stage.is_empty() && event.stage != "done" {
                    last_stage = event.stage.clone();
                }

                if event.stage == "download" && event.status == "completed" {
                    if let Some(dir_str) = event.data.get("project_dir").and_then(Value::as_str) {
                        let dir = PathBuf::from(dir_str);
                        allow_asset_path(&app, &dir, true);
                        project_dir = Some(dir);
                        clips_meta.clear();
                        clips_meta_loaded = false;
                    }
                }

                if event.stage == "render"
                    && (event.status == "started" || event.status == "progress")
                    && !clips_meta_loaded
                {
                    if let Some(ref dir) = project_dir {
                        clips_meta = load_clips_metadata(dir);
                    }
                    clips_meta_loaded = true;
                }

                enrich_render_event(&mut event, &clips_meta);

                if event.stage == "render" && event.status == "progress" {
                    if let Some(path_str) = event.data.get("path").and_then(Value::as_str) {
                        allow_asset_path(&app, Path::new(path_str), false);
                    }
                }

                if event.status == "error" {
                    saw_json_error = true;
                    let error_type = event
                        .data
                        .get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("Error");
                    emit_log(
                        &app,
                        LogStream::Stderr,
                        LogLevel::Error,
                        format!("[{}] {}: {}", event.stage, error_type, event.message),
                    );
                    if let Some(tb) = event.data.get("traceback").and_then(Value::as_str) {
                        for tb_line in tb.lines() {
                            if !tb_line.trim().is_empty() {
                                emit_log(
                                    &app,
                                    LogStream::Stderr,
                                    LogLevel::Error,
                                    tb_line.to_string(),
                                );
                            }
                        }
                    }
                } else if matches!(event.status.as_str(), "started" | "completed" | "cancelled")
                    || (event.stage == "render" && event.status == "progress")
                {
                    emit_log(
                        &app,
                        LogStream::System,
                        LogLevel::Info,
                        format!("[{}] {}", event.stage, event.message),
                    );
                }

                if event.stage == "done" || event.status == "error" || event.status == "cancelled" {
                    saw_terminal = true;
                }

                let _ = app.emit("pipeline-event", &event);
            }
        }

        let wait_status = child.wait();
        let (stderr_lines, saw_stderr_error) = stderr_handle
            .and_then(|h| h.join().ok())
            .unwrap_or_else(|| (VecDeque::new(), false));

        let state = app.state::<PipelineState>();
        let was_cancelled = state.is_cancel_requested();
        state.clear_if_matching(run_id);

        if was_cancelled {
            emit_log(
                &app,
                LogStream::System,
                LogLevel::Info,
                "Proceso cancelado por el usuario.",
            );
        } else {
            match &wait_status {
                Ok(status) if status.success() => {
                    emit_log(
                        &app,
                        LogStream::System,
                        LogLevel::Info,
                        "Proceso finalizado correctamente (código 0).",
                    );
                }
                Ok(status) => {
                    if !saw_stderr_error && !saw_json_error && !stderr_lines.is_empty() {
                        for line in stderr_lines.iter().rev().take(8).rev() {
                            emit_log(&app, LogStream::Stderr, LogLevel::Error, line.clone());
                        }
                    }
                    emit_log(
                        &app,
                        LogStream::Stderr,
                        LogLevel::Error,
                        format!(
                            "El proceso terminó con código de salida {:?}.",
                            status.code()
                        ),
                    );
                }
                Err(err) => {
                    emit_log(
                        &app,
                        LogStream::Stderr,
                        LogLevel::Error,
                        format!("Error esperando el proceso: {err}"),
                    );
                }
            }
        }

        if !saw_terminal {
            if was_cancelled {
                let _ = app.emit(
                    "pipeline-event",
                    PipelineEvent {
                        stage: last_stage,
                        status: "cancelled".to_string(),
                        percent: 0,
                        message: "Proceso cancelado por el usuario".to_string(),
                        data: json!({ "cancelled": true }),
                    },
                );
            } else {
                let exited_ok = wait_status.as_ref().is_ok_and(|s| s.success());
                if !exited_ok {
                    let message = if !stderr_lines.is_empty() {
                        stderr_lines
                            .iter()
                            .rev()
                            .take(4)
                            .rev()
                            .cloned()
                            .collect::<Vec<_>>()
                            .join(" | ")
                    } else {
                        match wait_status {
                            Ok(status) => {
                                format!("El pipeline terminó con código {:?}", status.code())
                            }
                            Err(err) => format!("Error esperando el proceso: {err}"),
                        }
                    };

                    let _ = app.emit(
                        "pipeline-event",
                        PipelineEvent {
                            stage: last_stage,
                            status: "error".to_string(),
                            percent: 0,
                            message,
                            data: json!({ "error": "ProcessExitError" }),
                        },
                    );
                }
            }
        }
    });

    Ok(())
}

#[tauri::command]
pub fn list_projects(app: AppHandle) -> Vec<ProjectSummary> {
    let projects_dir = resolve_repo_root().join("proyectos");
    allow_asset_path(&app, &projects_dir, true);

    let projects = scan_projects(&projects_dir);
    for project in &projects {
        allow_asset_path(&app, Path::new(&project.clips_dir), true);
        for clip in &project.clips {
            allow_asset_path(&app, Path::new(&clip.path), false);
        }
    }

    projects
}

#[tauri::command]
pub fn rename_project(
    project_id: String,
    new_title: String,
) -> Result<ProjectRenameResult, String> {
    let projects_dir = resolve_repo_root().join("proyectos");
    rename_project_in_root(&projects_dir, &project_id, &new_title)
}

#[tauri::command]
pub async fn delete_project(
    state: State<'_, PipelineState>,
    project_id: String,
) -> Result<(), String> {
    if state.is_running() {
        return Err(
            "No se puede eliminar un proyecto mientras hay un pipeline en ejecución. Espera a que termine o cancélalo primero."
                .to_string(),
        );
    }

    let projects_dir = resolve_repo_root().join("proyectos");
    tauri::async_runtime::spawn_blocking(move || {
        delete_project_in_root(&projects_dir, &project_id, false)
    })
    .await
    .map_err(|err| format!("Error interno al eliminar el proyecto: {err}"))?
}

#[tauri::command]
pub fn cancel_pipeline(state: State<'_, PipelineState>) -> Result<bool, String> {
    state.cancel_active()
}
