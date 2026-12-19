use std::ffi::OsStr;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

use crate::models::{
    LogLevel, PipelineEvent, PipelineOptions, ProjectRenameResult, ProjectSummary, RenderedClip,
};

pub const MAX_PROJECT_TITLE_CHARS: usize = 160;

#[cfg(windows)]
pub const CREATE_NO_WINDOW: u32 = 0x08000000;

pub struct PipelineState {
    active_pid: Mutex<Option<u32>>,
    cancel_requested: AtomicBool,
    run_id: AtomicU64,
}

impl Default for PipelineState {
    fn default() -> Self {
        Self {
            active_pid: Mutex::new(None),
            cancel_requested: AtomicBool::new(false),
            run_id: AtomicU64::new(0),
        }
    }
}

impl PipelineState {
    pub fn next_run_id(&self) -> u64 {
        self.run_id.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn is_running(&self) -> bool {
        self.active_pid
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false)
    }

    pub fn try_acquire(&self, run_id: u64, pid: u32) -> Result<(), String> {
        let mut guard = self
            .active_pid
            .lock()
            .map_err(|_| "Estado interno del proceso bloqueado".to_string())?;
        if guard.is_some() {
            return Err("Ya hay un proceso de Clipper en ejecución".to_string());
        }
        self.run_id.store(run_id, Ordering::SeqCst);
        self.cancel_requested.store(false, Ordering::SeqCst);
        *guard = Some(pid);
        Ok(())
    }

    pub fn is_cancel_requested(&self) -> bool {
        self.cancel_requested.load(Ordering::SeqCst)
    }

    pub fn clear_if_matching(&self, run_id: u64) {
        if let Ok(mut guard) = self.active_pid.lock() {
            if self.run_id.load(Ordering::SeqCst) == run_id {
                *guard = None;
            }
        }
    }

    pub fn cancel_active(&self) -> Result<bool, String> {
        let pid = {
            let guard = self
                .active_pid
                .lock()
                .map_err(|_| "Estado interno del proceso bloqueado".to_string())?;
            *guard
        };

        let Some(pid) = pid else {
            return Ok(false);
        };

        self.cancel_requested.store(true, Ordering::SeqCst);
        kill_process_tree(pid)?;
        Ok(true)
    }
}

fn find_repo_root_from(start: &Path) -> Option<PathBuf> {
    let mut current = Some(start);
    while let Some(dir) = current {
        if dir.join("src").join("pipeline.py").is_file() {
            return Some(dir.to_path_buf());
        }
        current = dir.parent();
    }
    None
}

pub fn resolve_repo_root() -> PathBuf {
    if let Ok(cwd) = std::env::current_dir() {
        if let Some(root) = find_repo_root_from(&cwd) {
            return root;
        }
    }

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    if let Some(root) = find_repo_root_from(manifest_dir) {
        return root;
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            if let Some(root) = find_repo_root_from(parent) {
                return root;
            }
        }
    }

    std::env::current_dir().unwrap_or_else(|_| manifest_dir.to_path_buf())
}

pub fn resolve_python_executable(repo_root: &Path) -> Option<PathBuf> {
    #[cfg(windows)]
    {
        let venv_python = repo_root.join(".venv").join("Scripts").join("python.exe");
        if venv_python.is_file() {
            Some(venv_python)
        } else {
            None
        }
    }

    #[cfg(not(windows))]
    {
        let venv_python = repo_root.join(".venv").join("bin").join("python");
        if venv_python.is_file() {
            return Some(venv_python);
        }
        if let Ok(status) = Command::new("python3").arg("--version").output() {
            if status.status.success() {
                return Some(PathBuf::from("python3"));
            }
        }
        Some(PathBuf::from("python"))
    }
}

pub fn build_pipeline_args(options: &PipelineOptions) -> Result<Vec<String>, String> {
    let source = options.source.trim();
    if source.is_empty() {
        return Err("Introduce una URL de YouTube o selecciona un vídeo local".to_string());
    }

    let layout = options.layout.trim();
    if !matches!(layout, "auto" | "standard" | "split") {
        return Err(format!("Layout no válido: {layout}"));
    }

    if !(1..=10).contains(&options.min_score) {
        return Err("La puntuación mínima debe estar entre 1 y 10".to_string());
    }

    if let Some(max_clips) = options.max_clips {
        if max_clips < 1 {
            return Err("El límite máximo de clips debe ser al menos 1".to_string());
        }
    }

    let mut args = vec![
        "-m".to_string(),
        "src.pipeline".to_string(),
        source.to_string(),
        "--layout".to_string(),
        layout.to_string(),
        "--min-score".to_string(),
        options.min_score.to_string(),
        "--json-progress".to_string(),
    ];

    if let Some(max_clips) = options.max_clips {
        args.push("--max-clips".to_string());
        args.push(max_clips.to_string());
    }

    if let Some(prompt) = options.prompt.as_deref() {
        let trimmed = prompt.trim();
        if !trimmed.is_empty() {
            args.push("--prompt".to_string());
            args.push(trimmed.to_string());
        }
    }

    if options.only_render {
        args.push("--only-render".to_string());
    }

    if options.force_analyze {
        args.push("--force-analyze".to_string());
    }

    Ok(args)
}

pub fn enrich_render_event(event: &mut PipelineEvent, clips_meta: &[Value]) {
    if event.stage != "render" || event.status != "progress" {
        return;
    }

    let Some(data) = event.data.as_object_mut() else {
        return;
    };

    if data.contains_key("viral_score") || data.contains_key("score") {
        return;
    }

    let Some(current_clip) = data.get("current_clip").and_then(Value::as_u64) else {
        return;
    };

    let Some(idx) = current_clip.checked_sub(1).map(|i| i as usize) else {
        return;
    };

    let Some(meta) = clips_meta.get(idx).and_then(Value::as_object) else {
        return;
    };

    if let Some(score) = meta
        .get("viral_score")
        .or_else(|| meta.get("score"))
        .or_else(|| meta.get("puntuacion"))
    {
        data.insert("viral_score".to_string(), score.clone());
    }

    if !data.contains_key("topic") {
        if let Some(topic) = meta.get("topic") {
            data.insert("topic".to_string(), topic.clone());
        }
    }

    if !data.contains_key("payoff") {
        if let Some(payoff) = meta.get("payoff") {
            data.insert("payoff".to_string(), payoff.clone());
        }
    }
}

pub fn normalize_explorer_path(raw: &Path) -> String {
    let text = raw.to_string_lossy();
    let stripped = text.strip_prefix(r"\\?\").unwrap_or(&text);
    #[cfg(windows)]
    {
        stripped.replace('/', r"\")
    }
    #[cfg(not(windows))]
    {
        stripped.to_string()
    }
}

fn needs_powershell_quoting(token: &str) -> bool {
    if token.is_empty() {
        return true;
    }
    !token.bytes().all(|b| {
        b.is_ascii_alphanumeric()
            || matches!(b, b'-' | b'_' | b'.' | b'/' | b'\\' | b':' | b'=' | b'+')
    })
}

pub fn quote_powershell_arg(arg: &str) -> String {
    if !needs_powershell_quoting(arg) {
        return arg.to_string();
    }
    format!("'{}'", arg.replace('\'', "''"))
}

pub fn format_powershell_command(executable: &Path, args: &[String]) -> String {
    let exe_str = normalize_explorer_path(executable);
    let mut parts = Vec::with_capacity(args.len() + 2);

    if needs_powershell_quoting(&exe_str) {
        parts.push("&".to_string());
        parts.push(quote_powershell_arg(&exe_str));
    } else {
        parts.push(exe_str);
    }

    for arg in args {
        parts.push(quote_powershell_arg(arg));
    }

    parts.join(" ")
}

pub fn format_system_time_iso(time: SystemTime) -> String {
    let duration = time.duration_since(UNIX_EPOCH).unwrap_or_default();
    let total_secs = duration.as_secs();
    let millis = duration.subsec_millis();

    let days = (total_secs / 86_400) as i64;
    let secs_of_day = total_secs % 86_400;
    let hours = secs_of_day / 3_600;
    let minutes = (secs_of_day % 3_600) / 60;
    let seconds = secs_of_day % 60;

    // Howard Hinnant's civil-from-days algorithm for UTC calendar dates.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if month <= 2 { 1 } else { 0 };

    format!("{year:04}-{month:02}-{day:02}T{hours:02}:{minutes:02}:{seconds:02}.{millis:03}Z")
}

pub fn now_iso_timestamp() -> String {
    format_system_time_iso(SystemTime::now())
}

fn non_empty_string(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn parse_clip_index(stem: &str) -> Option<u32> {
    let digits = stem
        .strip_prefix("clip_")
        .or_else(|| stem.strip_prefix("CLIP_"))?;
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        digits.parse::<u32>().ok().filter(|&n| n >= 1)
    } else {
        None
    }
}

fn is_mp4_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4"))
}

fn modified_epoch_ms(path: &Path) -> u64 {
    fs::metadata(path)
        .and_then(|meta| meta.modified())
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|dur| dur.as_millis() as u64)
        .unwrap_or(0)
}

fn update_latest_time(latest: &mut Option<SystemTime>, path: &Path) {
    if let Ok(modified) = fs::metadata(path).and_then(|meta| meta.modified()) {
        match latest {
            Some(current) if *current >= modified => {}
            _ => *latest = Some(modified),
        }
    }
}

fn read_json_object(path: &Path) -> Option<serde_json::Map<String, Value>> {
    let content = fs::read_to_string(path).ok()?;
    match serde_json::from_str::<Value>(&content).ok()? {
        Value::Object(map) => Some(map),
        _ => None,
    }
}

fn read_json_array(path: &Path) -> Vec<Value> {
    let Ok(content) = fs::read_to_string(path) else {
        return Vec::new();
    };
    serde_json::from_str::<Vec<Value>>(&content).unwrap_or_default()
}

pub fn calculate_dir_size(root: &Path) -> u64 {
    let mut total: u64 = 0;
    let mut stack = vec![root.to_path_buf()];

    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if file_type.is_symlink() {
                continue;
            }
            if file_type.is_dir() {
                stack.push(entry.path());
            } else if file_type.is_file() {
                if let Ok(meta) = entry.metadata() {
                    total = total.saturating_add(meta.len());
                }
            }
        }
    }

    total
}

fn is_likely_youtube_id(project_id: &str) -> bool {
    project_id.len() == 11
        && project_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

pub fn validate_project_id(project_id: &str) -> Result<(), String> {
    if project_id.is_empty()
        || project_id.trim().is_empty()
        || project_id != project_id.trim()
        || project_id == "."
        || project_id == ".."
        || project_id.contains("..")
        || project_id.contains('/')
        || project_id.contains('\\')
        || project_id.contains(':')
        || project_id.contains('\0')
    {
        return Err("Identificador de proyecto no válido".to_string());
    }

    let mut components = Path::new(project_id).components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(segment)), None) if segment == OsStr::new(project_id) => Ok(()),
        _ => Err("Identificador de proyecto no válido".to_string()),
    }
}

pub fn resolve_project_dir(projects_root: &Path, project_id: &str) -> Result<PathBuf, String> {
    validate_project_id(project_id)?;

    let canonical_root = fs::canonicalize(projects_root)
        .map_err(|_| "La carpeta de proyectos no existe".to_string())?;
    let candidate = projects_root.join(project_id);

    let symlink_meta = fs::symlink_metadata(&candidate)
        .map_err(|_| format!("No se encontró el proyecto '{project_id}'"))?;
    if symlink_meta.file_type().is_symlink() {
        return Err("No se permite operar sobre enlaces simbólicos de proyecto".to_string());
    }
    if !symlink_meta.is_dir() {
        return Err(format!(
            "La ruta del proyecto '{project_id}' no es una carpeta válida"
        ));
    }

    let canonical_target = fs::canonicalize(&candidate)
        .map_err(|err| format!("No se pudo resolver la carpeta del proyecto: {err}"))?;

    if canonical_target == canonical_root
        || canonical_target.parent() != Some(canonical_root.as_path())
    {
        return Err("Ruta de proyecto fuera del directorio permitido".to_string());
    }

    Ok(canonical_target)
}

pub fn rename_project_in_root(
    projects_root: &Path,
    project_id: &str,
    new_title: &str,
) -> Result<ProjectRenameResult, String> {
    let trimmed_title = new_title.trim();
    if trimmed_title.is_empty() {
        return Err("El título del proyecto no puede estar vacío".to_string());
    }
    if trimmed_title.chars().count() > MAX_PROJECT_TITLE_CHARS {
        return Err(format!(
            "El título no puede superar los {MAX_PROJECT_TITLE_CHARS} caracteres"
        ));
    }

    let project_dir = resolve_project_dir(projects_root, project_id)?;
    let project_json_path = project_dir.join("project.json");
    let updated_at = now_iso_timestamp();

    let mut payload = if let Some(mut existing) = read_json_object(&project_json_path) {
        existing
            .entry("id".to_string())
            .or_insert_with(|| Value::String(project_id.to_string()));
        existing.insert("title".to_string(), Value::String(trimmed_title.to_string()));
        existing.insert("updated_at".to_string(), Value::String(updated_at.clone()));
        existing
    } else {
        let legacy_source_meta = read_json_object(&project_dir.join("source_meta.json"));
        let legacy_local_path = legacy_source_meta
            .as_ref()
            .and_then(|m| non_empty_string(m.get("path")));

        let (source_type, source) = if let Some(path) = legacy_local_path {
            ("local", path)
        } else if project_id.starts_with("local_") {
            ("local", String::new())
        } else if is_likely_youtube_id(project_id) {
            (
                "youtube",
                format!("https://www.youtube.com/watch?v={project_id}"),
            )
        } else {
            ("unknown", String::new())
        };

        let mut map = serde_json::Map::new();
        map.insert("id".to_string(), Value::String(project_id.to_string()));
        map.insert("title".to_string(), Value::String(trimmed_title.to_string()));
        map.insert("source_type".to_string(), Value::String(source_type.to_string()));
        map.insert("source".to_string(), Value::String(source));
        map.insert("updated_at".to_string(), Value::String(updated_at.clone()));
        map
    };

    // Keep consistent key values even if existing project.json had empty id.
    if non_empty_string(payload.get("id")).is_none() {
        payload.insert("id".to_string(), Value::String(project_id.to_string()));
    }

    let serialized = serde_json::to_string_pretty(&Value::Object(payload))
        .map_err(|err| format!("No se pudo serializar project.json: {err}"))?;

    let tmp_path = project_dir.join("project.json.tmp");
    {
        let mut tmp_file = fs::File::create(&tmp_path)
            .map_err(|err| format!("No se pudo crear project.json.tmp: {err}"))?;
        if let Err(err) = tmp_file
            .write_all(serialized.as_bytes())
            .and_then(|_| tmp_file.sync_all())
        {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("No se pudo escribir project.json.tmp: {err}"));
        }
    }

    if let Err(err) = fs::rename(&tmp_path, &project_json_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("No se pudo guardar project.json: {err}"));
    }

    Ok(ProjectRenameResult {
        id: project_id.to_string(),
        title: trimmed_title.to_string(),
        updated_at,
    })
}

pub fn delete_project_in_root(
    projects_root: &Path,
    project_id: &str,
    pipeline_running: bool,
) -> Result<(), String> {
    if pipeline_running {
        return Err(
            "No se puede eliminar un proyecto mientras hay un pipeline en ejecución. Espera a que termine o cancélalo primero."
                .to_string(),
        );
    }

    let project_dir = resolve_project_dir(projects_root, project_id)?;
    fs::remove_dir_all(&project_dir)
        .map_err(|err| format!("No se pudo eliminar la carpeta del proyecto: {err}"))?;
    Ok(())
}

pub fn scan_projects(projects_root: &Path) -> Vec<ProjectSummary> {
    if !projects_root.is_dir() {
        return Vec::new();
    }

    let Ok(entries) = fs::read_dir(projects_root) else {
        return Vec::new();
    };

    let mut projects = Vec::new();

    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }

        let Some(folder_name) = dir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if folder_name.starts_with('.') {
            continue;
        }
        let id = folder_name.to_string();

        let clips_dir = dir.join("clips");
        if !clips_dir.is_dir() {
            continue;
        }

        let Ok(clip_entries) = fs::read_dir(&clips_dir) else {
            continue;
        };

        let mut clip_files: Vec<(Option<u32>, String, PathBuf)> = Vec::new();
        for clip_entry in clip_entries.flatten() {
            let path = clip_entry.path();
            if !is_mp4_file(&path) {
                continue;
            }
            let file_name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string();
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            let parsed_index = parse_clip_index(stem);
            clip_files.push((parsed_index, file_name, path));
        }

        if clip_files.is_empty() {
            continue;
        }

        clip_files.sort_by(|a, b| match (a.0, b.0) {
            (Some(ai), Some(bi)) => ai.cmp(&bi).then_with(|| a.1.cmp(&b.1)),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => a.1.cmp(&b.1),
        });

        let project_json_path = dir.join("project.json");
        let clips_json_path = dir.join("clips.json");
        let source_meta_path = dir.join("source_meta.json");

        let mut latest_time: Option<SystemTime> = None;
        update_latest_time(&mut latest_time, &dir);
        update_latest_time(&mut latest_time, &clips_dir);
        update_latest_time(&mut latest_time, &project_json_path);
        update_latest_time(&mut latest_time, &clips_json_path);

        let clips_meta = read_json_array(&clips_json_path);
        let total = clip_files.len() as u32;

        let mut clips = Vec::with_capacity(clip_files.len());
        for (pos, (parsed_index, _file_name, path)) in clip_files.into_iter().enumerate() {
            update_latest_time(&mut latest_time, &path);

            let index = parsed_index.unwrap_or((pos + 1) as u32);
            let meta_idx = parsed_index
                .and_then(|n| n.checked_sub(1))
                .map(|n| n as usize)
                .unwrap_or(pos);
            let meta = clips_meta.get(meta_idx).and_then(Value::as_object);

            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            let default_title = if parsed_index.is_some() {
                format!("Clip {index:02}")
            } else {
                stem.to_string()
            };

            let title = meta
                .and_then(|m| non_empty_string(m.get("title")).or_else(|| non_empty_string(m.get("titulo"))))
                .unwrap_or(default_title);
            let start = meta
                .and_then(|m| m.get("start"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let end = meta
                .and_then(|m| m.get("end"))
                .and_then(Value::as_f64)
                .unwrap_or(start);
            let viral_score = meta.and_then(|m| {
                m.get("viral_score")
                    .or_else(|| m.get("score"))
                    .or_else(|| m.get("puntuacion"))
                    .and_then(Value::as_f64)
            });
            let topic = meta.and_then(|m| non_empty_string(m.get("topic")));
            let payoff = meta.and_then(|m| non_empty_string(m.get("payoff")));

            clips.push(RenderedClip {
                index,
                total,
                path: normalize_explorer_path(&path),
                title,
                start,
                end,
                viral_score,
                topic,
                payoff,
                rendered_at: modified_epoch_ms(&path),
            });
        }

        let project_meta = read_json_object(&project_json_path);
        let legacy_source_meta = read_json_object(&source_meta_path);

        let legacy_local_path = legacy_source_meta
            .as_ref()
            .and_then(|m| non_empty_string(m.get("path")));
        let legacy_local_stem = legacy_local_path
            .as_deref()
            .and_then(|p| Path::new(p).file_stem().and_then(|s| s.to_str()))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let source = project_meta
            .as_ref()
            .and_then(|m| non_empty_string(m.get("source")))
            .or_else(|| legacy_local_path.clone());

        let source_type = project_meta
            .as_ref()
            .and_then(|m| non_empty_string(m.get("source_type")))
            .filter(|t| matches!(t.as_str(), "youtube" | "local" | "unknown"))
            .unwrap_or_else(|| {
                if legacy_local_path.is_some() || id.starts_with("local_") {
                    "local".to_string()
                } else {
                    "youtube".to_string()
                }
            });

        let title = project_meta
            .as_ref()
            .and_then(|m| non_empty_string(m.get("title")))
            .or(legacy_local_stem)
            .unwrap_or_else(|| id.clone());

        let updated_at = project_meta
            .as_ref()
            .and_then(|m| non_empty_string(m.get("updated_at")))
            .unwrap_or_else(|| format_system_time_iso(latest_time.unwrap_or(UNIX_EPOCH)));

        let size_bytes = calculate_dir_size(&dir);

        projects.push(ProjectSummary {
            id,
            title,
            source_type,
            source,
            project_dir: normalize_explorer_path(&dir),
            clips_dir: normalize_explorer_path(&clips_dir),
            updated_at,
            clip_count: clips.len(),
            size_bytes,
            clips,
        });
    }

    projects.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then_with(|| a.id.cmp(&b.id)));
    projects
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassifiedLogLine {
    pub level: LogLevel,
    pub progress_key: Option<&'static str>,
    pub is_ffmpeg_detail: bool,
}

#[derive(Debug, Default)]
pub struct StderrClassifier {
    in_traceback: bool,
}

impl StderrClassifier {
    pub fn classify(&mut self, raw_line: &str) -> ClassifiedLogLine {
        let trimmed = raw_line.trim();
        let is_indented = raw_line.starts_with(' ') || raw_line.starts_with('\t');

        if is_traceback_start(trimmed) {
            self.in_traceback = true;
            return ClassifiedLogLine {
                level: LogLevel::Error,
                progress_key: None,
                is_ffmpeg_detail: false,
            };
        }

        if self.in_traceback {
            if is_indented {
                return ClassifiedLogLine {
                    level: LogLevel::Error,
                    progress_key: None,
                    is_ffmpeg_detail: false,
                };
            }
            self.in_traceback = false;
            if is_python_exception_line(trimmed) {
                return ClassifiedLogLine {
                    level: LogLevel::Error,
                    progress_key: None,
                    is_ffmpeg_detail: false,
                };
            }
        }

        if is_ffmpeg_boilerplate(trimmed) {
            return ClassifiedLogLine {
                level: LogLevel::Info,
                progress_key: None,
                is_ffmpeg_detail: true,
            };
        }

        if let Some(key) = detect_progress_key(trimmed) {
            return ClassifiedLogLine {
                level: LogLevel::Info,
                progress_key: Some(key),
                is_ffmpeg_detail: false,
            };
        }

        let level = classify_standalone_stderr(raw_line, trimmed, is_indented);
        ClassifiedLogLine {
            level,
            progress_key: None,
            is_ffmpeg_detail: false,
        }
    }
}

#[cfg(test)]
pub fn classify_stderr_line(raw_line: &str) -> ClassifiedLogLine {
    let mut classifier = StderrClassifier::default();
    classifier.classify(raw_line)
}

pub fn is_ffmpeg_boilerplate(trimmed: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "ffmpeg version ",
        "built with ",
        "configuration:",
        "libavutil",
        "libavcodec",
        "libavformat",
        "libavdevice",
        "libavfilter",
        "libswscale",
        "libswresample",
        "libpostproc",
    ];
    PREFIXES.iter().any(|prefix| trimmed.starts_with(prefix))
}

pub fn detect_progress_key(trimmed: &str) -> Option<&'static str> {
    if trimmed.starts_with("[download]") {
        let is_status_note = trimmed.contains("Destination:")
            || trimmed.contains("has already been downloaded")
            || trimmed.contains("Resuming download");
        if !is_status_note
            && (trimmed.contains("% of ")
                || (trimmed.contains('%')
                    && (trimmed.contains("ETA")
                        || trimmed.contains(" at ")
                        || trimmed.contains(" in "))))
        {
            return Some("yt-dlp-download");
        }
        return None;
    }

    if trimmed.starts_with("frame=") && (trimmed.contains("fps=") || trimmed.contains("time=")) {
        return Some("ffmpeg-video");
    }

    if (trimmed.starts_with("size=") || trimmed.starts_with("Lsize="))
        && (trimmed.contains("time=") || trimmed.contains("bitrate="))
    {
        return Some("ffmpeg-audio");
    }

    None
}

fn is_traceback_start(trimmed: &str) -> bool {
    trimmed.starts_with("Traceback (most recent call last):")
        || trimmed.starts_with("During handling of the above exception,")
        || trimmed.starts_with("The above exception was the direct cause of")
}

fn is_python_exception_line(trimmed: &str) -> bool {
    let head = trimmed.split(':').next().unwrap_or("").trim();
    if head.is_empty() || head.contains(char::is_whitespace) {
        return false;
    }
    if !head
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
    {
        return false;
    }
    let last_segment = head.rsplit('.').next().unwrap_or(head);
    matches!(
        last_segment,
        "KeyboardInterrupt" | "SystemExit" | "StopIteration" | "GeneratorExit" | "Exception"
    ) || (last_segment.len() > "Error".len() && last_segment.ends_with("Error"))
        || (last_segment.len() > "Exception".len() && last_segment.ends_with("Exception"))
}

fn is_python_warning_line(trimmed: &str) -> bool {
    let head = trimmed.split(':').next().unwrap_or("").trim();
    if head.is_empty() || head.contains(char::is_whitespace) {
        return false;
    }
    let last_segment = head.rsplit('.').next().unwrap_or(head);
    last_segment.ends_with("Warning")
}

fn is_known_info_prefix(trimmed: &str) -> bool {
    const INFO_PREFIXES: &[&str] = &[
        "[youtube]",
        "[info]",
        "[download]",
        "[Merger]",
        "[ExtractAudio]",
        "[Fixup",
        "[Metadata]",
        "Deleting original file",
        "Input #",
        "Output #",
        "Metadata:",
        "Duration:",
        "Stream ",
        "Stream mapping:",
        "Press [q]",
        "Chapters:",
        "Chapter #",
        "Side data:",
        "video:",
    ];
    INFO_PREFIXES.iter().any(|prefix| trimmed.starts_with(prefix))
}

fn is_ffmpeg_metadata_entry(raw_line: &str, trimmed: &str, is_indented: bool) -> bool {
    if !is_indented {
        return false;
    }
    if trimmed.starts_with("File \"") {
        return false;
    }
    if let Some((key, _)) = trimmed.split_once(':') {
        let key_trimmed = key.trim();
        if !key_trimmed.is_empty()
            && !key_trimmed.eq_ignore_ascii_case("error")
            && !key_trimmed.eq_ignore_ascii_case("warning")
            && !is_python_exception_line(trimmed)
            && raw_line.starts_with("    ")
            && key_trimmed
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ' '))
        {
            return true;
        }
    }
    false
}

fn classify_bracketed_ffmpeg_line(trimmed: &str) -> Option<LogLevel> {
    if !trimmed.starts_with('[') {
        return None;
    }
    let close_idx = trimmed.find(']')?;
    let tag = &trimmed[1..close_idx];
    let body = trimmed[close_idx + 1..].trim();

    // Only treat FFmpeg component tags like "[mp4 @ 0x...]", "[Parsed_ass_2 @ ...]", "[out#0/mp4 @ ...]"
    if !tag.contains(" @ ") && !tag.starts_with("Parsed_") && !tag.starts_with("out#") && !tag.starts_with("in#") {
        return None;
    }

    let body_lower = body.to_ascii_lowercase();
    if body_lower.starts_with("warning")
        || body_lower.contains("warning:")
        || body_lower.contains("deprecated")
        || body_lower.contains("non-monotonous dts")
        || body_lower.contains("past duration")
        || body_lower.contains("frames duplicated")
    {
        return Some(LogLevel::Warn);
    }

    if body.starts_with("Error ")
        || body.starts_with("ERROR:")
        || body.starts_with("Invalid ")
        || body_lower.contains("no such file")
        || body_lower.contains("no such filter")
        || body_lower.contains("conversion failed")
        || body_lower.contains("failed")
        || body_lower.contains("cannot ")
        || body_lower.contains("could not ")
        || body_lower.contains("unable to ")
        || body_lower.contains("out of memory")
        || body_lower.contains("permission denied")
        || body_lower.contains("unrecognized option")
        || body_lower.contains("unknown encoder")
    {
        return Some(LogLevel::Error);
    }

    Some(LogLevel::Info)
}

fn classify_standalone_stderr(raw_line: &str, trimmed: &str, is_indented: bool) -> LogLevel {
    if trimmed.starts_with("WARNING:")
        || trimmed.starts_with("Warning:")
        || trimmed.contains("WARNING:")
        || is_python_warning_line(trimmed)
    {
        return LogLevel::Warn;
    }

    if trimmed.starts_with("ERROR:")
        || trimmed.starts_with("Error:")
        || trimmed.starts_with("FATAL:")
        || trimmed.starts_with("CRITICAL:")
        || is_python_exception_line(trimmed)
    {
        return LogLevel::Error;
    }

    if let Some(level) = classify_bracketed_ffmpeg_line(trimmed) {
        return level;
    }

    if is_known_info_prefix(trimmed) || is_ffmpeg_metadata_entry(raw_line, trimmed, is_indented) {
        return LogLevel::Info;
    }

    let lower = trimmed.to_ascii_lowercase();
    if trimmed.starts_with("Error ")
        || trimmed.starts_with("Invalid ")
        || lower.contains("conversion failed")
        || lower.contains("no such file")
        || lower.contains("permission denied")
        || lower.contains("invalid data found")
        || lower.contains("invalid argument")
        || lower.contains("unrecognized option")
        || lower.contains("unknown encoder")
        || lower.contains("failed")
    {
        return LogLevel::Error;
    }

    if lower.starts_with("warning ") || lower.contains("deprecated pixel format") {
        return LogLevel::Warn;
    }

    LogLevel::Info
}

pub fn kill_process_tree(pid: u32) -> Result<(), String> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;

        let output = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .map_err(|err| format!("No se pudo ejecutar taskkill: {err}"))?;

        if output.status.success() || output.status.code() == Some(128) {
            return Ok(());
        }

        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.to_lowercase().contains("not found")
            || stderr.to_lowercase().contains("no se encontró")
        {
            return Ok(());
        }

        Err(format!(
            "taskkill falló (código {:?}): {}",
            output.status.code(),
            stderr.trim()
        ))
    }

    #[cfg(not(windows))]
    {
        let term = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status()
            .map_err(|err| format!("No se pudo enviar SIGTERM: {err}"))?;

        if term.success() {
            return Ok(());
        }

        let kill = Command::new("kill")
            .args(["-9", &pid.to_string()])
            .status()
            .map_err(|err| format!("No se pudo enviar SIGKILL: {err}"))?;

        if kill.success() {
            Ok(())
        } else {
            Err(format!("kill falló con código {:?}", kill.code()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn base_options() -> PipelineOptions {
        PipelineOptions {
            source: "https://youtube.com/watch?v=abc123".to_string(),
            layout: "standard".to_string(),
            min_score: 7,
            max_clips: None,
            prompt: None,
            only_render: false,
            force_analyze: false,
        }
    }

    #[test]
    fn builds_default_pipeline_args() {
        let args = build_pipeline_args(&base_options()).expect("valid args");
        assert_eq!(
            args,
            vec![
                "-m",
                "src.pipeline",
                "https://youtube.com/watch?v=abc123",
                "--layout",
                "standard",
                "--min-score",
                "7",
                "--json-progress",
            ]
        );
    }

    #[test]
    fn builds_optional_pipeline_args() {
        let mut opts = base_options();
        opts.layout = "split".to_string();
        opts.min_score = 9;
        opts.max_clips = Some(3);
        opts.prompt = Some("  momentos divertidos  ".to_string());
        opts.only_render = true;
        opts.force_analyze = true;

        let args = build_pipeline_args(&opts).expect("valid args");
        assert_eq!(
            args,
            vec![
                "-m",
                "src.pipeline",
                "https://youtube.com/watch?v=abc123",
                "--layout",
                "split",
                "--min-score",
                "9",
                "--json-progress",
                "--max-clips",
                "3",
                "--prompt",
                "momentos divertidos",
                "--only-render",
                "--force-analyze",
            ]
        );
    }

    #[test]
    fn ignores_blank_prompt() {
        let mut opts = base_options();
        opts.prompt = Some("   ".to_string());
        let args = build_pipeline_args(&opts).expect("valid args");
        assert!(!args.iter().any(|a| a == "--prompt"));
    }

    #[test]
    fn rejects_invalid_options() {
        let mut empty = base_options();
        empty.source = "   ".to_string();
        assert!(build_pipeline_args(&empty).is_err());

        let mut bad_layout = base_options();
        bad_layout.layout = "vertical".to_string();
        assert!(build_pipeline_args(&bad_layout).is_err());

        let mut bad_score = base_options();
        bad_score.min_score = 11;
        assert!(build_pipeline_args(&bad_score).is_err());

        let mut zero_score = base_options();
        zero_score.min_score = 0;
        assert!(build_pipeline_args(&zero_score).is_err());

        let mut bad_max = base_options();
        bad_max.max_clips = Some(0);
        assert!(build_pipeline_args(&bad_max).is_err());
    }

    #[test]
    fn enriches_render_progress_event_with_clips_metadata() {
        let mut event = PipelineEvent {
            stage: "render".to_string(),
            status: "progress".to_string(),
            percent: 50,
            message: "Rendered clip 1/2".to_string(),
            data: json!({
                "current_clip": 1,
                "total_clips": 2,
                "path": "C:/proyectos/demo/clips/clip_01.mp4",
                "title": "Gran momento",
                "start": 12.5,
                "end": 42.0
            }),
        };
        let meta = vec![json!({
            "viral_score": 9,
            "topic": "comedia",
            "payoff": "remate inesperado"
        })];

        enrich_render_event(&mut event, &meta);

        assert_eq!(event.data["viral_score"], 9);
        assert_eq!(event.data["topic"], "comedia");
        assert_eq!(event.data["payoff"], "remate inesperado");
    }

    #[test]
    fn does_not_overwrite_existing_viral_score() {
        let mut event = PipelineEvent {
            stage: "render".to_string(),
            status: "progress".to_string(),
            percent: 100,
            message: "Rendered clip 1/1".to_string(),
            data: json!({
                "current_clip": 1,
                "viral_score": 8
            }),
        };
        let meta = vec![json!({ "viral_score": 4 })];

        enrich_render_event(&mut event, &meta);
        assert_eq!(event.data["viral_score"], 8);
    }

    #[test]
    fn normalizes_verbatim_windows_path() {
        let raw = Path::new(r"\\?\C:/proyectos/demo/clips");
        let normalized = normalize_explorer_path(raw);
        assert!(!normalized.starts_with(r"\\?\"));
        #[cfg(windows)]
        assert_eq!(normalized, r"C:\proyectos\demo\clips");
    }

    #[test]
    fn formats_powershell_command_with_safe_quoting() {
        let exe = Path::new(r"C:\~Espacio\My App\.venv\Scripts\python.exe");
        let args = vec![
            "-m".to_string(),
            "src.pipeline".to_string(),
            "https://youtube.com/watch?v=abc123&t=42".to_string(),
            "--layout".to_string(),
            "auto".to_string(),
            "--prompt".to_string(),
            "it's a test $var".to_string(),
        ];

        let formatted = format_powershell_command(exe, &args);
        assert_eq!(
            formatted,
            r"& 'C:\~Espacio\My App\.venv\Scripts\python.exe' -m src.pipeline 'https://youtube.com/watch?v=abc123&t=42' --layout auto --prompt 'it''s a test $var'"
        );
    }

    #[test]
    fn formats_powershell_command_without_unnecessary_quotes() {
        let exe = Path::new(r"C:\Clipper\.venv\Scripts\python.exe");
        let args = vec![
            "-m".to_string(),
            "src.pipeline".to_string(),
            r"C:\Videos\clip_01.mp4".to_string(),
            "--layout".to_string(),
            "split".to_string(),
        ];

        let formatted = format_powershell_command(exe, &args);
        #[cfg(windows)]
        assert_eq!(
            formatted,
            r"C:\Clipper\.venv\Scripts\python.exe -m src.pipeline C:\Videos\clip_01.mp4 --layout split"
        );
    }

    #[test]
    fn generates_iso_utc_timestamp() {
        let ts = now_iso_timestamp();
        assert_eq!(ts.len(), 24);
        assert!(ts.ends_with('Z'));
        assert_eq!(&ts[4..5], "-");
        assert_eq!(&ts[7..8], "-");
        assert_eq!(&ts[10..11], "T");
        assert_eq!(&ts[13..14], ":");
        assert_eq!(&ts[16..17], ":");
        assert_eq!(&ts[19..20], ".");
    }

    #[test]
    fn classifies_yt_dlp_info_warnings_and_errors() {
        let info_lines = [
            "[youtube] Extracting URL: https://youtube.com/watch?v=abc123",
            "[info] abc123: Downloading 1 format(s): 137+140",
            "[download] Destination: proyectos/abc123/video.mp4",
            "[Merger] Merging formats into \"proyectos/abc123/video.mp4\"",
            "Deleting original file proyectos/abc123/video.f137.mp4 (pass -k to keep)",
        ];
        for line in info_lines {
            let result = classify_stderr_line(line);
            assert_eq!(result.level, LogLevel::Info, "expected Info for: {line}");
            assert_eq!(result.progress_key, None);
            assert!(!result.is_ffmpeg_detail);
        }

        let progress = classify_stderr_line(
            "[download]  14.1% of   45.23MiB at    8.12MiB/s ETA 00:04",
        );
        assert_eq!(progress.level, LogLevel::Info);
        assert_eq!(progress.progress_key, Some("yt-dlp-download"));

        let final_progress = classify_stderr_line(
            "[download] 100% of   45.23MiB in 00:00:05 at 8.85MiB/s",
        );
        assert_eq!(final_progress.level, LogLevel::Info);
        assert_eq!(final_progress.progress_key, Some("yt-dlp-download"));

        let warning = classify_stderr_line(
            "WARNING: [youtube] No supported JavaScript runtime could be found.",
        );
        assert_eq!(warning.level, LogLevel::Warn);

        let err = classify_stderr_line("ERROR: [youtube] abc123: Video unavailable");
        assert_eq!(err.level, LogLevel::Error);
    }

    #[test]
    fn classifies_ffmpeg_boilerplate_progress_warnings_and_errors() {
        let boilerplate = [
            "ffmpeg version 7.1-essentials_build Copyright (c) 2000-2024 the FFmpeg developers",
            "  built with gcc 14.2.0 (Rev1, Built by MSYS2 project)",
            "  configuration: --enable-gpl --enable-nvenc",
            "  libavutil      59. 39.100 / 59. 39.100",
            "  libavcodec     61. 19.100 / 61. 19.100",
            "  libswresample   5.  3.100 /  5.  3.100",
        ];
        for line in boilerplate {
            let result = classify_stderr_line(line);
            assert_eq!(result.level, LogLevel::Info, "expected Info for: {line}");
            assert!(result.is_ffmpeg_detail, "expected ffmpeg detail for: {line}");
        }

        let info_lines = [
            "Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'video.mp4':",
            "  Metadata:",
            "    title           : My Error Story Failed Test",
            "  Duration: 00:10:00.00, start: 0.000000, bitrate: 4500 kb/s",
            "  Stream #0:0[0x1]: Video: h264 (High), yuv420p, 1920x1080",
            "Stream mapping:",
            "Press [q] to stop, [?] for help",
            "[Parsed_ass_2 @ 0000021] Shaper: FriBidi 1.0.15",
            "[mp4 @ 0000021] Starting second pass: moving the moov atom",
            "[out#0/mp4 @ 0000021] video:17800KiB audio:480KiB muxing overhead: 0.83%",
            "[aac @ 0000021] Qavg: 123.456",
        ];
        for line in info_lines {
            let result = classify_stderr_line(line);
            assert_eq!(result.level, LogLevel::Info, "expected Info for: {line}");
            assert!(!result.is_ffmpeg_detail);
        }

        let video_prog = classify_stderr_line(
            "frame= 1293 fps=512 q=23.0 size=   12288KiB time=00:00:21.55 bitrate=4670.3kbits/s speed=8.53x",
        );
        assert_eq!(video_prog.level, LogLevel::Info);
        assert_eq!(video_prog.progress_key, Some("ffmpeg-video"));

        let audio_prog = classify_stderr_line(
            "size=    2048KiB time=00:02:10.00 bitrate= 128.0kbits/s speed=95.2x",
        );
        assert_eq!(audio_prog.level, LogLevel::Info);
        assert_eq!(audio_prog.progress_key, Some("ffmpeg-audio"));

        let warn = classify_stderr_line(
            "[swscaler @ 0000021] deprecated pixel format used, make sure you did set range correctly",
        );
        assert_eq!(warn.level, LogLevel::Warn);

        let err_lines = [
            "Error opening input file missing.mp4.",
            "missing.mp4: No such file or directory",
            "Conversion failed!",
            "[h264_nvenc @ 0000021] OpenEncodeSessionEx failed: out of memory (10)",
            "Invalid data found when processing input",
        ];
        for line in err_lines {
            let result = classify_stderr_line(line);
            assert_eq!(result.level, LogLevel::Error, "expected Error for: {line}");
        }
    }

    #[test]
    fn classifies_multiline_python_traceback_and_exceptions() {
        let mut classifier = StderrClassifier::default();
        let traceback = [
            "Traceback (most recent call last):",
            "  File \"C:\\Clipper\\src\\pipeline.py\", line 421, in main",
            "    run_pipeline(source=args.source)",
            "  File \"C:\\Clipper\\src\\analyze.py\", line 182, in analyze_transcript",
            "    response = ollama.chat(model=model, messages=messages)",
            "    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
            "ConnectionError: Failed to connect to Ollama at http://localhost:11434",
        ];

        for line in traceback {
            let result = classifier.classify(line);
            assert_eq!(result.level, LogLevel::Error, "expected Error for: {line}");
        }

        // Subsequent normal line after traceback ends should classify as Info again.
        let after = classifier.classify("[download] Destination: clip.mp4");
        assert_eq!(after.level, LogLevel::Info);
    }

    fn make_temp_projects_root(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "clipper_scan_{label}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&root).expect("create temp root");
        root
    }

    #[test]
    fn scans_projects_with_project_json_and_clips_metadata() {
        let root = make_temp_projects_root("meta");

        // Newer project with project.json and out-of-order clip numbers (clip_02 vs clip_10)
        let newer = root.join("NewVid12345");
        let newer_clips = newer.join("clips");
        fs::create_dir_all(&newer_clips).expect("create newer clips");
        fs::write(newer_clips.join("clip_10.mp4"), b"mp4").expect("write clip 10");
        fs::write(newer_clips.join("clip_02.mp4"), b"mp4").expect("write clip 02");
        fs::write(newer_clips.join("notes.txt"), b"ignore").expect("write txt");
        fs::write(
            newer.join("project.json"),
            serde_json::to_string(&json!({
                "id": "NewVid12345",
                "title": "Directo épico de prueba",
                "source": "https://www.youtube.com/watch?v=NewVid12345",
                "source_type": "youtube",
                "updated_at": "2026-12-19T22:00:00Z"
            }))
            .unwrap(),
        )
        .expect("write project.json");

        let mut clips_meta = vec![json!({}); 10];
        clips_meta[1] = json!({
            "title": "Clip dos",
            "start": 10.5,
            "end": 35.0,
            "viral_score": 8.5,
            "topic": "gaming",
            "payoff": "clutch final"
        });
        clips_meta[9] = json!({
            "titulo": "Clip diez",
            "start": 120.0,
            "end": 165.5,
            "puntuacion": 9,
            "topic": "humor"
        });
        fs::write(newer.join("clips.json"), serde_json::to_string(&clips_meta).unwrap())
            .expect("write clips.json");

        // Older project
        let older = root.join("OldVid67890");
        fs::create_dir_all(older.join("clips")).expect("create older clips");
        fs::write(older.join("clips").join("clip_01.mp4"), b"mp4").expect("write clip 01");
        fs::write(
            older.join("project.json"),
            serde_json::to_string(&json!({
                "id": "OldVid67890",
                "title": "Vídeo anterior",
                "source": "https://youtu.be/OldVid67890",
                "source_type": "youtube",
                "updated_at": "2026-12-18T10:00:00Z"
            }))
            .unwrap(),
        )
        .expect("write older project.json");

        // Folder with zero mp4 clips must be excluded
        let empty_proj = root.join("EmptyProj11");
        fs::create_dir_all(empty_proj.join("clips")).expect("create empty clips");
        fs::write(empty_proj.join("clips").join("clip_01.ass"), b"sub").expect("write ass");

        let projects = scan_projects(&root);
        let _ = fs::remove_dir_all(&root);

        assert_eq!(projects.len(), 2);
        assert_eq!(projects[0].id, "NewVid12345");
        assert_eq!(projects[0].title, "Directo épico de prueba");
        assert_eq!(projects[0].source_type, "youtube");
        assert_eq!(projects[0].clip_count, 2);
        assert_eq!(projects[0].clips[0].index, 2);
        assert_eq!(projects[0].clips[0].title, "Clip dos");
        assert_eq!(projects[0].clips[0].start, 10.5);
        assert_eq!(projects[0].clips[0].end, 35.0);
        assert_eq!(projects[0].clips[0].viral_score, Some(8.5));
        assert_eq!(projects[0].clips[0].topic.as_deref(), Some("gaming"));
        assert_eq!(projects[0].clips[0].payoff.as_deref(), Some("clutch final"));
        assert_eq!(projects[0].clips[1].index, 10);
        assert_eq!(projects[0].clips[1].title, "Clip diez");
        assert_eq!(projects[0].clips[1].viral_score, Some(9.0));
        assert_eq!(projects[1].id, "OldVid67890");
    }

    #[test]
    fn scans_legacy_projects_without_project_json() {
        let root = make_temp_projects_root("legacy");

        // Legacy YouTube folder (no project.json, no source_meta.json)
        let yt = root.join("sbDNHBtuqs8");
        fs::create_dir_all(yt.join("clips")).expect("create yt clips");
        fs::write(yt.join("clips").join("clip_01.mp4"), b"mp4").expect("write yt clip");

        // Legacy local folder with source_meta.json
        let local = root.join("local_my_stream_abcd1234");
        fs::create_dir_all(local.join("clips")).expect("create local clips");
        fs::write(local.join("clips").join("clip_01.mp4"), b"mp4").expect("write local clip");
        fs::write(
            local.join("source_meta.json"),
            serde_json::to_string(&json!({
                "path": "C:/Videos/GrabacionOBS_2026.mkv",
                "size": 123456,
                "mtime_ns": 999
            }))
            .unwrap(),
        )
        .expect("write source_meta.json");

        let projects = scan_projects(&root);
        let _ = fs::remove_dir_all(&root);

        assert_eq!(projects.len(), 2);

        let yt_proj = projects.iter().find(|p| p.id == "sbDNHBtuqs8").expect("yt project");
        assert_eq!(yt_proj.title, "sbDNHBtuqs8");
        assert_eq!(yt_proj.source_type, "youtube");
        assert_eq!(yt_proj.source, None);
        assert_eq!(yt_proj.clips[0].title, "Clip 01");
        assert!(yt_proj.updated_at.ends_with('Z'));

        let local_proj = projects
            .iter()
            .find(|p| p.id == "local_my_stream_abcd1234")
            .expect("local project");
        assert_eq!(local_proj.title, "GrabacionOBS_2026");
        assert_eq!(local_proj.source_type, "local");
        assert_eq!(
            local_proj.source.as_deref(),
            Some("C:/Videos/GrabacionOBS_2026.mkv")
        );
    }

    #[test]
    fn calculates_project_size_bytes_recursively() {
        let root = make_temp_projects_root("size");
        let proj = root.join("SizeVid1234");
        let clips = proj.join("clips");
        let nested = proj.join("subs").join("cache");
        fs::create_dir_all(&clips).expect("create clips");
        fs::create_dir_all(&nested).expect("create nested");

        let video_bytes = vec![0u8; 4_096];
        let clip_bytes = vec![1u8; 1_500];
        let nested_bytes = vec![2u8; 321];
        let project_json = serde_json::to_string(&json!({
            "id": "SizeVid1234",
            "title": "Prueba tamaño",
            "source_type": "youtube",
            "updated_at": "2026-12-19T22:00:00Z"
        }))
        .unwrap();

        fs::write(proj.join("video.mp4"), &video_bytes).expect("write video");
        fs::write(clips.join("clip_01.mp4"), &clip_bytes).expect("write clip");
        fs::write(nested.join("clip_01.ass"), &nested_bytes).expect("write ass");
        fs::write(proj.join("project.json"), &project_json).expect("write project.json");

        let expected = (video_bytes.len()
            + clip_bytes.len()
            + nested_bytes.len()
            + project_json.len()) as u64;

        let projects = scan_projects(&root);
        let _ = fs::remove_dir_all(&root);

        assert_eq!(projects.len(), 1);
        assert_eq!(projects[0].size_bytes, expected);

        let serialized = serde_json::to_value(&projects[0]).expect("serialize project");
        assert_eq!(serialized["sizeBytes"], expected);
    }

    #[test]
    fn renames_existing_project_json_preserving_fields() {
        let root = make_temp_projects_root("rename_existing");
        let proj = root.join("VidExist123");
        fs::create_dir_all(&proj).expect("create project");
        fs::write(
            proj.join("project.json"),
            serde_json::to_string_pretty(&json!({
                "id": "VidExist123",
                "title": "Título original",
                "source": "https://www.youtube.com/watch?v=VidExist123",
                "source_type": "youtube",
                "updated_at": "2026-01-01T00:00:00Z",
                "custom_flag": true
            }))
            .unwrap(),
        )
        .expect("write project.json");

        let renamed = rename_project_in_root(&root, "VidExist123", "  Nuevo título épico  ")
            .expect("rename existing");

        assert_eq!(renamed.id, "VidExist123");
        assert_eq!(renamed.title, "Nuevo título épico");
        assert!(renamed.updated_at.ends_with('Z'));
        assert_ne!(renamed.updated_at, "2026-01-01T00:00:00Z");
        assert!(!proj.join("project.json.tmp").exists());

        let saved: Value =
            serde_json::from_str(&fs::read_to_string(proj.join("project.json")).unwrap()).unwrap();
        assert_eq!(saved["id"], "VidExist123");
        assert_eq!(saved["title"], "Nuevo título épico");
        assert_eq!(saved["source"], "https://www.youtube.com/watch?v=VidExist123");
        assert_eq!(saved["source_type"], "youtube");
        assert_eq!(saved["updated_at"], renamed.updated_at);
        assert_eq!(saved["custom_flag"], true);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn renames_legacy_folders_creating_project_json() {
        let root = make_temp_projects_root("rename_legacy");

        // Legacy YouTube folder without project.json
        let yt = root.join("sbDNHBtuqs8");
        fs::create_dir_all(&yt).expect("create yt folder");

        // Legacy local folder with source_meta.json
        let local = root.join("local_stream_12345678");
        fs::create_dir_all(&local).expect("create local folder");
        fs::write(
            local.join("source_meta.json"),
            serde_json::to_string(&json!({
                "path": "C:/Videos/stream.mkv",
                "size": 100,
                "mtime_ns": 1
            }))
            .unwrap(),
        )
        .expect("write source_meta");

        // Legacy folder with unrecognized ID
        let unknown = root.join("custom_archive");
        fs::create_dir_all(&unknown).expect("create unknown folder");

        let yt_res =
            rename_project_in_root(&root, "sbDNHBtuqs8", "Directo clásico").expect("rename yt");
        let local_res = rename_project_in_root(&root, "local_stream_12345678", "Grabación local")
            .expect("rename local");
        let unknown_res =
            rename_project_in_root(&root, "custom_archive", "Archivo manual").expect("rename misc");

        let yt_json: Value =
            serde_json::from_str(&fs::read_to_string(yt.join("project.json")).unwrap()).unwrap();
        assert_eq!(yt_json["id"], "sbDNHBtuqs8");
        assert_eq!(yt_json["title"], "Directo clásico");
        assert_eq!(yt_json["source_type"], "youtube");
        assert_eq!(yt_json["source"], "https://www.youtube.com/watch?v=sbDNHBtuqs8");
        assert_eq!(yt_json["updated_at"], yt_res.updated_at);

        let local_json: Value =
            serde_json::from_str(&fs::read_to_string(local.join("project.json")).unwrap()).unwrap();
        assert_eq!(local_json["id"], "local_stream_12345678");
        assert_eq!(local_json["title"], "Grabación local");
        assert_eq!(local_json["source_type"], "local");
        assert_eq!(local_json["source"], "C:/Videos/stream.mkv");
        assert_eq!(local_json["updated_at"], local_res.updated_at);

        let unknown_json: Value =
            serde_json::from_str(&fs::read_to_string(unknown.join("project.json")).unwrap())
                .unwrap();
        assert_eq!(unknown_json["id"], "custom_archive");
        assert_eq!(unknown_json["title"], "Archivo manual");
        assert_eq!(unknown_json["source_type"], "unknown");
        assert_eq!(unknown_json["source"], "");
        assert_eq!(unknown_json["updated_at"], unknown_res.updated_at);

        // Title validation edge cases
        assert!(rename_project_in_root(&root, "sbDNHBtuqs8", "   ").is_err());
        let too_long = "á".repeat(MAX_PROJECT_TITLE_CHARS + 1);
        assert!(rename_project_in_root(&root, "sbDNHBtuqs8", &too_long).is_err());
        let max_valid = "á".repeat(MAX_PROJECT_TITLE_CHARS);
        assert!(rename_project_in_root(&root, "sbDNHBtuqs8", &max_valid).is_ok());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn deletes_valid_project_folder_and_refuses_while_running() {
        let root = make_temp_projects_root("delete_valid");
        let target = root.join("ToDelete123");
        let sibling = root.join("KeepMe12345");
        fs::create_dir_all(target.join("clips")).expect("create target");
        fs::write(target.join("clips").join("clip_01.mp4"), b"data").expect("write target clip");
        fs::create_dir_all(sibling.join("clips")).expect("create sibling");
        fs::write(sibling.join("clips").join("clip_01.mp4"), b"keep").expect("write sibling clip");

        let blocked = delete_project_in_root(&root, "ToDelete123", true);
        assert!(blocked.is_err());
        assert!(target.exists(), "folder must not be deleted while pipeline runs");

        delete_project_in_root(&root, "ToDelete123", false).expect("delete target");
        assert!(!target.exists());
        assert!(sibling.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_path_traversal_project_ids() {
        let base = make_temp_projects_root("traversal");
        let projects_root = base.join("proyectos");
        let outside = base.join("outside_secret");
        let nested_parent = projects_root.join("a");
        fs::create_dir_all(nested_parent.join("b")).expect("create nested");
        fs::create_dir_all(&outside).expect("create outside");
        fs::write(outside.join("keep.txt"), b"important").expect("write outside file");

        let invalid_ids = [
            "",
            "   ",
            ".",
            "..",
            "../",
            "..\\",
            "../outside_secret",
            "..\\outside_secret",
            "a/b",
            "a\\b",
            "foo..bar",
            "/abs",
            "C:foo",
            " valid ",
        ];

        for bad_id in invalid_ids {
            assert!(
                rename_project_in_root(&projects_root, bad_id, "Título válido").is_err(),
                "rename should reject '{bad_id}'"
            );
            assert!(
                delete_project_in_root(&projects_root, bad_id, false).is_err(),
                "delete should reject '{bad_id}'"
            );
        }

        assert!(projects_root.exists());
        assert!(outside.join("keep.txt").exists());
        assert!(nested_parent.join("b").exists());

        let _ = fs::remove_dir_all(&base);
    }
}
