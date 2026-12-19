use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

use crate::models::{PipelineEvent, PipelineOptions};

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

pub fn now_iso_timestamp() -> String {
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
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
}
