use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PipelineOptions {
    pub source: String,
    pub layout: String,
    pub min_score: u8,
    pub max_clips: Option<u32>,
    pub prompt: Option<String>,
    pub only_render: bool,
    #[serde(default)]
    pub force_analyze: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineEvent {
    pub stage: String,
    pub status: String,
    pub percent: u8,
    pub message: String,
    #[serde(default)]
    pub data: Value,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum LogStream {
    Command,
    Stdout,
    Stderr,
    System,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum LogLevel {
    Info,
    Warn,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PipelineLogEvent {
    pub timestamp: String,
    pub stream: LogStream,
    pub level: LogLevel,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress_key: Option<String>,
    #[serde(default)]
    pub is_ffmpeg_detail: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RenderedClip {
    pub index: u32,
    pub total: u32,
    pub path: String,
    pub title: String,
    pub start: f64,
    pub end: f64,
    pub viral_score: Option<f64>,
    pub topic: Option<String>,
    pub payoff: Option<String>,
    pub rendered_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ProjectSummary {
    pub id: String,
    pub title: String,
    pub source_type: String,
    pub source: Option<String>,
    pub project_dir: String,
    pub clips_dir: String,
    pub updated_at: String,
    pub clip_count: usize,
    #[serde(rename = "sizeBytes")]
    pub size_bytes: u64,
    pub clips: Vec<RenderedClip>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ProjectRenameResult {
    pub id: String,
    pub title: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EnvironmentStatus {
    pub python_available: bool,
    pub python_path: Option<String>,
    pub python_version: Option<String>,
    pub ollama_reachable: bool,
    pub ollama_models: Vec<String>,
    pub project_root: String,
    pub error: Option<String>,
}
