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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum LogStream {
    Command,
    Stdout,
    Stderr,
    System,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineLogEvent {
    pub timestamp: String,
    pub stream: LogStream,
    pub text: String,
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
