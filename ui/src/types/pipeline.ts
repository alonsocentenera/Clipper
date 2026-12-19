export type LayoutMode = "auto" | "standard" | "split";

export type StageId = "download" | "transcribe" | "analyze" | "render";

export type EventStage = StageId | "done";

export type EventStatus = "started" | "progress" | "completed" | "error" | "cancelled";

export type StageVisualStatus = "idle" | "active" | "completed" | "error" | "cancelled" | "skipped";

export interface PipelineOptions {
  source: string;
  layout: LayoutMode;
  minScore: number;
  maxClips: number | null;
  prompt: string | null;
  onlyRender: boolean;
  forceAnalyze?: boolean;
}

export interface PipelineEvent {
  stage: EventStage;
  status: EventStatus;
  percent: number;
  message: string;
  data: Record<string, unknown>;
}

export interface StageState {
  status: StageVisualStatus;
  percent: number;
  cached: boolean;
  detail: string;
}

export interface RenderedClip {
  index: number;
  total: number;
  path: string;
  title: string;
  start: number;
  end: number;
  viralScore: number | null;
  topic: string | null;
  payoff?: string | null;
  renderedAt: number;
}

export type ProjectSourceType = "youtube" | "local" | "unknown";

export type StudioTab = "studio" | "library";

export interface ProjectSummary {
  id: string;
  title: string;
  sourceType: ProjectSourceType;
  source: string | null;
  projectDir: string;
  clipsDir: string;
  updatedAt: string;
  clipCount: number;
  sizeBytes: number;
  clips: RenderedClip[];
}

export interface ProjectRenameResult {
  id: string;
  title: string;
  updatedAt: string;
}

export interface EnvironmentStatus {
  pythonAvailable: boolean;
  pythonPath: string | null;
  pythonVersion: string | null;
  ollamaReachable: boolean;
  ollamaModels: string[];
  projectRoot: string;
  error: string | null;
}

export type LogStream = "command" | "stdout" | "stderr" | "system";

export type LogLevel = "info" | "warn" | "error";

export interface PipelineLogEvent {
  timestamp: string;
  stream: LogStream;
  level: LogLevel;
  text: string;
  progressKey?: string;
  isFfmpegDetail?: boolean;
}

export interface ConsoleLogEntry extends PipelineLogEvent {
  id: number;
}
