export interface HealthResponse {
  status: "ok" | "starting";
  service: string;
  version: string;
  model_loaded: boolean;
  timestamp: string;
}

export interface RandomForestInfo {
  threshold: number;
  n_estimators: number;
  max_depth: number | null;
}

export interface FusionInfo {
  weights: {
    random_forest: number;
    behavioral_risk: number;
  };
  threshold: number;
}

export interface ModelResponse {
  status: "ready" | "not_ready";
  model_loaded: boolean;
  artifact_schema_version?: string;
  artifact_created_at?: string;
  random_forest?: RandomForestInfo;
  fusion?: FusionInfo;
  baseline_users?: number;
}

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ??
  "http://127.0.0.1:8000";

async function request<T>(
  path: string,
): Promise<T> {
  const response = await fetch(
    `${API_BASE_URL}${path}`,
  );

  if (!response.ok) {
    throw new Error(
      `TRUSTRA API request failed: ${response.status} ${response.statusText}`,
    );
  }

  return response.json() as Promise<T>;
}

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/health");
}

export function getModel(): Promise<ModelResponse> {
  return request<ModelResponse>("/model");
}