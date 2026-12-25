export interface HealthResponse { status: "ok" | "starting" | "degraded"; service: string; version: string; environment?: string; analysis_mode?: "worker" | "request_triggered"; model_loaded: boolean; database_ready?: boolean; schema_ready?: boolean; migration_revision?: string | null; ingestion_ready?: boolean; timestamp: string; }
export interface AnalysisOperations {
  checked_at: string; analysis_mode?: "worker" | "request_triggered"; last_successful_ingestion_at: string | null;
  jobs: { pending: number; pending_baseline: number; queued: number; processing: number; completed: number; failed: number; excluded: number };
  completed_latency_ms: { sample_size: number; average: number | null; p95: number | null };
  active_workers: { worker_id: string; started_at: string; last_seen_at: string }[];
  connected_sources?: { source: string; event_count: number; last_ingested_at: string | null }[];
  recent_failures?: { job_id: string; event_id: string; attempts: number; error: string; updated_at: string }[];
}
export interface AnalysisRetryResult {
  analysis_mode: "worker" | "request_triggered";
  batch_limit: number;
  reset_failed: number;
  attempted: number;
  completed: number;
  pending_baseline: number;
  excluded: number;
  requeued: number;
  failed: number;
  timed_out: boolean;
  elapsed_ms: number;
}
export interface ModelResponse {
  status: "ready" | "not_ready";
  model_loaded: boolean;
  artifact_schema_version?: string;
  artifact_created_at?: string;
  artifact_fingerprint?: string;
  random_forest?: { threshold: number; n_estimators: number; max_depth: number | null };
  fusion?: { weights: { random_forest: number; behavioral_risk: number }; threshold: number };
  baseline_users?: number;
}
export interface Page<T> { items: T[]; page: number; page_size: number; total: number; }
export interface UserRow { id: string; external_id: string; name: string; email: string | null; status: string; created_at: string; last_seen_at: string | null; }
export interface SequenceFinding {
  rule_id: string;
  title: string;
  severity: string;
  confidence: string;
  summary: string;
  mitre_detection_strategy: string;
  ocsf_class_uid: number;
  correlating_event_ids: string[];
  required_fields: string[];
}
export interface SequenceEvidence {
  engine_version: string;
  observation_window_minutes: number;
  data_confidence: string;
  missing_telemetry: string[];
  unsupported_rules?: string[];
  findings: SequenceFinding[];
}
export interface EventAssessment {
  score: number;
  decision: string;
  risk_level: string;
  reasons: string[];
  model_fingerprint?: string | null;
  baseline_version?: number | null;
  sequence_evidence?: SequenceEvidence | null;
}
export interface EventRow {
  id: string; user_external_id: string; external_event_id: string | null; source: string; event_type: string;
  timestamp: string; device_id: string | null; ip_address: string | null; country: string | null;
  region: string | null; city: string | null; success: boolean; payload: Record<string, unknown> | null;
  ingested_at: string; assessment: EventAssessment | null;
  analysis_status?: "pending_baseline" | "queued" | "processing" | "completed" | "failed" | "excluded" | "pending" | null;
  analysis_attempts?: number; analysis_detail?: string | null;
}
export interface AlertRow {
  id: string; title: string; description: string; severity: string; status: string;
  created_at: string; acknowledged_at: string | null; resolved_at: string | null;
  user_id: string; event_id: string; event_type: string; score: number;
}
export interface AnalystAccount { id: string; email: string; role: "admin" | "analyst" | "viewer"; }
export interface DirectoryAccount extends AnalystAccount {
  status: "active" | "inactive"; created_at: string; last_login_at: string | null; active_sessions: number;
}
export interface AccountSession {
  id: string; created_at: string; expires_at: string; revoked_at: string | null; status: "active" | "expired" | "revoked";
}
export interface AuditEntry {
  id: string; actor_account_id: string | null; actor_email: string | null; action: string;
  resource_type: string; resource_id: string | null; metadata: Record<string, unknown> | null; created_at: string;
}
export interface Baseline {
  status: "onboarding" | "insufficient_history" | "mature"; event_count: number; minimum_events: number;
  version: number | null; profile?: Record<string, unknown>; updated_at?: string;
  drift_score?: number; drift_detected?: boolean;
}
export interface BaselineVersion { version: number; profile: Record<string, unknown>; source_event_ids: string[]; change_reason: string; created_at: string; }
export interface AnalysisResult {
  event_id: string; user_id: string; hybrid_score: number; threshold: number; decision: string;
  reasons: string[]; assessment_id: string; baseline_version: number | null; reused: boolean;
}

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";
const TOKEN_KEY = "trustra_access_token";
const token = () => localStorage.getItem(TOKEN_KEY);

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (token()) headers.set("Authorization", `Bearer ${token()}`);
  if (init.body && !headers.has("Content-Type")) headers.set("Content-Type", "application/json");
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, { ...init, headers });
  } catch {
    throw new ApiError("Unable to reach the TRUSTRA API service. Please try again shortly.", 0);
  }
  if (!response.ok) {
    let message = response.status === 503
      ? "TRUSTRA is temporarily unable to connect to its database. Please try again shortly."
      : `Request failed (${response.status})`;
    try {
      const body = await response.json() as { detail?: string };
      if (body.detail) message = body.detail;
    } catch { /* Keep the status based message when the response is not JSON. */ }
    throw new ApiError(message, response.status);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

export function clearStoredSession() { localStorage.removeItem(TOKEN_KEY); }
export async function login(email: string, password: string): Promise<AnalystAccount> {
  const result = await request<{ access_token: string; account: AnalystAccount }>("/auth/login", {
    method: "POST", body: JSON.stringify({ email, password }),
  });
  localStorage.setItem(TOKEN_KEY, result.access_token);
  return result.account;
}
export function getAccount() { return request<AnalystAccount>("/auth/me"); }
export async function logout() {
  try { await request<void>("/auth/logout", { method: "POST" }); }
  finally { clearStoredSession(); }
}
export function getHealth() { return request<HealthResponse>("/health"); }
export function getModel() { return request<ModelResponse>("/model"); }
export function getAnalysisOperations() { return request<AnalysisOperations>("/operations/analysis"); }
export function retryAnalysisJobs(maxJobs = 5, includeFailed = true) {
  return request<AnalysisRetryResult>("/operations/analysis/retry", {
    method: "POST",
    body: JSON.stringify({ max_jobs: maxJobs, include_failed: includeFailed }),
  });
}
export function getUsers(
  page = 1,
  status = "",
  search = "",
  sortBy: "created_at" | "name" | "status" | "last_seen_at" = "created_at",
  sortDir: "asc" | "desc" = "desc",
) {
  const query = new URLSearchParams({
    page: String(page),
    page_size: "50",
    sort_by: sortBy,
    sort_dir: sortDir,
  });
  if (status) query.set("status", status);
  if (search.trim()) query.set("search", search.trim());
  return request<Page<UserRow>>(`/users?${query}`);
}
export function getUser(id: string) { return request<UserRow>(`/users/${encodeURIComponent(id)}`); }
export function createUser(input: { external_id: string; name: string; email?: string }) {
  return request<UserRow>("/users", { method: "POST", body: JSON.stringify(input) });
}
export function updateUser(id: string, input: Partial<Pick<UserRow, "name" | "email" | "status">>) {
  return request<UserRow>(`/users/${encodeURIComponent(id)}`, { method: "PATCH", body: JSON.stringify(input) });
}
export function getEvents(page = 1, filters: { user?: string; type?: string; source?: string; eventId?: string; assessed?: boolean } = {}) {
  const query = new URLSearchParams({ page: String(page), page_size: "50" });
  if (filters.user) query.set("user_external_id", filters.user);
  if (filters.type) query.set("event_type", filters.type);
  if (filters.source) query.set("source", filters.source);
  if (filters.eventId) query.set("event_id", filters.eventId);
  if (filters.assessed !== undefined) query.set("assessed", String(filters.assessed));
  return request<Page<EventRow>>(`/events?${query}`);
}
export function getUserEvents(id: string, page = 1) {
  return request<Page<EventRow>>(`/users/${encodeURIComponent(id)}/events?page=${page}&page_size=50`);
}
export function analyzeEvent(id: string) {
  return request<AnalysisResult>(`/events/${encodeURIComponent(id)}/analyze`, { method: "POST" });
}
export function getAlerts(status = "") {
  const query = status ? `?status=${encodeURIComponent(status)}` : "";
  return request<AlertRow[]>(`/alerts${query}`);
}
export function updateAlert(id: string, status: "acknowledged" | "resolved") {
  return request<AlertRow>(`/alerts/${encodeURIComponent(id)}`, { method: "PATCH", body: JSON.stringify({ status }) });
}
export function getBaseline(id: string) { return request<Baseline>(`/users/${encodeURIComponent(id)}/baseline`); }
export function getBaselineVersions(id: string) { return request<BaselineVersion[]>(`/users/${encodeURIComponent(id)}/baseline/versions`); }
export function enrollBaseline(id: string, confirmed_event_ids: string[], reason: string, reviewed_as_normal: true) {
  return request<Baseline>(`/users/${encodeURIComponent(id)}/baseline/enroll`, {
    method: "POST", body: JSON.stringify({ confirmed_event_ids, reason, reviewed_as_normal }),
  });
}
export function provisionAccount(input: { email: string; password: string; role: AnalystAccount["role"] }) {
  return request<AnalystAccount>("/auth/accounts", { method: "POST", body: JSON.stringify(input) });
}
export function getAnalystAccounts(page = 1) {
  return request<Page<DirectoryAccount>>(`/auth/accounts?page=${page}&page_size=25`);
}
export function updateAnalystAccount(id: string, input: Partial<Pick<DirectoryAccount, "role" | "status">>) {
  return request<DirectoryAccount>(`/auth/accounts/${encodeURIComponent(id)}`, { method: "PATCH", body: JSON.stringify(input) });
}
export function getAccountSessions(id: string) {
  return request<Page<AccountSession>>(`/auth/accounts/${encodeURIComponent(id)}/sessions?page=1&page_size=50`);
}
export function revokeAccountSessions(id: string) {
  return request<{ account_id: string; revoked_sessions: number }>(`/auth/accounts/${encodeURIComponent(id)}/sessions/revoke`, { method: "POST" });
}
export function getAuditEntries(page = 1) {
  return request<Page<AuditEntry>>(`/audit?page=${page}&page_size=50`);
}
