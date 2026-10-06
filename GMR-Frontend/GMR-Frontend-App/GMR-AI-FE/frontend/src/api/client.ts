export interface FilterRequest {
  business_group: string;
  business_sector_name: string;
  unit_name: string;
  customer_name: string;
  project_name: string;
  cpc: string;
  ccn: string;
}

export interface AIQueryRequest {
  question: string;
  filters: FilterRequest;
  page: number;
  page_size: number;
  session_id?: string;
  /** True when this question was submitted via a suggested follow-up/chart
   * drilldown click rather than typed directly -- persisted on the stored
   * message so the "show full detail" view survives a page refresh. */
  via_followup?: boolean;
}

export interface AIKPI {
  label: string;
  value: number;
  formatted_value: string;
  description?: string;
  unit?: string;
}

export interface AIChartSpec {
  id: string;
  title: string;
  type: "bar" | "horizontal_bar" | "pie" | "donut" | "stacked_bar" | "line" | "heatmap";
  x: string[];
  y: number[];
  series?: { name: string; data: number[] }[];
  unit?: string;
  description?: string;
}

export interface AITableSpec {
  id: string;
  title: string;
  columns: string[];
  rows: Record<string, unknown>[];
  page: number;
  page_size: number;
  total_rows: number;
  has_next: boolean;
  has_previous?: boolean;
}

export interface AIQueryResponse {
  question: string;
  interpreted_query?: string;
  interpreted_intent: string;
  intents?: string[];
  entities?: Record<string, string | null>;
  summary: string;
  kpis: AIKPI[];
  charts: AIChartSpec[];
  tables: AITableSpec[];
  insights: string[];
  warnings: string[];
  suggested_followups: string[];
  text_summary?: string;
  display_mode?: "summary_first" | "full";
  spelling_corrections?: { original: string; corrected: string }[];
  session_id?: string;
  debug?: {
    planner_used: "gemini" | "fallback";
    tools_called: string[];
    /** Short ID shared by every backend log line for this request -- grep the
     * server log for it to see the full server-side trace. */
    trace_id?: string;
    /** One entry per pipeline stage (route/plan/execute/verify/shape/narrate),
     * each with its own timing in ms and a few key facts about what that
     * stage decided. Printed as a table in the browser console. */
    trace?: Array<Record<string, unknown>>;
  };
}

export interface SessionMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string;
  response?: AIQueryResponse;
  /** Persisted flag (assistant messages only): was this answer triggered by
   * a suggested follow-up / chart drilldown click? Used to decide whether
   * to render in full detail, in a way that survives a page refresh. */
  via_followup?: boolean;
}

/** One entry from GET /api/datasets -- every table ingested from the
 * server's data/ folder at startup that the AI-query auto-router can
 * currently pick between. There is no upload flow any more; this list is
 * fixed by whatever the backend has loaded. */
export interface DatasetSummary {
  dataset_id: string;
  display_name: string;
  domain: string;
  row_count: number;
  loaded_at: string;
  is_default: boolean;
}

export interface SessionSummary {
  session_id: string;
  session_name: string;
  created_at: string;
  updated_at: string;
  message_count: number;
  last_question: string;
}

export interface SessionDetail {
  session_id: string;
  session_name: string;
  created_at: string;
  updated_at: string;
  messages: SessionMessage[];
  last_question?: string;
}

export const FilterRequest = {};


const API_BASE = import.meta.env.VITE_API_BASE ?? "";

/** Logs every request/response with timing. Uses console.groupCollapsed so the
 * normal console stays readable, but the full request/response body is one
 * click away when debugging -- this is the "each step" logging on the
 * frontend side, mirroring the backend's per-request trace. */
function logRequest(method: string, endpoint: string, body?: unknown) {
  console.log(`%c[api] -> ${method} ${endpoint}`, "color:#7a7a7a", body ?? "");
}

function logResponse(method: string, endpoint: string, ms: number, ok: boolean, data: unknown) {
  const style = ok ? "color:#2e7d32" : "color:#c62828";
  console.groupCollapsed(`%c[api] <- ${method} ${endpoint} (${ms.toFixed(0)}ms)`, style);
  console.log(data);
  console.groupEnd();
}

/** For /api/ai-query specifically: the backend attaches debug.trace, one entry
 * per pipeline stage (route/plan/execute/verify/shape/narrate) with its own
 * timing. Printed as a table so the whole journey from question to response
 * is visible in the browser console without touching the server logs. */
function logQueryTrace(question: string, data: AIQueryResponse) {
  const trace = data.debug?.trace as Array<Record<string, unknown>> | undefined;
  console.groupCollapsed(
    `%c[query] "${question}" -> ${data.debug?.tools_called?.[0] ?? "?"}`,
    "color:#1565c0; font-weight:bold"
  );
  if (trace && trace.length) {
    console.table(trace);
  }
  console.log("summary:", data.summary);
  console.log(
    `blocks: kpi=${data.kpis.length} chart=${data.charts.length} table=${data.tables.length}`
  );
  if (data.warnings?.length) console.warn("warnings:", data.warnings);
  console.groupEnd();
}

async function postJSON(endpoint: string, body: any) {
  logRequest("POST", endpoint, body);
  const t0 = performance.now();
  const response = await fetch(`${API_BASE}${endpoint}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });

  if (!response.ok) {
    logResponse("POST", endpoint, performance.now() - t0, false, response.statusText);
    throw new Error(`API error: ${response.statusText}`);
  }

  const data = await response.json();
  logResponse("POST", endpoint, performance.now() - t0, true, data);
  if (endpoint === "/api/ai-query") {
    logQueryTrace(body?.question ?? "", data as AIQueryResponse);
  }
  return data;
}

async function patchJSON(endpoint: string, body: any) {
  logRequest("PATCH", endpoint, body);
  const t0 = performance.now();
  const response = await fetch(`${API_BASE}${endpoint}`, {
    method: "PATCH",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    logResponse("PATCH", endpoint, performance.now() - t0, false, response.statusText);
    throw new Error(`API error: ${response.statusText}`);
  }
  const data = await response.json();
  logResponse("PATCH", endpoint, performance.now() - t0, true, data);
  return data;
}

async function deleteJSON(endpoint: string) {
  logRequest("DELETE", endpoint);
  const t0 = performance.now();
  const response = await fetch(`${API_BASE}${endpoint}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    logResponse("DELETE", endpoint, performance.now() - t0, false, response.statusText);
    throw new Error(`API error: ${response.statusText}`);
  }
  const data = await response.json();
  logResponse("DELETE", endpoint, performance.now() - t0, true, data);
  return data;
}

async function getJSON(endpoint: string) {
  logRequest("GET", endpoint);
  const t0 = performance.now();
  const response = await fetch(`${API_BASE}${endpoint}`);
  if (!response.ok) {
    logResponse("GET", endpoint, performance.now() - t0, false, response.statusText);
    throw new Error(`API error: ${response.statusText}`);
  }
  const data = await response.json();
  logResponse("GET", endpoint, performance.now() - t0, true, data);
  return data;
}

export const apiClient = {
  aiQuery: async (payload: AIQueryRequest): Promise<AIQueryResponse> => {
    return postJSON("/api/ai-query", payload);
  },

  tablePage: async (payload: { question: string; table_id: string; filters: FilterRequest; page: number; page_size: number; }): Promise<AITableSpec> => {
    return postJSON("/api/table-page", payload);
  },

  listSessions: async (): Promise<SessionSummary[]> => {
    return getJSON("/api/sessions");
  },

  createSession: async (session_name: string = "New Session"): Promise<SessionDetail> => {
    return postJSON("/api/sessions", { session_name });
  },

  getSession: async (session_id: string): Promise<SessionDetail> => {
    return getJSON(`/api/sessions/${encodeURIComponent(session_id)}`);
  },

  renameSession: async (session_id: string, session_name: string): Promise<SessionDetail> => {
    return patchJSON(`/api/sessions/${encodeURIComponent(session_id)}`, { session_name });
  },

  deleteSession: async (session_id: string): Promise<{ deleted: boolean; session_id: string }> => {
    return deleteJSON(`/api/sessions/${encodeURIComponent(session_id)}`);
  },

  listDatasets: async (): Promise<{ datasets: DatasetSummary[] }> => {
    return getJSON("/api/datasets");
  },

  // Summary "Play" button: sends the summary text, gets back a playable
  // audio clip (Groq PlayAI TTS) as a blob.
  textToSpeech: async (text: string): Promise<Blob> => {
    const response = await fetch(`${API_BASE}/api/text-to-speech`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!response.ok) {
      const detail = await response.json().catch(() => null);
      throw new Error(detail?.detail || `API error: ${response.statusText}`);
    }
    return response.blob();
  },
};
