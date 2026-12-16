import type { ZodType } from "zod";
import { RunMetricsSchema } from "@/types/metrics";
import type { RunMetrics } from "@/types/metrics";
import { EvaluationTrajectoryBatchSchema } from "@/types/evaluation";
import type { EvaluationTrajectoryBatch } from "@/types/evaluation";
import { EvaluationStepsBatchSchema } from "@/types/evaluation";
import type { EvaluationStepsBatch } from "@/types/evaluation";
import { mockRuns } from "@/lib/mock_data";
import type { Run } from "@/types/run";
import {
  HealthSchema,
  PolicyListSchema,
  ScenarioListSchema,
  SessionSchema,
  StepsBatchSchema,
} from "@/types/simulation";
import type {
  CreateSessionRequest,
  Health,
  PolicyList,
  ScenarioList,
  Session,
  StepsBatch,
} from "@/types/simulation";

/**
 * Typed browser-side API helpers. Components use these functions instead of
 * issuing transport requests directly; server route handlers proxy backend
 * calls through src/lib/backend.ts.
 */

/* ---------- runs (still mock data; swap the bodies when the backend exists) ---------- */

export async function getRuns(): Promise<Run[]> {
  return mockRuns;
}

export async function getRun(id: string): Promise<Run | undefined> {
  return mockRuns.find((run) => run.id === id);
}

/* ---------- sessions (call these from the browser) ---------- */

const API_BASE = "/api";

async function request<T>(
  path: string,
  schema: ZodType<T>,
  init?: RequestInit,
): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  const json: unknown = await response.json();
  if (!response.ok) {
    const detail =
      typeof json === "object" &&
      json !== null &&
      "error" in json &&
      typeof json.error === "string"
        ? json.error
        : `Request to ${path} failed with status ${response.status}`;
    throw new Error(detail);
  }
  const parsed = schema.safeParse(json);
  if (!parsed.success) {
    const issue = parsed.error.issues[0];
    const where = issue ? issue.path.map(String).join(".") : "";
    throw new Error(
      `Unexpected response from ${path}: ${issue?.message ?? "invalid"}${where ? ` at ${where}` : ""}`,
    );
  }
  return parsed.data;
}

export function createSession(req: CreateSessionRequest): Promise<Session> {
  return request("/sessions", SessionSchema, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
}

export function getSteps(
  sessionId: string,
  fromStep: number,
  count: number,
): Promise<StepsBatch> {
  const id = encodeURIComponent(sessionId);
  return request(
    `/sessions/${id}/steps?from=${fromStep}&count=${count}`,
    StepsBatchSchema,
  );
}

export function getPolicySteps(
  sessionId: string,
  fromStep: number,
  count: number,
): Promise<EvaluationStepsBatch> {
  const id = encodeURIComponent(sessionId);
  return request(
    `/sessions/${id}/steps?from=${fromStep}&count=${count}`,
    EvaluationStepsBatchSchema,
  );
}

export function getScenarios(): Promise<ScenarioList> {
  return request("/scenarios", ScenarioListSchema);
}

export function getPolicies(): Promise<PolicyList> {
  return request("/policies", PolicyListSchema);
}

export function getRunMetrics(runId: string): Promise<RunMetrics> {
  return request(`/runs/${encodeURIComponent(runId)}/metrics`, RunMetricsSchema);
}

export function getRunTrajectory(
  runId: string,
  fromStep: number,
  count: number,
): Promise<EvaluationTrajectoryBatch> {
  const query = new URLSearchParams({
    from: String(fromStep),
    count: String(count),
  });
  return request(
    `/runs/${encodeURIComponent(runId)}/trajectory?${query.toString()}`,
    EvaluationTrajectoryBatchSchema,
  );
}

export function getHealth(): Promise<Health> {
  return request("/health", HealthSchema);
}
