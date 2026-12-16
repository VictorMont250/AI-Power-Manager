import { DemoRunSchema, PolicyListSchema } from "@/types/simulation";
import type { DemoRun } from "@/types/simulation";
import {
  EvaluationTrajectoryBatchSchema,
} from "@/types/evaluation";
import type { EvaluationTrajectoryBatch } from "@/types/evaluation";

/**
 * Server-side only: used by the route handlers under src/app/api.
 * Set BACKEND_URL (for example http://127.0.0.1:8138) to talk to the real
 * backend. Leave it unset to use the mock data.
 */

export const BACKEND_URL = process.env.BACKEND_URL?.replace(/\/$/, "") ?? "";

/* A session is just a scenario and a seed, so the id carries both. */

export function runSessionId(
  scenario: string,
  seed: number,
  policyVersion: string,
  startDate?: string,
): string {
  return `policy-run~${encodeURIComponent(scenario)}~${encodeURIComponent(policyVersion)}~${seed}${startDate ? `~${startDate}` : ""}`;
}

export function parseRunSessionId(
  id: string,
): { scenario: string; seed: number; policyVersion: string; startDate?: string } | null {
  const policyRun =
    /^policy-run~([^~]+)~([^~]+)~(-?\d+)(?:~(\d{4}-\d{2}-\d{2}))?$/.exec(id);
  if (policyRun) {
    try {
      return {
        scenario: decodeURIComponent(policyRun[1]),
        policyVersion: decodeURIComponent(policyRun[2]),
        seed: Number(policyRun[3]),
        startDate: policyRun[4],
      };
    } catch {
      return null;
    }
  }
  const legacyRun =
    /^run_([a-z]+(?:-[a-z]+)*)_(-?\d+)(?:_(\d{4}-\d{2}-\d{2}))?$/.exec(id);
  return legacyRun
    ? {
        scenario: legacyRun[1],
        seed: Number(legacyRun[2]),
        policyVersion: "rule-baseline-mvp-001",
        startDate: legacyRun[3],
      }
    : null;
}

export async function backendScenarioIds(): Promise<string[]> {
  const response = await fetch(`${BACKEND_URL}/api/mvp/policy-demo/scenarios`, {
    cache: "no-store",
  });
  if (!response.ok) throw new Error(`backend returned ${response.status}`);
  const json = (await response.json()) as { scenarios?: { id: string }[] };
  return (json.scenarios ?? []).map((s) => s.id);
}

export async function fetchRun(
  scenario: string,
  seed: number,
  from: number,
  count: number,
  startDate?: string,
): Promise<DemoRun> {
  const response = await fetch(`${BACKEND_URL}/api/mvp/demo/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario, seed, from, count, ...(startDate ? { startDate } : {}) }),
    cache: "no-store",
  });
  if (!response.ok) {
    const text = await response.text().catch(() => "");
    throw new Error(`backend returned ${response.status} ${text}`.trim());
  }
  return DemoRunSchema.parse(await response.json());
}

export async function backendPolicies() {
  const response = await fetch(`${BACKEND_URL}/api/mvp/policy-demo/policies`, {
    cache: "no-store",
  });
  if (!response.ok) throw new Error(`backend returned ${response.status}`);
  return PolicyListSchema.parse(await response.json());
}

export async function fetchPolicyDemoRun(
  policyVersion: string,
  scenario: string,
  seed: number,
  from: number,
  count: number,
  startDate?: string,
): Promise<EvaluationTrajectoryBatch> {
  const response = await fetch(`${BACKEND_URL}/api/mvp/policy-demo/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      policyVersion,
      scenario,
      seed,
      from,
      count,
      ...(startDate ? { startDate } : {}),
    }),
    cache: "no-store",
  });
  if (!response.ok) {
    const text = await response.text().catch(() => "");
    throw new Error(`backend returned ${response.status} ${text}`.trim());
  }
  return EvaluationTrajectoryBatchSchema.parse(await response.json());
}
