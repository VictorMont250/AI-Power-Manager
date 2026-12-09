import { DemoRunSchema } from "@/types/simulation";
import type { DemoRun } from "@/types/simulation";

/**
 * Server-side only: used by the route handlers under src/app/api.
 * Set BACKEND_URL (for example http://localhost:8138) to talk to the real
 * backend. Leave it unset to use the mock data.
 */

export const BACKEND_URL = process.env.BACKEND_URL?.replace(/\/$/, "") ?? "";
export const RUN_STEPS = 168; // seven days, one step per hour

/* A session is just a scenario and a seed, so the id carries both. */

export function runSessionId(scenario: string, seed: number): string {
  return `run_${scenario}_${seed}`;
}

export function parseRunSessionId(
  id: string,
): { scenario: string; seed: number } | null {
  const match = /^run_([a-z]+(?:-[a-z]+)*)_(-?\d+)$/.exec(id);
  return match ? { scenario: match[1], seed: Number(match[2]) } : null;
}

export async function backendScenarioIds(): Promise<string[]> {
  const response = await fetch(`${BACKEND_URL}/api/mvp/scenarios`, {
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
): Promise<DemoRun> {
  const response = await fetch(`${BACKEND_URL}/api/mvp/demo/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario, seed, from, count }),
    cache: "no-store",
  });
  if (!response.ok) {
    const text = await response.text().catch(() => "");
    throw new Error(`backend returned ${response.status} ${text}`.trim());
  }
  return DemoRunSchema.parse(await response.json());
}
