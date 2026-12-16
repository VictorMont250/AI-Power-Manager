import { BACKEND_URL } from "@/lib/backend";
import { RunMetricsSchema } from "@/types/metrics";
import type { RunMetrics } from "@/types/metrics";
import type { Run, RunStatus, RunStopReason, RunType } from "@/types/run";

/**
 * Server only. Turns the backend's MLflow runs (GET /api/mvp/runs) into the Run and
 * RunMetrics shapes the pages use. The mapping lives here so a change on the MLflow
 * side touches this one file.
 */

type BackendRun = {
  runId: string;
  name: string | null;
  status: string; // MLflow: SCHEDULED, RUNNING, FINISHED, FAILED, KILLED
  startTime: string | null;
  endTime: string | null;
  tags: Record<string, string>;
  params: Record<string, string>;
  metrics: Record<string, number>; // latest value of each metric
};

type BackendHistory = Record<string, { step: number; value: number; timestamp: string | null }[]>;
type BackendTrajectoryResult =
  | { found: true; trajectory: unknown }
  | { found: false; error: string };

const STATUS: Record<string, RunStatus> = {
  SCHEDULED: "pending",
  RUNNING: "running",
  FINISHED: "completed",
  FAILED: "failed",
  KILLED: "cancelled",
};

function runTypeOf(run: BackendRun): RunType {
  const tag = run.tags.runType?.toLowerCase();
  if (tag === "evaluation" || tag === "training") return tag;
  // Older runs have no runType tag. Evaluation runs are named "evaluation-...".
  return run.name?.startsWith("evaluation") ? "evaluation" : "training";
}

export function toRun(b: BackendRun): Run {
  const runType = runTypeOf(b);
  const seed = Number(b.tags.seed ?? b.params["ppo.seed"] ?? 0);
  return {
    id: b.runId,
    name: b.name ?? undefined,
    runType,
    status: STATUS[b.status] ?? (b.status.toLowerCase() as RunStatus),
    seed: Number.isFinite(seed) ? seed : 0,
    createdAt: b.startTime ?? new Date(0).toISOString(),
    startedAt: b.startTime ?? undefined,
    completedAt: b.endTime ?? undefined,
    // Evaluation runs tag the policy. Training runs use the corresponding release name.
    policyVersion: b.tags.policyVersion ?? b.name ?? undefined,
    scenarioId: b.tags.scenario,
    stopReason: b.tags.stopReason as RunStopReason | undefined,
    metrics: runType === "evaluation" ? b.metrics : undefined,
  };
}

async function get<T>(path: string): Promise<{ status: number; json: T }> {
  const url = `${BACKEND_URL}${path}`;
  let response: Response;
  try {
    response = await fetch(url, { cache: "no-store" });
  } catch (error) {
    throw new Error(
      `Could not reach the Backend at ${BACKEND_URL || "(BACKEND_URL is unset)"}. ` +
        "Start the Backend: dev task and confirm it reports that it is serving.",
      { cause: error },
    );
  }
  return { status: response.status, json: (await response.json()) as T };
}

export async function fetchBackendRuns(): Promise<Run[]> {
  const { status, json } = await get<{
    runs?: BackendRun[];
    source?: { available?: boolean; path?: string };
  }>("/api/mvp/runs");
  if (status !== 200) throw new Error(`backend returned ${status} for the run list`);
  // The backend answers with an empty list when it cannot find the database. Say so, instead of
  // showing a dashboard that looks like nothing has ever run.
  if (json.source?.available === false) {
    throw new Error(
      `The backend cannot find the MLflow database at ${json.source.path}. ` +
        "Start the backend with MLFLOW_DB_PATH set to the full path of mlflow.db.",
    );
  }
  return (json.runs ?? []).map(toRun);
}

/** Metrics for one run, or null when the run is unknown or is not a training run. */
export async function fetchBackendMetrics(runId: string): Promise<RunMetrics | null> {
  // The backend averages long histories down to 300 points; the raw per-step data is about 100 MB.
  const { status, json } = await get<{ run: BackendRun; history: BackendHistory }>(
    `/api/mvp/runs?runId=${encodeURIComponent(runId)}&maxPoints=300`,
  );
  if (status === 404) return null;
  if (status !== 200) throw new Error(`backend returned ${status} for run ${runId}`);
  if (runTypeOf(json.run) !== "training") return null;

  const metrics: RunMetrics["metrics"] = {};
  let lastStep = 0;
  for (const [key, points] of Object.entries(json.history)) {
    metrics[key] = points.map((p) => ({
      key,
      step: p.step,
      value: p.value,
      timestamp: p.timestamp ? Date.parse(p.timestamp) : 0,
    }));
    for (const p of points) lastStep = Math.max(lastStep, p.step);
  }
  const target = Number(json.run.params["ppo.total_timesteps"]) || lastStep || 1;
  return RunMetricsSchema.parse({
    runId,
    targetSteps: target,
    metrics,
    params: json.run.params,
  });
}

export async function fetchBackendTrajectory(
  runId: string,
  fromStep: number,
  count: number,
): Promise<BackendTrajectoryResult> {
  const query = new URLSearchParams({
    runId,
    from: String(fromStep),
    count: String(count),
  });
  const { status, json } = await get<unknown>(
    `/api/mvp/runs/trajectory?${query.toString()}`,
  );
  if (status === 404) {
    const detail =
      typeof json === "object" &&
      json !== null &&
      "error" in json &&
      typeof json.error === "string"
        ? json.error
        : `no evaluation trajectory for run '${runId}'`;
    return { found: false, error: detail };
  }
  if (status !== 200) {
    throw new Error(`backend returned ${status} for trajectory ${runId}`);
  }
  return { found: true, trajectory: json };
}
