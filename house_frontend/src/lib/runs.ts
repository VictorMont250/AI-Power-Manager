import { BACKEND_URL } from "@/lib/backend";
import { mockRuns } from "@/lib/mock_data";
import { fetchBackendRuns } from "@/lib/mlflow";
import type { Run } from "@/types/run";

/**
 * Server only: the run list for the pages. With BACKEND_URL set the runs come from
 * the backend (MLflow); without it they are the mock runs. Newest first either way.
 */
export async function listRuns(): Promise<Run[]> {
  const runs = BACKEND_URL ? await fetchBackendRuns() : mockRuns;
  return [...runs].sort((a, b) => b.createdAt.localeCompare(a.createdAt));
}

export async function findRun(id: string): Promise<Run | undefined> {
  return (await listRuns()).find((run) => run.id === id);
}
