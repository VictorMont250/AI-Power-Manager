import { NextResponse } from "next/server";
import { BACKEND_URL } from "@/lib/backend";
import { mockRuns } from "@/lib/mock_data";
import { getMockMetrics } from "@/lib/mock_metrics";
import { fetchBackendMetrics } from "@/lib/mlflow";
import type { RunMetrics } from "@/types/metrics";

type Context = { params: Promise<{ runId: string }> };

/**
 * GET /api/runs/{runId}/metrics: training curves for one run.
 * With BACKEND_URL set this asks the backend (which reads MLflow); otherwise it is mock data.
 */
export async function GET(_request: Request, { params }: Context) {
  const { runId } = await params;

  if (BACKEND_URL) {
    try {
      const metrics = await fetchBackendMetrics(runId);
      if (!metrics) {
        return NextResponse.json(
          { error: `no training metrics for run '${runId}'` },
          { status: 404 },
        );
      }
      return NextResponse.json(metrics);
    } catch (e) {
      return NextResponse.json({ error: (e as Error).message }, { status: 502 });
    }
  }

  const run = mockRuns.find((item) => item.id === runId);
  if (!run) {
    return NextResponse.json({ error: `unknown run '${runId}'` }, { status: 404 });
  }
  if (run.runType !== "training") {
    return NextResponse.json(
      { error: "only training runs have training metrics" },
      { status: 404 },
    );
  }
  const metrics: RunMetrics = getMockMetrics(run);
  return NextResponse.json(metrics);
}
