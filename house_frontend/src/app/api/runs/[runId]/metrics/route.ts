import { NextResponse } from "next/server";
import { mockRuns } from "@/lib/mock_data";
import { getMockMetrics } from "@/lib/mock_metrics";
import type { RunMetrics } from "@/types/metrics";

type Context = { params: Promise<{ runId: string }> };

/**
 * GET /api/runs/{runId}/metrics: training curves for one run.
 * MOCK for now. Later this asks the backend, which reads MLflow.
 */
export async function GET(_request: Request, { params }: Context) {
  const { runId } = await params;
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
