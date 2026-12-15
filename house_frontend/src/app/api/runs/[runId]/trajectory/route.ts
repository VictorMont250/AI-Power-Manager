import { NextResponse } from "next/server";
import { BACKEND_URL } from "@/lib/backend";
import { fetchBackendTrajectory } from "@/lib/mlflow";

const MAX_COUNT = 168;
type Context = { params: Promise<{ runId: string }> };

export async function GET(request: Request, { params }: Context) {
  const { runId } = await params;
  const search = new URL(request.url).searchParams;
  const fromStep = Number(search.get("from") ?? 0);
  const count = Number(search.get("count") ?? 24);

  if (!Number.isInteger(fromStep) || fromStep < 0) {
    return NextResponse.json(
      { error: "'from' must be a non-negative integer" },
      { status: 400 },
    );
  }
  if (!Number.isInteger(count) || count < 1 || count > MAX_COUNT) {
    return NextResponse.json(
      { error: `'count' must be an integer from 1 to ${MAX_COUNT}` },
      { status: 400 },
    );
  }
  if (!BACKEND_URL) {
    return NextResponse.json(
      { error: "evaluation trajectory replay is unavailable in mock mode" },
      { status: 404 },
    );
  }

  try {
    const trajectory = await fetchBackendTrajectory(runId, fromStep, count);
    if (!trajectory) {
      return NextResponse.json(
        { error: `no evaluation trajectory for run '${runId}'` },
        { status: 404 },
      );
    }
    return NextResponse.json(trajectory);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return NextResponse.json({ error: message }, { status: 502 });
  }
}
