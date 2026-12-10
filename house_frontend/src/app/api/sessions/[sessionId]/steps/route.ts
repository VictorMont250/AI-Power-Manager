import { NextResponse } from "next/server";
import type { StepResult, StepsBatch } from "@/types/simulation";
import { getMockRun, parseMockSessionId } from "@/lib/mock_session";
import {
  BACKEND_URL,
  RUN_STEPS,
  fetchRun,
  parseRunSessionId,
} from "@/lib/backend";

const MAX_COUNT = 168;

type Context = { params: Promise<{ sessionId: string }> };

/**
 * GET /api/sessions/{id}/steps?from=0&count=24
 * Returns a batch of steps starting at step `from`. Asking by step number
 * means a retry returns the same steps.
 * Keep `from` a multiple of 24: the backend replays one day at a time.
 */
export async function GET(request: Request, { params }: Context) {
  const { sessionId } = await params;

  const search = new URL(request.url).searchParams;
  const from = Number(search.get("from") ?? 0);
  const count = Number(search.get("count") ?? 24);
  if (!Number.isInteger(from) || from < 0) {
    return NextResponse.json({ error: "'from' must be an integer 0 or more" }, { status: 400 });
  }
  if (!Number.isInteger(count) || count < 1 || count > MAX_COUNT) {
    return NextResponse.json(
      { error: `'count' must be an integer from 1 to ${MAX_COUNT}` },
      { status: 400 },
    );
  }

  let steps: StepResult[];
  let total: number;

  const run = parseRunSessionId(sessionId);
  const mock = parseMockSessionId(sessionId);
  if (run && BACKEND_URL) {
    total = RUN_STEPS;
    const wanted = Math.min(count, total - from);
    if (wanted <= 0) {
      steps = [];
    } else {
      try {
        steps = (await fetchRun(run.scenario, run.seed, from, wanted)).steps;
      } catch (error) {
        return NextResponse.json(
          { error: `backend error: ${(error as Error).message}` },
          { status: 502 },
        );
      }
    }
  } else if (mock) {
    const all = getMockRun(mock.seed, mock.scenario);
    total = all.length;
    steps = all.slice(from, from + count);
  } else {
    return NextResponse.json(
      { error: `unknown session '${sessionId}'` },
      { status: 404 },
    );
  }

  const nextStep = from + steps.length;
  const batch: StepsBatch = {
    sessionId,
    fromStep: from,
    steps,
    nextStep,
    done: nextStep >= total,
  };
  return NextResponse.json(batch);
}
