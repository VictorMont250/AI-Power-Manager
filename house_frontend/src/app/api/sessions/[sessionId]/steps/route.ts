import { NextResponse } from "next/server";
import type { EvaluationReplayStep } from "@/types/evaluation";
import type { StepResult, StepsBatch } from "@/types/simulation";
import { getMockRun, parseMockSessionId } from "@/lib/mock_session";
import {
  BACKEND_URL,
  fetchPolicyDemoRun,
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
 * The backend says how long the run is (totalSteps) and when it is done.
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
  let totalSteps: number;
  let done: boolean;
  let dataNotice: string;

  const run = parseRunSessionId(sessionId);
  const mock = parseMockSessionId(sessionId);
  if (run && BACKEND_URL) {
    try {
      if (run.policyVersion !== "rule-baseline-mvp-001") {
        const result = await fetchPolicyDemoRun(
          run.policyVersion,
          run.scenario,
          run.seed,
          from,
          count,
          run.startDate,
        );
        const policySteps: EvaluationReplayStep[] = result.steps;
        return NextResponse.json({
          sessionId,
          fromStep: result.fromStep,
          steps: policySteps,
          nextStep: result.nextStep,
          done: result.done,
          totalSteps: result.totalSteps,
          dataNotice: result.dataNotice,
        });
      }
      const result = await fetchRun(run.scenario, run.seed, from, count, run.startDate);
      totalSteps = result.totalSteps;
      // The backend does not stop at the end of the run, so drop anything past it.
      steps = result.steps.filter((step) => step.step < totalSteps);
      done = result.done;
      dataNotice = result.dataNotice;
    } catch (error) {
      return NextResponse.json(
        { error: `backend error: ${(error as Error).message}` },
        { status: 502 },
      );
    }
  } else if (mock) {
    const all = getMockRun(mock.seed, mock.scenario);
    totalSteps = all.length;
    steps = all.slice(from, from + count);
    done = from + steps.length >= totalSteps;
    dataNotice = "Mock data: made up by the frontend so the screens can be built. Not from the backend.";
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
    done,
    totalSteps,
    dataNotice,
  };
  return NextResponse.json(batch);
}
