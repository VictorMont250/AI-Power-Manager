import { NextResponse } from "next/server";
import { CreateSessionRequestSchema } from "@/types/simulation";
import type { Session } from "@/types/simulation";
import {
  MOCK_TOTAL_STEPS,
  isMockScenario,
  mockSessionId,
} from "@/lib/mock_session";
import {
  BACKEND_URL,
  RUN_STEPS,
  backendScenarioIds,
  runSessionId,
} from "@/lib/backend";

/**
 * POST /api/sessions creates a session. The backend keeps no session, so
 * this only checks the scenario and returns an id that carries scenario and seed.
 * With BACKEND_URL set it checks against the real backend, otherwise the mock.
 */
export async function POST(request: Request) {
  const body = await request.json().catch(() => null);
  const parsed = CreateSessionRequestSchema.safeParse(body);
  if (!parsed.success) {
    return NextResponse.json(
      { error: "invalid request", details: parsed.error.issues },
      { status: 400 },
    );
  }
  const { policyVersion, scenarioId, seed } = parsed.data;

  let sessionId: string;
  let totalSteps: number;
  if (BACKEND_URL) {
    try {
      if (!(await backendScenarioIds()).includes(scenarioId)) {
        return NextResponse.json(
          { error: `unknown scenario '${scenarioId}'` },
          { status: 400 },
        );
      }
    } catch (error) {
      return NextResponse.json(
        { error: `backend unreachable: ${(error as Error).message}` },
        { status: 502 },
      );
    }
    sessionId = runSessionId(scenarioId, seed);
    totalSteps = RUN_STEPS;
  } else {
    if (!isMockScenario(scenarioId)) {
      return NextResponse.json(
        { error: `unknown scenario '${scenarioId}'` },
        { status: 400 },
      );
    }
    sessionId = mockSessionId(seed, scenarioId);
    totalSteps = MOCK_TOTAL_STEPS;
  }

  const session: Session = {
    sessionId,
    status: "active",
    policyVersion,
    scenarioId,
    seed,
    totalSteps,
  };
  return NextResponse.json(session, { status: 201 });
}
