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
  backendPolicies,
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
  const { policyVersion, scenarioId, seed, startDate } = parsed.data;

  let sessionId: string;
  let totalSteps: number | undefined; // the backend reports the real length with the first batch
  if (BACKEND_URL) {
    try {
      const [scenarioIds, policyList] = await Promise.all([
        backendScenarioIds(),
        backendPolicies(),
      ]);
      if (!scenarioIds.includes(scenarioId)) {
        return NextResponse.json(
          { error: `unknown scenario '${scenarioId}'` },
          { status: 400 },
        );
      }
      const policy = policyList.policies.find(
        (item) => item.policyVersion === policyVersion,
      );
      if (!policy) {
        return NextResponse.json(
          { error: `unknown policy '${policyVersion}'` },
          { status: 400 },
        );
      }
      if (policy.available === false) {
        return NextResponse.json(
          { error: policy.unavailableReason ?? "selected policy is unavailable" },
          { status: 503 },
        );
      }
    } catch (error) {
      return NextResponse.json(
        { error: `backend unreachable: ${(error as Error).message}` },
        { status: 502 },
      );
    }
    sessionId = runSessionId(scenarioId, seed, policyVersion, startDate);
  } else {
    if (!isMockScenario(scenarioId)) {
      return NextResponse.json(
        { error: `unknown scenario '${scenarioId}'` },
        { status: 400 },
      );
    }
    if (policyVersion !== "rule-baseline-mvp-001") {
      return NextResponse.json(
        {
          error:
            "Trained policy playback requires BACKEND_URL and an available backend checkpoint.",
        },
        { status: 503 },
      );
    }
    // The mock has one fixed calendar, so startDate is ignored here.
    sessionId = mockSessionId(seed, scenarioId);
    totalSteps = MOCK_TOTAL_STEPS;
  }

  const session: Session = {
    sessionId,
    status: "active",
    policyVersion,
    scenarioId,
    seed,
    startDate,
    totalSteps,
  };
  return NextResponse.json(session, { status: 201 });
}
