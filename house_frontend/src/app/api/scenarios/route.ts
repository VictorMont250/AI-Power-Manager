import { NextResponse } from "next/server";
import type { ScenarioList } from "@/types/simulation";
import { BACKEND_URL } from "@/lib/backend";

// Used when BACKEND_URL is not set. Same ids as lib/mock_session.ts.
const MOCK: ScenarioList = {
  scenarios: [
    { id: "winter-week", name: "Winter week", description: "Weekday routine, weekend at home" },
    { id: "away-week", name: "Away week", description: "Nobody home all week" },
  ],
};

/** GET /api/scenarios: the scenarios the demo can run. */
export async function GET() {
  if (!BACKEND_URL) return NextResponse.json(MOCK);
  try {
    const response = await fetch(
      `${BACKEND_URL}/api/mvp/policy-demo/scenarios`,
      { cache: "no-store" },
    );
    if (!response.ok) throw new Error(`backend returned ${response.status}`);
    const json = (await response.json()) as { scenarios: ScenarioList["scenarios"] };
    return NextResponse.json({ scenarios: json.scenarios } satisfies ScenarioList);
  } catch (error) {
    return NextResponse.json(
      { error: `backend error: ${(error as Error).message}` },
      { status: 502 },
    );
  }
}
