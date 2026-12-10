import { NextResponse } from "next/server";
import type { PolicyList } from "@/types/simulation";
import { BACKEND_URL, backendPolicies } from "@/lib/backend";

// Used when BACKEND_URL is not set.
const MOCK: PolicyList = {
  policies: [
    {
      policyVersion: "rule-baseline-mvp-001",
      label: "Rule-based baseline (mock)",
      description: "Stand-in policy for the mock data.",
    },
  ],
};

/** GET /api/policies: the policies a run can use. */
export async function GET() {
  if (!BACKEND_URL) return NextResponse.json(MOCK);
  try {
    return NextResponse.json(await backendPolicies());
  } catch (error) {
    return NextResponse.json(
      { error: `backend error: ${(error as Error).message}` },
      { status: 502 },
    );
  }
}
