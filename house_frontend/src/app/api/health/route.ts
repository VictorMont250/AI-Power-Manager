import { NextResponse } from "next/server";
import { BACKEND_URL } from "@/lib/backend";
import type { Health } from "@/types/simulation";

/** GET /api/health: is the app on mock data, and does the backend answer? */
export async function GET() {
  if (!BACKEND_URL) return NextResponse.json({ mode: "mock", ok: true } satisfies Health);
  try {
    const response = await fetch(`${BACKEND_URL}/health`, {
      cache: "no-store",
      signal: AbortSignal.timeout(3000),
    });
    return NextResponse.json({ mode: "backend", ok: response.ok } satisfies Health);
  } catch {
    return NextResponse.json({ mode: "backend", ok: false } satisfies Health);
  }
}
