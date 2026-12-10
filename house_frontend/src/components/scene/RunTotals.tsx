"use client";

import { useMemo } from "react";
import { usePlayback } from "@/state/playback";
import type { StepResult } from "@/types/simulation";

/** Adds up the numbers the backend reported for each step. No simulation here. */
function sumSteps(steps: StepResult[]) {
  let lighting = 0;
  let heating = 0;
  let cooling = 0;
  let total = 0;
  let cost = 0;
  let comfortSum = 0;
  let comfortCount = 0;
  let rejected = 0;
  for (const { outcome, validation } of steps) {
    lighting += outcome.energy.lightingKwh;
    heating += outcome.energy.heatingKwh;
    cooling += outcome.energy.coolingKwh;
    total += outcome.totalKwh;
    cost += outcome.costIncrementCad;
    for (const score of Object.values(outcome.comfort)) {
      if (score !== null) {
        comfortSum += score;
        comfortCount += 1;
      }
    }
    if (validation.status === "rejected") rejected += 1;
  }
  return {
    lighting,
    heating,
    cooling,
    base: total - lighting - heating - cooling, // always-on load, in the total but not in the three buckets
    total,
    cost,
    comfort: comfortCount ? comfortSum / comfortCount : null,
    rejected,
  };
}

/** Totals for the hours loaded so far. */
export default function RunTotals() {
  const steps = usePlayback((s) => s.steps);
  const session = usePlayback((s) => s.session);
  const t = useMemo(() => sumSteps(steps), [steps]);
  if (steps.length === 0) return null;

  const of = session?.totalSteps ? ` of ${session.totalSteps}` : "";
  return (
    <div className="flex flex-col gap-1 p-3 text-sm">
      <h3 className="text-xs font-semibold uppercase tracking-wide text-gray-500">
        Run totals ({steps.length}
        {of} hours loaded)
      </h3>
      <p>
        <b>${t.cost.toFixed(2)}</b> energy cost · <b>{t.total.toFixed(1)} kWh</b> ·{" "}
        average comfort <b>{t.comfort === null ? "n/a" : t.comfort.toFixed(0)}</b>
        {t.rejected > 0 && <span className="text-red-600"> · {t.rejected} rejected steps</span>}
      </p>
      <p className="text-gray-600">
        Heating {t.heating.toFixed(1)} · cooling {t.cooling.toFixed(1)} · lighting{" "}
        {t.lighting.toFixed(1)} · always-on {t.base.toFixed(1)} kWh. The fixed monthly charge is not included.
      </p>
    </div>
  );
}
