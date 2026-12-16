"use client";

import { useMemo } from "react";
import {
  isEvaluationReplayStep,
  usePlayback,
} from "@/state/playback";
import type { EvaluationReplayStep } from "@/types/evaluation";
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
    base: Math.max(0, total - lighting - heating - cooling), // always-on load, in the total but not in the three buckets
    total,
    cost,
    comfort: comfortCount ? comfortSum / comfortCount : null,
    rejected,
  };
}

function sumEvaluationSteps(steps: EvaluationReplayStep[]) {
  const sumAvailable = (key: "energyKwh" | "energyCostCad") => {
    let total = 0;
    for (const step of steps) {
      const value = step.outcome[key];
      if (value === null) return null;
      total += value;
    }
    return total;
  };
  return {
    energy: sumAvailable("energyKwh"),
    cost: sumAvailable("energyCostCad"),
    reward: steps.reduce((total, step) => total + step.outcome.reward, 0),
  };
}

/** Totals for the steps loaded so far, as one divided strip. */
export default function RunTotals() {
  const steps = usePlayback((s) => s.steps);
  const session = usePlayback((s) => s.session);
  const evaluation = steps.length > 0 && isEvaluationReplayStep(steps[0]);
  const evaluationTotals = useMemo(
    () => sumEvaluationSteps(steps.filter(isEvaluationReplayStep)),
    [steps],
  );
  const demoTotals = useMemo(
    () => sumSteps(steps.filter((step): step is StepResult => !isEvaluationReplayStep(step))),
    [steps],
  );
  if (steps.length === 0) return null;

  const loaded = session?.totalSteps ? `${steps.length} of ${session.totalSteps}` : String(steps.length);
  if (evaluation) {
    const items = [
      {
        label: "Energy used",
        value: evaluationTotals.energy === null
          ? "n/a"
          : `${evaluationTotals.energy.toFixed(1)} kWh`,
      },
      {
        label: "Energy cost",
        value: evaluationTotals.cost === null
          ? "n/a"
          : `$${evaluationTotals.cost.toFixed(2)}`,
      },
      { label: "Simulator reward sum", value: evaluationTotals.reward.toFixed(2) },
    ];
    return (
      <section aria-label="Evaluation totals">
        <div className="grid grid-cols-1 gap-px overflow-hidden rounded-xl border border-line bg-line sm:grid-cols-3">
          {items.map((item) => (
            <div key={item.label} className="bg-surface px-4 py-3">
              <p className="text-xs text-muted">{item.label}</p>
              <p className="mt-0.5 text-xl font-semibold">{item.value}</p>
            </div>
          ))}
        </div>
        <p className="mt-2 text-xs text-muted">
          Totals for the {loaded} recorded evaluation steps. Simulator reward is summed
          from step records and is distinct from the evaluation scorecard.
        </p>
      </section>
    );
  }

  const t = demoTotals;
  const items = [
    { label: "Energy cost", value: `$${t.cost.toFixed(2)}` },
    { label: "Energy used", value: `${t.total.toFixed(1)} kWh` },
    { label: "Average comfort", value: t.comfort === null ? "n/a" : t.comfort.toFixed(0) },
    { label: "Heating", value: `${t.heating.toFixed(1)} kWh` },
    { label: "Cooling", value: `${t.cooling.toFixed(1)} kWh` },
    { label: "Lighting", value: `${t.lighting.toFixed(1)} kWh` },
    { label: "Always on", value: `${t.base.toFixed(1)} kWh` },
  ];

  return (
    <section aria-label="Run totals">
      <div className="grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-line bg-line sm:grid-cols-4 xl:grid-cols-7">
        {items.map((item) => (
          <div key={item.label} className="bg-surface px-4 py-3">
            <p className="text-xs text-muted">{item.label}</p>
            <p className="mt-0.5 text-xl font-semibold">{item.value}</p>
          </div>
        ))}
      </div>
      <p className="mt-2 text-xs text-muted">
        Totals for the {loaded} hours loaded. The fixed monthly charge is not included.
        {t.rejected > 0 && (
          <span className="text-bad">
            {" "}
            {t.rejected} {t.rejected === 1 ? "hour" : "hours"} with a rejected decision.
          </span>
        )}
      </p>
    </section>
  );
}
