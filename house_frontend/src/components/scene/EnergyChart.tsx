"use client";

import { useMemo, useState } from "react";
import { usePlayback } from "@/state/playback";
import LineChart from "@/components/runs/line-chart";
import Panel from "@/components/ui/panel";
import type { StepResult } from "@/types/simulation";

type Tab = "energy" | "cost" | "comfort";

const TABS: { id: Tab; label: string }[] = [
  { id: "energy", label: "Energy" },
  { id: "cost", label: "Cost" },
  { id: "comfort", label: "Comfort" },
];

const COLORS = { total: "#e8eef9", heating: "#fb923c", cooling: "#60a5fa", cost: "#2dd4bf", comfort: "#2dd4bf" };

function series(tab: Tab, steps: StepResult[]) {
  const pts = (pick: (s: StepResult) => number | null) =>
    steps.flatMap((s) => {
      const y = pick(s);
      return y === null ? [] : [{ x: s.step, y }];
    });
  if (tab === "energy")
    return [
      { label: "Total kWh", color: COLORS.total, points: pts((s) => s.outcome.totalKwh) },
      { label: "Heating", color: COLORS.heating, points: pts((s) => s.outcome.energy.heatingKwh) },
      { label: "Cooling", color: COLORS.cooling, points: pts((s) => s.outcome.energy.coolingKwh) },
    ];
  if (tab === "cost")
    return [{ label: "Cost per hour (CAD)", color: COLORS.cost, points: pts((s) => s.outcome.costIncrementCad) }];
  // Comfort: average of the occupied rooms. Hours where nobody is home have no score.
  return [
    {
      label: "Comfort (occupied rooms)",
      color: COLORS.comfort,
      points: pts((s) => {
        const v = Object.values(s.outcome.comfort).filter((c): c is number => c !== null);
        return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
      }),
    },
  ];
}

/** Hour-by-hour chart for the loaded steps, with a marker at the current hour. */
export default function EnergyChart() {
  const steps = usePlayback((s) => s.steps);
  const cursor = usePlayback((s) => s.cursor);
  const total = usePlayback((s) => s.session?.totalSteps);
  const [tab, setTab] = useState<Tab>("energy");
  const data = useMemo(() => series(tab, steps), [tab, steps]);

  const tabs = (
    <div role="tablist" className="flex gap-1">
      {TABS.map((t) => (
        <button
          key={t.id}
          role="tab"
          aria-selected={tab === t.id}
          onClick={() => setTab(t.id)}
          className={`rounded-md px-3 py-1 text-sm transition-colors ${
            tab === t.id ? "bg-raised text-accent" : "text-muted hover:text-ink"
          }`}
        >
          {t.label}
        </button>
      ))}
    </div>
  );

  return (
    <Panel title="Performance overview" aside={tabs}>
      {steps.length === 0 ? (
        <p className="text-sm text-muted">The chart fills in as the run loads.</p>
      ) : (
        <LineChart
          label={`${tab} per hour`}
          series={data}
          xMax={Math.max((total ?? steps.length) - 1, 1)}
          marker={steps[cursor]?.step}
          height={220}
        />
      )}
    </Panel>
  );
}
