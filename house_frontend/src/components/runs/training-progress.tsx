"use client";

import { useEffect, useState } from "react";
import { getRunMetrics } from "@/lib/api";
import { describeStopReason } from "@/lib/stop-reasons";
import { METRIC_KEYS } from "@/types/metrics";
import type { MetricPoint, RunMetrics } from "@/types/metrics";
import LineChart from "./line-chart";

type Props = {
  runId: string;
  stopReason?: string;
};

const toPoints = (points: MetricPoint[] | undefined) =>
  (points ?? []).map((p) => ({ x: p.step, y: p.value }));

const PART_COLORS: Record<string, string> = {
  comfort: "#2563eb",
  light: "#d97706",
  cost: "#059669",
  cycling: "#7c3aed",
};

/** What a training run did: how far it got, why it stopped, and its learning curves. */
export default function TrainingProgress({ runId, stopReason }: Props) {
  const [data, setData] = useState<RunMetrics | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    getRunMetrics(runId)
      .then((d) => !cancelled && setData(d))
      .catch((e: Error) => !cancelled && setError(e.message));
    return () => {
      cancelled = true;
    };
  }, [runId]);

  if (error) return <p className="text-red-600">Could not load training metrics: {error}</p>;
  if (!data) return <p>Loading training metrics...</p>;

  const reward = toPoints(data.metrics[METRIC_KEYS.reward]);
  const reached = reward.length ? reward[reward.length - 1].x : 0;
  const percent = Math.round((reached / data.targetSteps) * 100);
  const why = describeStopReason(stopReason);

  return (
    <section className="mt-8 flex flex-col gap-6">
      <div>
        <h2 className="mb-2 text-lg font-semibold">Training progress</h2>
        <div className="h-3 w-full overflow-hidden rounded-full bg-gray-200">
          <div className="h-full bg-blue-600" style={{ width: `${percent}%` }} />
        </div>
        <p className="mt-2 text-sm">
          {reached.toLocaleString()} of {data.targetSteps.toLocaleString()} steps ({percent}%)
        </p>
        {why && <p className="mt-1 text-sm text-gray-700">{why}</p>}
      </div>

      {reached === 0 ? (
        <p className="text-sm text-gray-500">No training steps have been logged yet.</p>
      ) : (
        <div className="grid gap-4 lg:grid-cols-2">
          <LineChart
            title="Average reward (higher is better)"
            xMax={data.targetSteps}
            series={[{ label: "reward", color: "#2563eb", points: reward }]}
          />
          <LineChart
            title="Value loss (a sudden jump means unstable training)"
            xMax={data.targetSteps}
            series={[
              { label: "value loss", color: "#dc2626", points: toPoints(data.metrics[METRIC_KEYS.valueLoss]) },
            ]}
          />
          <div className="lg:col-span-2">
            <LineChart
              title="Reward by part"
              xMax={data.targetSteps}
              series={Object.entries(METRIC_KEYS.parts).map(([name, key]) => ({
                label: name,
                color: PART_COLORS[name],
                points: toPoints(data.metrics[key]),
              }))}
            />
          </div>
        </div>
      )}

      <div>
        <h3 className="mb-2 text-sm font-semibold">Settings used</h3>
        <dl className="grid grid-cols-[max-content_1fr] gap-x-6 gap-y-1 text-sm">
          {Object.entries(data.params).map(([key, value]) => (
            <div key={key} className="contents">
              <dt className="text-gray-500">{key}</dt>
              <dd>{value}</dd>
            </div>
          ))}
        </dl>
      </div>
    </section>
  );
}
