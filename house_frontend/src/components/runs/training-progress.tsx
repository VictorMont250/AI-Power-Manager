"use client";

import { useEffect, useState } from "react";
import { getRunMetrics } from "@/lib/api";
import { describeStopReason } from "@/lib/stop-reasons";
import { METRIC_KEYS } from "@/types/metrics";
import type { MetricPoint, RunMetrics } from "@/types/metrics";
import Panel from "@/components/ui/panel";
import LineChart from "./line-chart";

type Props = {
  runId: string;
  stopReason?: string;
};

const toPoints = (points: MetricPoint[] | undefined) =>
  (points ?? []).map((p) => ({ x: p.step, y: p.value }));

const PART_COLORS: Record<string, string> = {
  comfort: "#2dd4bf",
  light: "#facc15",
  cost: "#60a5fa",
  cycling: "#a78bfa",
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

  if (error) return <p className="text-bad">Could not load training metrics: {error}</p>;
  if (!data) return <p className="text-muted">Loading training metrics...</p>;

  const reward = toPoints(data.metrics[METRIC_KEYS.reward]);
  const valueLoss = toPoints(data.metrics[METRIC_KEYS.valueLoss]);
  const rewardParts = Object.entries(METRIC_KEYS.parts).map(([name, key]) => ({
    label: name,
    color: PART_COLORS[name],
    points: toPoints(data.metrics[key]),
  }));
  const hasLoggedMetrics =
    reward.length > 0 ||
    valueLoss.length > 0 ||
    rewardParts.some((series) => series.points.length > 0);
  const reached = reward.length ? reward[reward.length - 1].x : 0;
  const percent = Math.round((reached / data.targetSteps) * 100);
  const why = describeStopReason(stopReason);

  return (
    <div className="flex flex-col gap-6">
      <Panel title="Progress">
        <div className="h-2 w-full overflow-hidden rounded-full bg-raised">
          <div className="h-full bg-accent" style={{ width: `${percent}%` }} />
        </div>
        <p className="mt-3 text-sm">
          <span className="font-medium">{reached.toLocaleString()}</span> of{" "}
          {data.targetSteps.toLocaleString()} steps ({percent}%)
        </p>
        {why && <p className="mt-1 text-sm text-muted">{why}</p>}
      </Panel>

      {!hasLoggedMetrics ? (
        <p className="text-sm text-muted">No training metrics have been logged yet.</p>
      ) : (
        <div className="grid gap-6 lg:grid-cols-2">
          {reward.length > 0 && (
            <Panel title="Average reward (higher is better)">
              <LineChart
                label="Average reward over training steps"
                xMax={data.targetSteps}
                series={[{ label: "reward", color: "#2dd4bf", points: reward }]}
              />
            </Panel>
          )}
          {valueLoss.length > 0 && (
            <Panel title="Value loss (a sudden jump means unstable training)">
              <LineChart
                label="Value loss over training steps"
                xMax={data.targetSteps}
                series={[{ label: "value loss", color: "#f87171", points: valueLoss }]}
              />
            </Panel>
          )}
          {rewardParts.some((series) => series.points.length > 0) && (
            <Panel title="Reward parts, per training step" className="lg:col-span-2">
              <LineChart
                label="Reward by part over training steps"
                xMax={data.targetSteps}
                height={260}
                wide
                series={rewardParts}
              />
            </Panel>
          )}
        </div>
      )}

      <Panel title="Settings used">
        <dl className="grid grid-cols-[max-content_1fr] gap-x-8 gap-y-1.5 text-sm">
          {Object.entries(data.params).map(([key, value]) => (
            <div key={key} className="contents">
              <dt className="text-muted">{key}</dt>
              <dd>{value}</dd>
            </div>
          ))}
        </dl>
      </Panel>
    </div>
  );
}
