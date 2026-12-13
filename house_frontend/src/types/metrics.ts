import { z } from "zod";

/**
 * Training metrics for one run, shaped like MLflow's metric history:
 * each point has a key, a step, a value and a timestamp.
 * The keys below are the ones the training team logs in MLflow (checked Dec 13, 2026).
 */

export const MetricPointSchema = z.object({
  key: z.string(), // for example "episode/reward"
  step: z.number().int().nonnegative(), // training step
  value: z.number(),
  timestamp: z.number(), // milliseconds since 1970, like MLflow
});
export type MetricPoint = z.infer<typeof MetricPointSchema>;

export const RunMetricsSchema = z.object({
  runId: z.string(),
  targetSteps: z.number().int().positive(), // the step count the run was meant to reach
  metrics: z.record(z.string(), z.array(MetricPointSchema)), // points per metric key
  params: z.record(z.string(), z.string()), // settings used (seed, reward weights, ...)
});
export type RunMetrics = z.infer<typeof RunMetricsSchema>;

// Metric keys the progress page draws, as the training team logs them.
export const METRIC_KEYS = {
  reward: "episode/reward",
  valueLoss: "train/value_loss",
  parts: {
    comfort: "reward/comfort",
    light: "reward/light",
    cost: "reward/cost",
    cycling: "reward/cycling",
  },
} as const;
