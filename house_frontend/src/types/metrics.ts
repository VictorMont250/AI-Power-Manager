import { z } from "zod";

/**
 * Training metrics for one run, shaped like MLflow's metric history:
 * each point has a key, a step, a value and a timestamp.
 * PROPOSED until the training team confirms which keys they log.
 */

export const MetricPointSchema = z.object({
  key: z.string(), // for example "rollout/ep_rew_mean"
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

// Metric keys the progress page draws. Stable-Baselines3 uses the first two names by default.
export const METRIC_KEYS = {
  reward: "rollout/ep_rew_mean",
  valueLoss: "train/value_loss",
  parts: {
    comfort: "reward/comfort",
    light: "reward/light",
    cost: "reward/cost",
    cycling: "reward/cycling",
  },
} as const;
