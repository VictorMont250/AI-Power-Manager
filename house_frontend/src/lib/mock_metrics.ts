import { METRIC_KEYS } from "@/types/metrics";
import type { MetricPoint, RunMetrics } from "@/types/metrics";
import type { Run } from "@/types/run";

/**
 * FIXTURE ONLY: fake training curves so the progress page can be built.
 * Real numbers will come from MLflow through the backend.
 */

const TARGET_STEPS = 1_000_000;
const EVERY = 10_000; // one point every 10k steps

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** How far the run got, as a share of the target. */
function progressOf(run: Run): number {
  if (run.stopReason === "value_loss_diverged") return 0.412;
  switch (run.status) {
    case "pending":
      return 0;
    case "running":
      return 0.45;
    case "completed":
      return 1;
    case "interrupted":
      return 0.6;
    case "cancelled":
      return 0.2;
    default:
      return 0.3;
  }
}

export function getMockMetrics(run: Run): RunMetrics {
  const rng = mulberry32(run.seed * 7919 + 13);
  const reached = Math.floor((progressOf(run) * TARGET_STEPS) / EVERY) * EVERY;
  const diverging = run.stopReason === "value_loss_diverged";
  const started = Date.parse(run.startedAt ?? run.createdAt);

  const metrics: Record<string, MetricPoint[]> = {};
  const add = (key: string, step: number, value: number) => {
    (metrics[key] ??= []).push({
      key,
      step,
      value: Math.round(value * 1000) / 1000,
      timestamp: started + (step / TARGET_STEPS) * 5 * 3_600_000, // about five hours for the full run
    });
  };

  for (let step = EVERY; step <= reached; step += EVERY) {
    const t = step / TARGET_STEPS; // 0 to 1
    const learn = 1 - Math.exp(-4 * t); // 0 rising toward 1
    const noise = () => (rng() - 0.5) * 2;
    // a diverging run: the loss grows out of control near the end
    const blowUp = diverging ? Math.exp(Math.max(0, (t - 0.25) * 24)) - 1 : 0;

    add(METRIC_KEYS.reward, step, -120 + 100 * learn + 4 * noise() - (diverging ? blowUp * 0.8 : 0));
    add(METRIC_KEYS.valueLoss, step, 5 + 75 * Math.exp(-6 * t) + noise() + blowUp * 6);
    add(METRIC_KEYS.parts.comfort, step, -60 + 48 * learn + 2 * noise());
    add(METRIC_KEYS.parts.light, step, -8 + 5 * learn + 0.4 * noise());
    add(METRIC_KEYS.parts.cost, step, -40 + 22 * learn + 1.5 * noise());
    add(METRIC_KEYS.parts.cycling, step, -12 + 8 * learn + 0.6 * noise());
  }

  return {
    runId: run.id,
    targetSteps: TARGET_STEPS,
    metrics,
    params: {
      seed: String(run.seed),
      algorithm: "PPO (Stable-Baselines3)",
      reward_weight_comfort: "1.0",
      reward_weight_light: "0.5",
      reward_weight_cost: "0.3",
      reward_weight_cycling: "0.1",
      reward_weight_invalid: "1.0",
    },
  };
}
