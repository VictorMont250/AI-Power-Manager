
export type RunType = "training" | "evaluation";

export type RunStatus =
  | "pending"
  | "running"
  | "completed"
  | "failed"
  | "cancelled"
  | "interrupted";

export const KNOWN_STOP_REASONS = [
  "value_loss_diverged",
  "worker_lost",
  "max_steps_reached",
  "schema_mismatch",
] as const;

export type RunStopReason = string;

export type RunSummary = {
  id: string;
  runType: RunType;
  status: RunStatus;
  seed: number;
};

export type Run = RunSummary & {
  createdAt: string;
  startedAt?: string;
  completedAt?: string;
  policyVersion?: string;
  scenarioId?: string;
  stopReason?: RunStopReason;
  errorMessage?: string;
  name?: string;
  metrics?: Record<string, number>;
};
