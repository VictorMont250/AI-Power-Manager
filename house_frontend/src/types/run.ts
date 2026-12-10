
export type RunType = "training" | "evaluation";

export type RunStatus =
  | "pending"
  | "running"
  | "completed"
  | "failed"
  | "cancelled"
  | "interrupted";

export type RunStopReason =
  | "value_loss_diverged"
  | "worker_lost"
  | "max_steps_reached"
  | "schema_mismatch";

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
};
