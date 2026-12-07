/** Lifecycle states for a training or evaluation run. */
export type RunStatus =
  | "queued" | "running" | "completed"
  | "failed" | "interrupted" | "cancelled";

/** Summary information about a training or evaluation run. */
export interface RunSummary {
  /** Unique identifier for the run. */
  id: string;
  /** Whether the run performs training or evaluation. */
  runType: "training" | "evaluation";
  /** Current lifecycle state of the run. */
  status: RunStatus;
  /** Policy version associated with the run, when available. */
  policyVersion?: string;
  /** Random seed used for the run. */
  seed: number;
  /** Time when the run was created. */
  createdAt: string;
  /** Explanation of why the run stopped, when available. */
  stopReason?: string;
}