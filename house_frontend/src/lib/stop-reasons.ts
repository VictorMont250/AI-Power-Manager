// Plain-language text for stop reasons. Unknown reasons are shown as they are,
// because other teams may add new ones.
const TEXT: Record<string, string> = {
  value_loss_diverged: "Training became unstable (the value loss blew up), so it was stopped.",
  worker_lost: "A training worker disappeared, so the run was interrupted.",
  max_steps_reached: "The run reached its step target and finished normally.",
  schema_mismatch: "The data did not match the observation schema the policy expects.",
};

export function describeStopReason(reason: string | undefined): string | null {
  if (!reason) return null;
  return TEXT[reason] ?? reason;
}
