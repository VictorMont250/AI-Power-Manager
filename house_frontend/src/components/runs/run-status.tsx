import type { RunStatus as RunStatusType } from "@/types/run";

type Props = {
  status: RunStatusType;
};

const statusConfig: Record<RunStatusType, { label: string; dot: string; text: string }> = {
  pending: { label: "Pending", dot: "bg-muted", text: "text-muted" },
  running: { label: "Running", dot: "bg-cool", text: "text-cool" },
  completed: { label: "Completed", dot: "bg-ok", text: "text-ok" },
  failed: { label: "Failed", dot: "bg-bad", text: "text-bad" },
  cancelled: { label: "Cancelled", dot: "bg-muted", text: "text-muted" },
  interrupted: { label: "Interrupted", dot: "bg-heat", text: "text-heat" },
};

export default function RunStatus({ status }: Props) {
  // An unknown status from another team is shown as it is, not a crash.
  const config = statusConfig[status] ?? { label: status, dot: "bg-muted", text: "text-muted" };

  return (
    <span className={`inline-flex items-center gap-2 text-sm ${config.text}`}>
      <span className={`h-2 w-2 rounded-full ${config.dot}`} aria-hidden="true" />
      {config.label}
    </span>
  );
}
