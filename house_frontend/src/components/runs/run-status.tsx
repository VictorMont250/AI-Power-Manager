
import type { RunStatus as RunStatusType } from "@/types/run";

type Props = {
  status: RunStatusType;
};

const statusConfig: Record<
  RunStatusType,
  { label: string; className: string }
> = {
  pending: {
    label: "Pending",
    className: "bg-gray-100 text-gray-700",
  },
  running: {
    label: "Running",
    className: "bg-blue-100 text-blue-700",
  },
  completed: {
    label: "Completed",
    className: "bg-green-100 text-green-700",
  },
  failed: {
    label: "Failed",
    className: "bg-red-100 text-red-700",
  },
  cancelled: {
    label: "Cancelled",
    className: "bg-gray-100 text-gray-700",
  },
  interrupted: {
    label: "Interrupted",
    className: "bg-orange-100 text-orange-700",
  },
};

export default function RunStatus({ status }: Props) {
  const config = statusConfig[status] ?? {
  label: status,
  className: "bg-gray-100 text-gray-700",
};

  return (
    <span
      className={`inline-flex items-center rounded-full px-3 py-1 text-xs font-medium ${config.className}`}
    >
      {config.label}
    </span>
  );
}
