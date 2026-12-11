import type { RunSummary } from "@/types/run";

type Props = {
  runs: RunSummary[];
};

/** One divided strip instead of a row of separate cards. */
export default function RunStats({ runs }: Props) {
  const count = (statuses: string[]) => runs.filter((run) => statuses.includes(run.status)).length;

  const stats = [
    { label: "Total runs", value: runs.length, color: "bg-ink" },
    { label: "Completed", value: count(["completed"]), color: "bg-ok" },
    { label: "Failed", value: count(["failed"]), color: "bg-bad" },
    { label: "Stopped", value: count(["interrupted", "cancelled"]), color: "bg-heat" },
    { label: "Active", value: count(["pending", "running"]), color: "bg-cool" },
  ];

  return (
    <section
      aria-label="Run totals"
      className="grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-line bg-line sm:grid-cols-3 lg:grid-cols-5"
    >
      {stats.map((stat) => (
        <div key={stat.label} className="bg-surface px-5 py-4">
          <p className="flex items-center gap-2 text-sm text-muted">
            <span className={`h-2 w-2 rounded-full ${stat.color}`} aria-hidden="true" />
            {stat.label}
          </p>
          <p className="mt-1 text-3xl font-semibold">{stat.value}</p>
        </div>
      ))}
    </section>
  );
}
