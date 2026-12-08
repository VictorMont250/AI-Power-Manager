import type { RunSummary } from "@/types/run";

type Props = {
  runs: RunSummary[];
};

export default function RunStats({ runs }: Props) {
  const totalRuns = runs.length;

  const completedRuns = runs.filter(
    (run) => run.status === "completed"
  ).length;

  const failedRuns = runs.filter(
    (run) => run.status === "failed"
  ).length;

  const activeRuns = runs.filter(
    (run) => run.status === "pending" || run.status === "running"
  ).length;

  const stats = [
    { label: "Total runs", value: totalRuns },
    { label: "Completed", value: completedRuns },
    { label: "Failed", value: failedRuns },
    { label: "Active", value: activeRuns },
  ];

  return (
    <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
      {stats.map((stat) => (
        <div key={stat.label} className="rounded-lg border bg-white p-5">
          <p className="text-sm text-gray-500">{stat.label}</p>
          <p className="mt-2 text-3xl font-semibold">{stat.value}</p>
        </div>
      ))}
    </section>
  );
}