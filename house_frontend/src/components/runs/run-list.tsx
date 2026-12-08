
import Link from "next/link";
import type { RunSummary } from "@/types/run";
import RunStatus from "./run-status";

type Props = {
  runs: RunSummary[];
};

export default function RunList({ runs }: Props) {
  if (runs.length === 0) {
    return <p>No runs available yet.</p>;
  }

  return (
    <ul className="space-y-3">
      {runs.map((run) => (
        <li
          key={run.id}
          className="rounded-lg border p-4 hover:bg-gray-50"
        >
          <Link href={`/runs/${run.id}`}>
            <div className="flex items-center justify-between">
              <p className="font-semibold">{run.id}</p>
              <RunStatus status={run.status} />
            </div>

            <p className="mt-2 text-sm text-gray-500">
              {run.runType} | Seed {run.seed}
            </p>
          </Link>
        </li>
      ))}
    </ul>
  );
}
