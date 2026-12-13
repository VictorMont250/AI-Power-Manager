import Link from "next/link";
import { formatWhen } from "@/lib/format";
import type { Run, RunSummary } from "@/types/run";
import RunStatus from "./run-status";

type Props = {runs: (RunSummary & Partial<Run>)[];
};

export default function RunList({ runs }: Props) {
  if (runs.length === 0) {
    return <p className="p-5 text-sm text-muted">No runs yet. Runs appear here once a training or evaluation starts.</p>;
  }

  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-136 text-left text-sm">
        <thead className="text-muted">
          <tr className="border-b border-line">
            <th className="px-5 py-2 font-normal">Run</th>
            <th className="px-3 py-2 font-normal">Type</th>
            <th className="px-3 py-2 font-normal">Status</th>
            <th className="px-3 py-2 font-normal">Policy</th>
            <th className="px-5 py-2 font-normal">Started</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((run) => (
            <tr key={run.id} className="border-b border-line last:border-b-0 hover:bg-raised">
              <td className="px-5 py-3">
                <Link href={`/runs/${run.id}`} className="font-medium text-ink hover:text-accent">
                  {run.name ?? run.id}
                </Link>
                {run.name && <span className="ml-2 text-xs text-muted">{run.id.slice(0, 8)}</span>}
              </td>
              <td className="px-3 py-3 capitalize">{run.runType}</td>
              <td className="px-3 py-3">
                <RunStatus status={run.status} />
              </td>
              <td className="px-3 py-3 text-muted">{run.policyVersion ?? "none yet"}</td>
              <td className="px-5 py-3 text-muted">
                {run.startedAt ?? run.createdAt ? formatWhen((run.startedAt ?? run.createdAt)!) : "n/a"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
