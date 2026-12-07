
import Link from "next/link";
import { mockRuns } from "@/lib/mock_data";

export default function RunsPage() {
  return (
    <main>
      <h1 className="text-2xl font-bold mb-6">
        All Runs
      </h1>

      <ul className="space-y-3">
        {mockRuns.map((run) => (
          <li key={run.id} className="border rounded-lg p-4">
            <Link href={`/runs/${run.id}`}>
              <p className="font-semibold">{run.id}</p>
              <p className="text-sm text-gray-500">
                {run.runType} | {run.status} | Seed {run.seed}
              </p>
            </Link>
          </li>
        ))}
      </ul>
    </main>
  );
}
