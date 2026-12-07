
import Link from "next/link";
import { mockRuns } from "@/lib/mock_data";

export default function Home() {
  return (
    <main>
      <h1>Smart House Dashboard</h1>

      <ul>
        {mockRuns.map((run) => (
          <li key={run.id}>
            <Link href={`/runs/${run.id}`}>
              {run.id} | {run.runType} | {run.status} | seed {run.seed}
            </Link>
          </li>
        ))}
      </ul>
    </main>
  );
}
