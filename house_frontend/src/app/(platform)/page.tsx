
import { mockRuns } from "@/lib/mock_data";
import RunStats from "@/components/runs/run-stats";
import RunList from "@/components/runs/run-list";

export default function Home() {
  return (
    <main>
      <h1>Smart House Dashboard</h1>

      <RunStats runs={mockRuns} />

      <RunList runs={mockRuns}/>
    </main>
  );
}
