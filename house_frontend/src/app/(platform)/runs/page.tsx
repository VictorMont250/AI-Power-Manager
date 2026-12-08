
import { mockRuns } from "@/lib/mock_data";
import RunList from "@/components/runs/run-list";

export default function RunsPage() {
  return (
    <main>
      <h1 className="text-2xl font-bold mb-6">
        All Runs
      </h1>

      <RunList runs={mockRuns}/>
    </main>
  );
}
