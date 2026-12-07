import { mockRuns } from "@/lib/mock_data"

export default function Home() {
  return (
    <>
      {mockRuns.map((run) => (
        <div key={run.id}>
          {run.id}: {run.status}
        </div>
      ))}
    </>
  );
}