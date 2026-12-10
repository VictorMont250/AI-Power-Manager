
import Link from "next/link";
import { notFound } from "next/navigation";
import { mockRuns } from "@/lib/mock_data";
import RunPlayer from "@/components/scene/RunPlayer";
import TrainingProgress from "@/components/runs/training-progress";


type Props = {
  params: Promise<{
    runId: string;
  }>;
};

export default async function RunDetails({ params }: Props) {
  const { runId } = await params;

  const run = mockRuns.find((item) => item.id === runId);

  if (!run) {
    notFound();
  }

  return (
    <>
      <Link href="/">← Back to dashboard</Link>

      <h1>Run Details</h1>
      <p>ID: {run.id}</p>
      <p>Type: {run.runType}</p>
      <p>Status: {run.status}</p>
      <p>Seed: {run.seed}</p>
      {run.runType === "evaluation" && (
        <RunPlayer
          seed={run.seed}
          scenarioId={run.scenarioId}
          policyVersion={run.policyVersion}
        />
      )}
      {run.runType === "training" && (
        <TrainingProgress runId={run.id} stopReason={run.stopReason} />
      )}
    </>
  );
}
