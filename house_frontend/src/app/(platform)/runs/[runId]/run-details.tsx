import Link from "next/link";
import { notFound } from "next/navigation";
import { mockRuns } from "@/lib/mock_data";
import { formatWhen } from "@/lib/format";
import RunStatus from "@/components/runs/run-status";
import TrainingProgress from "@/components/runs/training-progress";
import RunPlayer from "@/components/scene/RunPlayer";
import PageHeader from "@/components/ui/page-header";
import Panel from "@/components/ui/panel";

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

  const facts = [
    { label: "Type", value: run.runType, cap: true },
    { label: "Seed", value: String(run.seed), cap: false },
    { label: "Policy", value: run.policyVersion ?? "none yet", cap: false },
    ...(run.scenarioId ? [{ label: "Scenario", value: run.scenarioId, cap: true }] : []),
    { label: "Created", value: formatWhen(run.createdAt), cap: false },
  ];

  return (
    <>
      <Link href="/runs" className="mb-4 inline-block text-sm text-muted hover:text-accent">
        Back to runs
      </Link>

      <PageHeader title={run.id} actions={<RunStatus status={run.status} />} />

      <Panel className="mb-6">
        <dl className="grid grid-cols-2 gap-x-6 gap-y-4 sm:grid-cols-3 lg:grid-cols-5">
          {facts.map((fact) => (
            <div key={fact.label}>
              <dt className="text-sm text-muted">{fact.label}</dt>
              <dd className={`mt-0.5 font-medium ${fact.cap ? "capitalize" : ""}`}>{fact.value}</dd>
            </div>
          ))}
        </dl>
        {run.errorMessage && <p className="mt-4 text-sm text-bad">{run.errorMessage}</p>}
      </Panel>

      {run.runType === "training" && (
        <TrainingProgress runId={run.id} stopReason={run.stopReason} />
      )}

      {run.runType === "evaluation" && (
        <RunPlayer
          seed={run.seed}
          scenarioId={run.scenarioId}
          policyVersion={run.policyVersion}
        />
      )}
    </>
  );
}
