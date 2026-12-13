import { Suspense } from "react";
import { listRuns } from "@/lib/runs";
import RunList from "@/components/runs/run-list";
import Panel from "@/components/ui/panel";
import PageHeader from "@/components/ui/page-header";

async function AllRuns() {
  const runs = await listRuns();
  return (
    <Panel padded={false}>
      <RunList runs={runs} />
    </Panel>
  );
}

export default function RunsPage() {
  return (
    <>
      <PageHeader title="Runs" subtitle="All training and evaluation runs." />
      <Suspense fallback={<p className="text-sm text-muted">Loading runs...</p>}>
        <AllRuns />
      </Suspense>
    </>
  );
}