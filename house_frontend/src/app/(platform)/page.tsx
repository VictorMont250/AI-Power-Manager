import Link from "next/link";
import { Suspense } from "react";
import { listRuns } from "@/lib/runs";
import RunStats from "@/components/runs/run-stats";
import RunList from "@/components/runs/run-list";
import Panel from "@/components/ui/panel";
import PageHeader from "@/components/ui/page-header";
import { btnPrimary } from "@/components/ui/styles";
import WavingCharacter from "@/components/scene/WavingCharacter";

/**
 * The part of the page that needs run data. It fetches at request time, so Next.js
 * requires it to sit inside <Suspense>: the rest of the page is sent right away.
 */
async function Runs() {
  const runs = await listRuns();

  return (
    <>
      <RunStats runs={runs} />

      <div className="mt-6 grid gap-6 lg:grid-cols-[minmax(0,1fr)_20rem]">
        <Panel
          title="Recent runs"
          padded={false}
          aside={
            <Link href="/runs" className="text-sm text-muted hover:text-accent">
              View all
            </Link>
          }
        >
          <RunList runs={runs.slice(0, 6)} />
        </Panel>

        <Panel title="Live simulator">
          <div className="relative min-h-28 pr-28">
            <p className="text-sm text-muted">
              Watch the house hour by hour: lights, heating, who is home, and what the policy decided.
            </p>
            <WavingCharacter
              skin="/models/character/cyborg-feminine.png"
              className="absolute bottom-0 right-0 h-40 w-28"
            />
          </div>
          <Link href="/demo" className={`${btnPrimary} mt-3 block w-full text-center`}>
            Open the simulator
          </Link>
        </Panel>
      </div>
    </>
  );
}

export default function Home() {
  return (
    <>
      <PageHeader
        title="Dashboard"
        subtitle="Training and evaluation runs for the smart house policy."
      />
      <Suspense fallback={<p className="text-sm text-muted">Loading runs...</p>}>
        <Runs />
      </Suspense>
    </>
  );
}