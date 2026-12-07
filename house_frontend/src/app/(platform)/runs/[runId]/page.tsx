
import { Suspense } from "react";
import RunDetails from "./run-details";

type Props = {
  params: Promise<{
    runId: string;
  }>;
};

function RunLoading() {
  return <p>Loading run details...</p>;
}

export default function RunDetailsPage({ params }: Props) {
  return (
    <main>
      <Suspense fallback={<RunLoading />}>
        <RunDetails params={params} />
      </Suspense>
    </main>
  );
}
