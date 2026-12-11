"use client";

import { useEffect } from "react";
import { usePlayback } from "@/state/playback";
import PageHeader from "@/components/ui/page-header";
import ScenarioPicker from "@/components/scene/ScenarioPicker";
import SimulatorView from "@/components/scene/SimulatorView";

export default function DemoPage() {
  // Start empty: a run opened on another page must not show up here.
  useEffect(() => {
    usePlayback.getState().reset();
    return () => usePlayback.getState().reset();
  }, []);

  return (
    <>
      <PageHeader
        title="Live simulator"
        subtitle="Pick a scenario and policy, then watch the house hour by hour."
      />
      <SimulatorView toolbar={<ScenarioPicker />} />
    </>
  );
}
