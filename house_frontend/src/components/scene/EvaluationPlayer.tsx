"use client";

import { useEffect } from "react";
import { usePlayback } from "@/state/playback";
import SimulatorView from "./SimulatorView";

export default function EvaluationPlayer({ runId }: { runId: string }) {
  const status = usePlayback((state) => state.status);
  const error = usePlayback((state) => state.error);

  useEffect(() => {
    void usePlayback.getState().startEvaluationRun(runId);
    return () => usePlayback.getState().reset();
  }, [runId]);

  return (
    <div className="flex flex-col gap-4">
      {status === "loading" && (
        <p className="text-sm text-muted">Loading the recorded evaluation trajectory...</p>
      )}
      {error && <p className="text-sm text-bad">Could not load this trajectory: {error}</p>}
      <SimulatorView />
    </div>
  );
}
