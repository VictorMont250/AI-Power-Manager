"use client";

import { useEffect, useState } from "react";
import { getScenarios } from "@/lib/api";
import { usePlayback } from "@/state/playback";
import SimulatorView from "./SimulatorView";

type Props = {
  seed: number;
  scenarioId?: string; // if missing or unknown, falls back to a scenario the backend has
  policyVersion?: string;
};

/** Plays one run: loads it when the page opens, then shows the simulator screen. */
export default function RunPlayer({ seed, scenarioId, policyVersion }: Props) {
  const storeError = usePlayback((s) => s.error);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    usePlayback.getState().reset();
    if (!policyVersion) {
      return () => {
        cancelled = true;
        usePlayback.getState().reset();
      };
    }

    getScenarios()
      .then(({ scenarios }) => {
        if (cancelled) return;
        setLoadError(null);
        const ids = scenarios.map((s) => s.id);
        const id =
          scenarioId && ids.includes(scenarioId)
            ? scenarioId
            : ids.includes("routine")
              ? "routine"
              : ids[0];
        if (!id) return setLoadError("No scenarios available");
        void usePlayback
          .getState()
          .start({ policyVersion, scenarioId: id, seed });
      })
      .catch((e: Error) => !cancelled && setLoadError(e.message));
    return () => {
      cancelled = true;
      usePlayback.getState().reset();
    };
  }, [scenarioId, seed, policyVersion]);

  const error = policyVersion
    ? storeError ?? loadError
    : "This training run has no policy version to replay.";
  return (
    <div className="flex flex-col gap-4">
      {error && <p className="text-sm text-bad">Could not load this run: {error}</p>}
      <SimulatorView />
    </div>
  );
}
