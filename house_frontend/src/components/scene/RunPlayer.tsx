"use client";

import { useEffect, useState } from "react";
import { getScenarios } from "@/lib/api";
import { usePlayback } from "@/state/playback";
import { selectDisplayState } from "@/state/display";
import SceneClient from "./SceneClient";
import DataNotice from "./DataNotice";
import PlayControls from "./PlayControls";
import RunTotals from "./RunTotals";
import TracePanel from "./TracePanel";
import { DEFAULT_POLICY } from "./ScenarioPicker";

type Props = {
  seed: number;
  scenarioId?: string; // if missing or unknown, falls back to a scenario the backend has
  policyVersion?: string;
};

/** Plays one run: loads it when the page opens, shows the house and the trace. */
export default function RunPlayer({ seed, scenarioId, policyVersion }: Props) {
  const state = usePlayback(selectDisplayState);
  const storeError = usePlayback((s) => s.error);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    getScenarios()
      .then(({ scenarios }) => {
        if (cancelled) return;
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
          .start({ policyVersion: policyVersion ?? DEFAULT_POLICY, scenarioId: id, seed });
      })
      .catch((e: Error) => !cancelled && setLoadError(e.message));
    return () => {
      cancelled = true;
      usePlayback.getState().pause();
    };
  }, [scenarioId, seed, policyVersion]);

  const error = storeError ?? loadError;
  return (
    <div className="flex flex-col">
      {error && <p className="p-3 text-sm text-red-600">Could not load this run: {error}</p>}
      <PlayControls />
      <RunTotals />
      <div className="grid gap-4 lg:grid-cols-[1fr_22rem]">
        {/* The canvas needs a parent with a real height. */}
        <div className="h-[70vh] w-full">
          <SceneClient state={state} />
        </div>
        <TracePanel />
      </div>
      <DataNotice />
    </div>
  );
}
