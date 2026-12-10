"use client";

import { useEffect, useState } from "react";
import { getScenarios } from "@/lib/api";
import { usePlayback } from "@/state/playback";
import type { ScenarioList } from "@/types/simulation";

export const DEFAULT_POLICY = "rule-baseline-mvp-001";

/** Scenario and seed picker with a Start/Restart button. Used on /demo. */
export default function ScenarioPicker() {
  const { status, error, session } = usePlayback();
  const [scenarios, setScenarios] = useState<ScenarioList["scenarios"]>([]);
  const [scenarioId, setScenarioId] = useState("");
  const [seed, setSeed] = useState(42);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    getScenarios()
      .then((list) => {
        setScenarios(list.scenarios);
        setScenarioId((current) => current || list.scenarios[0]?.id || "");
      })
      .catch((e: Error) => setLoadError(e.message));
  }, []);

  const loaded = status === "ready" && session !== null;

  return (
    <div className="flex flex-wrap items-center gap-3 p-3 text-sm">
      <label className="flex items-center gap-2">
        Scenario
        <select value={scenarioId} onChange={(e) => setScenarioId(e.target.value)}>
          {scenarios.map((s) => (
            <option key={s.id} value={s.id}>
              {s.name}
            </option>
          ))}
        </select>
      </label>
      <label className="flex items-center gap-2">
        Seed
        <input
          type="number"
          value={seed}
          onChange={(e) => setSeed(Math.trunc(Number(e.target.value)))}
          className="w-20"
        />
      </label>
      <button
        className="rounded bg-blue-600 px-3 py-1 text-white disabled:opacity-50"
        disabled={!scenarioId || status === "loading"}
        onClick={() =>
          void usePlayback.getState().start({ policyVersion: DEFAULT_POLICY, scenarioId, seed })
        }
      >
        {loaded ? "Restart" : "Start"}
      </button>
      {(error || loadError) && <span className="text-red-600">{error ?? loadError}</span>}
    </div>
  );
}
