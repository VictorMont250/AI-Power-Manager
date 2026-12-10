"use client";

import { useEffect, useState } from "react";
import { getPolicies, getScenarios } from "@/lib/api";
import { usePlayback } from "@/state/playback";
import type { PolicyList, ScenarioList } from "@/types/simulation";

export const DEFAULT_POLICY = "rule-baseline-mvp-001";

/** Scenario and seed picker with a Start/Restart button. Used on /demo. */
export default function ScenarioPicker() {
  const { status, error, session } = usePlayback();
  const [scenarios, setScenarios] = useState<ScenarioList["scenarios"]>([]);
  const [scenarioId, setScenarioId] = useState("");
  const [policies, setPolicies] = useState<PolicyList["policies"]>([]);
  const [policyVersion, setPolicyVersion] = useState(DEFAULT_POLICY);
  const [startDate, setStartDate] = useState(""); // empty: the backend derives it from the seed
  const [seed, setSeed] = useState(42);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    getScenarios()
      .then((list) => {
        setScenarios(list.scenarios);
        setScenarioId((current) => current || list.scenarios[0]?.id || "");
      })
      .catch((e: Error) => setLoadError(e.message));
    getPolicies()
      .then((list) => {
        setPolicies(list.policies);
        if (list.policies[0]) setPolicyVersion(list.policies[0].policyVersion);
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
        Policy
        <select value={policyVersion} onChange={(e) => setPolicyVersion(e.target.value)}>
          {policies.map((p) => (
            <option key={p.policyVersion} value={p.policyVersion} title={p.description}>
              {p.label}
            </option>
          ))}
        </select>
      </label>
      <label className="flex items-center gap-2">
        Start date
        <input type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)} />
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
          void usePlayback.getState().start({
            policyVersion,
            scenarioId,
            seed,
            ...(startDate ? { startDate } : {}),
          })
        }
      >
        {loaded ? "Restart" : "Start"}
      </button>
      {(error || loadError) && <span className="text-red-600">{error ?? loadError}</span>}
    </div>
  );
}
