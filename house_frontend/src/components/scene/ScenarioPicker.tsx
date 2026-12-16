"use client";

import { useEffect, useState } from "react";
import { getPolicies, getScenarios } from "@/lib/api";
import { usePlayback } from "@/state/playback";
import { btnPrimary, field } from "@/components/ui/styles";
import type { PolicyList, ScenarioList } from "@/types/simulation";

export const DEFAULT_POLICY = "rule-based-baseline-v1";

function Labeled({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="flex flex-col gap-1 text-xs text-muted">
      {label}
      {children}
    </label>
  );
}

/** Scenario, policy, start date and seed, with a Start/Restart button. Used on /demo. */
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
        const available = list.policies.find((policy) => policy.available !== false);
        setPolicyVersion(available?.policyVersion ?? "");
      })
      .catch((e: Error) => setLoadError(e.message));
  }, []);

  const loaded = status === "ready" && session !== null;

  return (
    <div className="flex flex-wrap items-end gap-4">
      <Labeled label="Scenario">
        <select className={field} value={scenarioId} onChange={(e) => setScenarioId(e.target.value)}>
          {scenarios.map((s) => (
            <option key={s.id} value={s.id}>
              {s.name}
            </option>
          ))}
        </select>
      </Labeled>
      <Labeled label="Policy">
        <select className={field} value={policyVersion} onChange={(e) => setPolicyVersion(e.target.value)}>
          {policies.map((p) => (
            <option
              key={p.policyVersion}
              value={p.policyVersion}
              disabled={p.available === false}
              title={p.unavailableReason ?? p.description}
            >
              {p.label}
            </option>
          ))}
        </select>
      </Labeled>
      <Labeled label="Start date">
        <input className={field} type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)} />
      </Labeled>
      <Labeled label="Seed">
        <input
          className={`${field} w-24`}
          type="number"
          value={seed}
          onChange={(e) => setSeed(Math.trunc(Number(e.target.value)))}
        />
      </Labeled>
      <button
        className={btnPrimary}
        disabled={!scenarioId || !policyVersion || status === "loading"}
        onClick={() =>
          void usePlayback.getState().start({
            policyVersion,
            scenarioId,
            seed,
            ...(startDate ? { startDate } : {}),
          })
        }
      >
        {loaded ? "Restart run" : "Start run"}
      </button>
      {(error || loadError) && <span className="text-sm text-bad">{error ?? loadError}</span>}
    </div>
  );
}
