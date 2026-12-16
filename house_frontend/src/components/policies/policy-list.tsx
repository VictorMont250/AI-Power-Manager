"use client";

import { useEffect, useState } from "react";
import { getPolicies } from "@/lib/api";
import type { PolicyList as PolicyListData } from "@/types/simulation";
import Panel from "@/components/ui/panel";

/** The policies the backend can run. Fetched in the browser through /api/policies. */
export default function PolicyList() {
  const [policies, setPolicies] = useState<PolicyListData["policies"] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getPolicies()
      .then((list) => setPolicies(list.policies))
      .catch((e: Error) => setError(e.message));
  }, []);

  if (error) return <p className="text-bad">Could not load policies: {error}</p>;
  if (!policies) return <p className="text-muted">Loading policies...</p>;
  if (policies.length === 0) return <p className="text-muted">No policies available yet.</p>;

  return (
    <div className="grid gap-4 md:grid-cols-2">
      {policies.map((policy) => (
        <Panel key={policy.policyVersion} title={policy.label}>
          <p className="text-sm text-muted">{policy.policyVersion}</p>
          <p className="mt-3 text-sm">{policy.description}</p>
          {policy.available === false && (
            <p className="mt-2 text-sm text-bad">
              Unavailable: {policy.unavailableReason ?? "model could not be loaded"}
            </p>
          )}
        </Panel>
      ))}
    </div>
  );
}
