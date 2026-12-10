"use client";

import { useEffect, useState } from "react";
import { getPolicies } from "@/lib/api";
import type { PolicyList as PolicyListData } from "@/types/simulation";

/** The policies the backend can run. Fetched in the browser through /api/policies. */
export default function PolicyList() {
  const [policies, setPolicies] = useState<PolicyListData["policies"] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getPolicies()
      .then((list) => setPolicies(list.policies))
      .catch((e: Error) => setError(e.message));
  }, []);

  if (error) return <p className="text-red-600">Could not load policies: {error}</p>;
  if (!policies) return <p>Loading policies...</p>;
  if (policies.length === 0) return <p>No policies available yet.</p>;

  return (
    <ul className="space-y-3">
      {policies.map((policy) => (
        <li key={policy.policyVersion} className="rounded-lg border p-4">
          <p className="font-semibold">{policy.label}</p>
          <p className="text-sm text-gray-500">{policy.policyVersion}</p>
          <p className="mt-2 text-sm">{policy.description}</p>
        </li>
      ))}
    </ul>
  );
}
