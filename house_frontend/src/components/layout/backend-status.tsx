"use client";

import { useEffect, useState } from "react";
import { getHealth } from "@/lib/api";

type Shown = { dot: string; text: string };

/** Shows whether the app is on mock data, or whether the backend answers. */
export default function BackendStatus() {
  const [shown, setShown] = useState<Shown>({ dot: "bg-muted", text: "Checking" });

  useEffect(() => {
    let cancelled = false;
    const check = () =>
      getHealth()
        .then((h) => {
          if (cancelled) return;
          if (h.mode === "mock") setShown({ dot: "bg-heat", text: "Mock data" });
          else if (h.ok) setShown({ dot: "bg-ok", text: "Backend online" });
          else setShown({ dot: "bg-bad", text: "Backend offline" });
        })
        .catch(() => !cancelled && setShown({ dot: "bg-bad", text: "App not responding" }));
    check();
    const timer = setInterval(check, 30_000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, []);

  return (
    <div className="flex items-center gap-2 rounded-lg border border-line px-3 py-2 text-xs text-muted">
      <span className={`h-2 w-2 rounded-full ${shown.dot}`} aria-hidden="true" />
      {shown.text}
    </div>
  );
}
