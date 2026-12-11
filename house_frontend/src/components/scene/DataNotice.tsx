"use client";

import { usePlayback } from "@/state/playback";

/** Says where the numbers on screen come from: the backend's own notice, or the mock's. */
export default function DataNotice() {
  const notice = usePlayback((s) => s.session?.dataNotice);
  if (!notice) return null;
  return <p className="mt-4 text-xs text-muted">{notice}</p>;
}
