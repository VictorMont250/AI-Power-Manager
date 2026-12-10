"use client";

import SceneClient from "@/components/scene/SceneClient";
import DataNotice from "@/components/scene/DataNotice";
import PlaybackBar from "@/components/scene/PlaybackBar";
import RunTotals from "@/components/scene/RunTotals";
import TracePanel from "@/components/scene/TracePanel";
import { usePlayback } from "@/state/playback";
import { selectDisplayState } from "@/state/display";

export default function DemoPage() {
  const state = usePlayback(selectDisplayState);
  return (
    <div className="flex flex-col">
      <PlaybackBar />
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
