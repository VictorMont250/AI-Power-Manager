"use client";

import PlayControls from "./PlayControls";
import ScenarioPicker from "./ScenarioPicker";

/** Kept for compatibility: picker on top, play controls under it. The new screens use SimulatorView. */
export default function PlaybackBar() {
  return (
    <div className="flex flex-col">
      <ScenarioPicker />
      <PlayControls />
    </div>
  );
}
