"use client";

import PlayControls from "./PlayControls";
import ScenarioPicker from "./ScenarioPicker";

/** The /demo toolbar: picker on top, play controls under it. */
export default function PlaybackBar() {
  return (
    <div className="flex flex-col">
      <ScenarioPicker />
      <PlayControls />
    </div>
  );
}
