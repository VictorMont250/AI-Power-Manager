"use client";

import { Canvas, useFrame } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { usePlayback } from "@/state/playback";
import type { HouseState } from "@/types/simulation";
import House from "./House";
import Sky from "./Sky";

/**
 * HARD PART 3: the clock. Playback time only moves when something calls tick,
 * and the render loop is the natural caller.
 */
function PlaybackDriver() {
  useFrame((_, delta) => usePlayback.getState().tick(delta));
  return null;
}

type Props = { state: HouseState | undefined };

export default function Scene({ state }: Props) {
  return (
    // The canvas fills its parent, so the PARENT needs a height (for example h-[70vh]).
    <div className="h-full w-full">
      <Canvas shadows camera={{ position: [0, 16, 0.01], fov: 40 }}>
        <PlaybackDriver />
        <Sky timestamp={state?.simulation.timestamp} />
        {state && <House state={state} />}
        <OrbitControls
          enableDamping
          maxPolarAngle={Math.PI / 2.2} // stay above the ground
          minDistance={6}
          maxDistance={30}
        />
      </Canvas>
    </div>
  );
}
