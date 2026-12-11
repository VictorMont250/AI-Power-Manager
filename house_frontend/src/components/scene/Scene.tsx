"use client";

import { useEffect, useRef } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { Vector3 } from "three";
import { usePlayback } from "@/state/playback";
import type { HouseState } from "@/types/simulation";
import House from "./House";
import Sky from "./Sky";

export type CameraView = "top" | "tilt";

// Where the camera sits for each view. "top" looks straight down (the plan view).
const VIEW_POSITIONS: Record<CameraView, Vector3> = {
  top: new Vector3(0.5, 16, 0.8), // a small z offset keeps the picture the right way round
  tilt: new Vector3(8.5, 11, 11),
};

/**
 * HARD PART 3: the clock. Playback time only moves when something calls tick,
 * and the render loop is the natural caller.
 */
function PlaybackDriver() {
  useFrame((_, delta) => usePlayback.getState().tick(delta));
  return null;
}

/**
 * Glides the camera to the chosen view, then lets go so orbiting still works.
 * It only moves the camera while a change of view is in progress.
 */
function CameraRig({ view }: { view: CameraView }) {
  const camera = useThree((s) => s.camera);
  const moving = useRef(false);

  useEffect(() => {
    moving.current = true;
  }, [view]);

  useFrame((_, delta) => {
    if (!moving.current) return;
    const goal = VIEW_POSITIONS[view];
    camera.position.lerp(goal, 1 - Math.exp(-6 * delta));
    camera.lookAt(0.5, 0, 0);
    if (camera.position.distanceTo(goal) < 0.05) moving.current = false;
  });
  return null;
}

type Props = { state: HouseState | undefined; view?: CameraView };

export default function Scene({ state, view = "top" }: Props) {
  return (
    // The canvas fills its parent, so the PARENT needs a height.
    <div className="h-full w-full">
      <Canvas shadows camera={{ position: VIEW_POSITIONS[view].toArray(), fov: 40 }}>
        <PlaybackDriver />
        <Sky timestamp={state?.simulation.timestamp} />
        {state && <House state={state} />}
        <CameraRig view={view} />
        <OrbitControls
          target={[0.5, 0, 0]}
          enableDamping
          maxPolarAngle={Math.PI / 2.2} // stay above the ground
          minDistance={6}
          maxDistance={30}
        />
      </Canvas>
    </div>
  );
}
