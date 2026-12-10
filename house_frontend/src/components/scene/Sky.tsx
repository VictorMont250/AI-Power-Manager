"use client";

import { useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { MathUtils } from "three";
import type { DirectionalLight, Color, AmbientLight } from "three";

/** Local hour (0 to 24) read straight from the ISO string, which already has the local time. */
export function hourOf(timestamp: string | undefined): number {
  if (!timestamp) return 12;
  return Number(timestamp.slice(11, 13)) + Number(timestamp.slice(14, 16)) / 60;
}

/**
 * Sun, ambient light and sky colour from the time of day.
 * HARD PART 2: values jump once per step, so every target is eased with
 * MathUtils.damp inside useFrame. Without it the light pops each hour.
 */
export default function Sky({ timestamp }: { timestamp: string | undefined }) {
  const sun = useRef<DirectionalLight>(null);
  const ambient = useRef<AmbientLight>(null);
  const scene = useThree((s) => s.scene);

  useFrame((_, delta) => {
    const hour = hourOf(timestamp);
    // 0 at 6:00 and 18:00, 1 at noon, negative at night
    const height = Math.sin(((hour - 6) / 12) * Math.PI);
    const day = MathUtils.clamp(height * 2, 0, 1);

    if (sun.current) {
      const angle = ((hour - 6) / 12) * Math.PI; // east to west across the sky
      sun.current.position.set(Math.cos(angle) * 12, Math.max(height, 0.05) * 12, 4);
      sun.current.intensity = MathUtils.damp(sun.current.intensity, day * 2.2, 3, delta);
    }
    if (ambient.current) {
      ambient.current.intensity = MathUtils.damp(ambient.current.intensity, 0.25 + day * 0.45, 3, delta);
    }
    // Sky colour: dark blue at night, light blue by day.
    const bg = scene.background as Color | null;
    if (bg) {
      bg.r = MathUtils.damp(bg.r, 0.04 + day * 0.5, 3, delta);
      bg.g = MathUtils.damp(bg.g, 0.06 + day * 0.7, 3, delta);
      bg.b = MathUtils.damp(bg.b, 0.12 + day * 0.85, 3, delta);
    }
  });

  return (
    <>
      <color attach="background" args={["#0a0f1e"]} />
      <ambientLight ref={ambient} intensity={0.3} />
      <directionalLight
        ref={sun}
        castShadow
        intensity={0}
        shadow-mapSize={[1024, 1024]}
        shadow-camera-left={-10}
        shadow-camera-right={10}
        shadow-camera-top={10}
        shadow-camera-bottom={-10}
      />
    </>
  );
}
