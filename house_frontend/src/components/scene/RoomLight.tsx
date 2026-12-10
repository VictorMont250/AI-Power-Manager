"use client";

import { useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { MathUtils } from "three";
import type { PointLight } from "three";

/** A room light that fades on and off instead of snapping. */
export default function RoomLight({ on }: { on: boolean }) {
  const light = useRef<PointLight>(null);
  useFrame((_, delta) => {
    if (light.current) {
      light.current.intensity = MathUtils.damp(light.current.intensity, on ? 30 : 0, 6, delta);
    }
  });
  return <pointLight ref={light} position={[0, 2, 0]} intensity={0} distance={7} color="#ffd9a0" />;
}
