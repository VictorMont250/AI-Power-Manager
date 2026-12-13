"use client";

import { useGLTF } from "@react-three/drei";
import { useLayoutEffect, useMemo } from "react";
import { Box3, Mesh, MeshStandardMaterial, Vector3, type Material } from "three";

/**
 * How big to draw a model. The file's own size does not matter, because we measure it:
 *  - { longest: 2 }       scale evenly so its longest side is 2 m (furniture)
 *  - { box: [w, h, d] }   stretch to exactly this box in metres
 *  - { scale: [x, y, z] } multiply the file's own size (1 = as modelled; wall pieces use this)
 */
export type Fit =
  | { longest: number }
  | { box: [number, number, number] }
  | { scale: [number, number, number] };

type Props = {
  url: string;
  fit: Fit;
  position?: [number, number, number];
  yaw?: number; // turn around the vertical axis, in radians
  lift?: number; // raise off the floor, in metres (for things sitting on a table)
  glow?: boolean; // only for lamps: true lights the lamp up. Leave out for everything else.
};

const GLOW = "#ffd27a";

/** Loads a .glb, measures it, scales it to `fit`, and stands it on the floor, centred. */
export default function Model({ url, fit, position = [0, 0, 0], yaw = 0, lift = 0, glow }: Props) {
  const { scene } = useGLTF(url);
  const isLamp = glow !== undefined;
  const fitKey =
    "longest" in fit ? `l${fit.longest}` : "box" in fit ? `b${fit.box.join(",")}` : `s${fit.scale.join(",")}`;

  const placed = useMemo(() => {
    const root = scene.clone(true);
    // Lamps get their own copy of each material so one lamp lighting up does not light them all.
    if (isLamp) {
      root.traverse((o) => {
        const mesh = o as Mesh;
        if (!mesh.isMesh) return;
        mesh.material = Array.isArray(mesh.material)
          ? mesh.material.map((m: Material) => m.clone())
          : mesh.material.clone();
      });
    }
    const box = new Box3().setFromObject(root);
    const size = box.getSize(new Vector3());
    const center = box.getCenter(new Vector3());
    const scale: [number, number, number] =
      "longest" in fit
        ? (() => {
            const k = fit.longest / Math.max(size.x, size.y, size.z);
            return [k, k, k];
          })()
        : "box" in fit
          ? [fit.box[0] / size.x, fit.box[1] / size.y, fit.box[2] / size.z]
          : fit.scale;
    return { root, scale, offset: [-center.x, -box.min.y, -center.z] as [number, number, number] };
    // `fit` is a plain object that changes identity every render, so fitKey stands in for it.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scene, fitKey, isLamp]);

  useLayoutEffect(() => {
    placed.root.traverse((o) => {
      const mesh = o as Mesh;
      if (mesh.isMesh) {
        mesh.castShadow = true;
        mesh.receiveShadow = true;
      }
    });
  }, [placed]);

  useLayoutEffect(() => {
    if (!isLamp) return;
    placed.root.traverse((o) => {
      const mesh = o as Mesh;
      if (!mesh.isMesh) return;
      const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const m of materials) {
        if (m instanceof MeshStandardMaterial) {
          m.emissive.set(glow ? GLOW : "#000000");
          m.emissiveIntensity = glow ? 0.9 : 0;
        }
      }
    });
  }, [placed, glow, isLamp]);

  return (
    <group position={[position[0], position[1] + lift, position[2]]} rotation-y={yaw}>
      <group scale={placed.scale}>
        <primitive object={placed.root} position={placed.offset} />
      </group>
    </group>
  );
}
