"use client";

import { useEffect, useRef } from "react";
import type { Material, Mesh, Texture } from "three";

type Props = {
  /** Path to the animated model in /public. */
  src?: string;
  /** Skin texture in /public, e.g. "/models/textures/cyborg-feminine.png".
   *  The model has no texture of its own; without this it uses `color`. */
  skin?: string;
  /** Solid body colour, used only when no skin is given. */
  color?: string;
  /** Wave again when the pointer enters the character. */
  waveOnHover?: boolean;
  className?: string;
};

/**
 * Low-poly character that waves once when it appears, then rests with its
 * arms down. Plays the "Wave" clip baked into character-medium-wave.glb.
 * Renders only while the animation runs, so an idle panel costs nothing.
 * Respects prefers-reduced-motion by showing a still, mid-wave pose.
 */
export default function WavingCharacter({
  src = "/models/character/animations/wave.glb",
  skin,
  color = "#f2a33a",
  waveOnHover = true,
  className = "",
}: Props) {
  const mountRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;
    let disposed = false;
    let cleanup = () => {};

    (async () => {
      // Loaded on the client only; keeps three.js out of the server bundle.
      const THREE = await import("three");
      const { GLTFLoader } = await import("three/examples/jsm/loaders/GLTFLoader.js");
      if (disposed) return;

      const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.domElement.style.display = "block";
      mount.appendChild(renderer.domElement);

      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
      scene.add(new THREE.HemisphereLight(0xffffff, 0x8899aa, 1.6));
      const sun = new THREE.DirectionalLight(0xffffff, 1.8);
      sun.position.set(2, 4, 5);
      scene.add(sun);

      const gltf = await new GLTFLoader().loadAsync(src);
      if (disposed) {
        renderer.dispose();
        renderer.domElement.remove();
        return;
      }
      const model = gltf.scene;
      let map: Texture | null = null;
      if (skin) {
        map = await new THREE.TextureLoader().loadAsync(skin);
        map.flipY = false; // glTF UVs start at the top-left, three's default is bottom-left
        map.colorSpace = THREE.SRGBColorSpace; // the PNG holds display colours
        if (disposed) {
          map.dispose();
          renderer.dispose();
          renderer.domElement.remove();
          return;
        }
      }
      const material = new THREE.MeshStandardMaterial({
        map,
        color: map ? 0xffffff : new THREE.Color(color),
        roughness: 0.75,
      });
      model.traverse((obj) => {
        const mesh = obj as Mesh;
        if (mesh.isMesh) {
          (mesh.material as Material).dispose();
          mesh.material = material;
          mesh.frustumCulled = false; // skinned bounds don't follow the raised arm
        }
      });
      scene.add(model);

      // Frame the character from the knees-to-raised-hand range of the wave.
      const box = new THREE.Box3().setFromObject(model);
      const height = box.max.y - box.min.y;
      const target = new THREE.Vector3(-0.15 * height, box.min.y + height * 0.55, 0);
      const fitHeight = height * 1.22; // room for the raised hand
      const distance = fitHeight / 2 / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
      camera.position.set(target.x, target.y, distance);
      camera.lookAt(target);

      const mixer = new THREE.AnimationMixer(model);
      const clip = THREE.AnimationClip.findByName(gltf.animations, "Wave");
      if (!clip) throw new Error(`no "Wave" animation in ${src}`);
      const action = mixer.clipAction(clip);
      action.setLoop(THREE.LoopOnce, 1);
      action.clampWhenFinished = true;

      let frame = 0;
      let last = performance.now();
      const render = () => renderer.render(scene, camera);
      const tick = () => {
        const now = performance.now();
        mixer.update((now - last) / 1000);
        last = now;
        render();
        frame = action.isRunning() ? requestAnimationFrame(tick) : 0;
      };

      const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      const wave = () => {
        if (reduceMotion || frame) return;
        action.reset().play();
        last = performance.now();
        frame = requestAnimationFrame(tick);
      };

      const resize = () => {
        const { clientWidth: w, clientHeight: h } = mount;
        if (!w || !h) return;
        renderer.setSize(w, h, false);
        renderer.domElement.style.width = "100%";
        renderer.domElement.style.height = "100%";
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        if (!frame) render();
      };
      const observer = new ResizeObserver(resize);
      observer.observe(mount);
      resize();

      if (reduceMotion) {
        action.play();
        mixer.setTime(0.9); // hand raised, held still
        render();
      } else {
        // Wave when the panel first scrolls into view, not before.
        const seen = new IntersectionObserver((entries) => {
          if (entries.some((e) => e.isIntersecting)) {
            seen.disconnect();
            wave();
          }
        });
        seen.observe(mount);
        cleanup = () => seen.disconnect();
      }

      if (waveOnHover) mount.addEventListener("pointerenter", wave);

      const previous = cleanup;
      cleanup = () => {
        previous();
        cancelAnimationFrame(frame);
        observer.disconnect();
        mount.removeEventListener("pointerenter", wave);
        mixer.stopAllAction();
        model.traverse((obj) => {
          const mesh = obj as Mesh;
          if (mesh.isMesh) mesh.geometry.dispose();
        });
        material.dispose();
        map?.dispose();
        renderer.dispose();
        renderer.domElement.remove();
      };
    })().catch((err) => {
      // A missing model or no WebGL should never break the panel.
      console.warn("WavingCharacter: not shown", err);
    });

    return () => {
      disposed = true;
      cleanup();
    };
  }, [src, skin, color, waveOnHover]);

  return (
    <div
      ref={mountRef}
      role="img"
      aria-label="A character waving hello"
      className={className}
    />
  );
}