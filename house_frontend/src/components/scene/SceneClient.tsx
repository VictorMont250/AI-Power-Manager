"use client";

import dynamic from "next/dynamic";

// The canvas needs the browser, so it is never rendered on the server.
// This wrapper has to be a Client Component: ssr:false is not allowed in a Server Component.
const Scene = dynamic(() => import("./Scene"), { ssr: false });

export default Scene;
