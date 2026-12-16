import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  /* config options here */
  cacheComponents: true,
  // `npm run dev` at the repo root sets this to the Mac's LAN IP so a phone can load dev assets.
  allowedDevOrigins: process.env.PULSE_DEV_HOST ? [process.env.PULSE_DEV_HOST] : [],
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
