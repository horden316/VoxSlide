import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  async rewrites() {
    // Forward /api/* to the FastAPI backend so the browser stays same-origin
    // (no mixed content, no CORS). Docker: INTERNAL_API_URL=http://backend:8000
    // (set in docker-compose.yml); local dev defaults to localhost:8000.
    const api = process.env.INTERNAL_API_URL || "http://localhost:8000";
    return [{ source: "/api/:path*", destination: `${api}/api/:path*` }];
  },
};

export default nextConfig;