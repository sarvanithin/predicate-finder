import type { NextConfig } from "next";

const config: NextConfig = {
  outputFileTracingIncludes: {
    "/api/search": ["./data/index.json.gz"],
  },
  poweredByHeader: false,
};

export default config;
