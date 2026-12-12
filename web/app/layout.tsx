import type { Metadata, Viewport } from "next";
import { IBM_Plex_Mono, Public_Sans } from "next/font/google";
import "./globals.css";

const sans = Public_Sans({ subsets: ["latin"], variable: "--font-sans", display: "swap" });
const mono = IBM_Plex_Mono({ subsets: ["latin"], weight: ["400", "500", "600"], variable: "--font-mono", display: "swap" });

export const metadata: Metadata = {
  title: "Predicate Finder: FDA product codes and 510(k) predicates from a device description",
  description:
    "Describe a medical device and get ranked FDA product codes, device class, 21 CFR regulation, review panel, likely pathway and similar cleared 510(k)s, all traced to openFDA records.",
};

export const viewport: Viewport = { width: "device-width", initialScale: 1, themeColor: "#eef1f3" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${sans.variable} ${mono.variable}`}>
      <body>{children}</body>
    </html>
  );
}
