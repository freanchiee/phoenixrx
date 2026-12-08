import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "PhoenixRx — Agentic Drug Repurposing Triage",
  description:
    "Closed-loop R&D triage: CellGemma in-silico perturbation prediction plus an evidence agent over Europe PMC, ClinicalTrials.gov, Open Targets and ChEMBL.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen font-sans antialiased">{children}</body>
    </html>
  );
}
