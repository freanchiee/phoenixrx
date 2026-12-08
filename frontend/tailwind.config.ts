import type { Config } from "tailwindcss";

export default {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "Inter", "sans-serif"],
        mono: ["ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
      },
      colors: {
        ink: { 950: "#07090f", 900: "#0b0f17", 800: "#121826", 700: "#1b2335", 600: "#2a3550" },
        ember: { 400: "#ff9f5a", 500: "#f97316", 600: "#ea580c" },
      },
      keyframes: {
        pulseDot: { "0%,100%": { opacity: "1" }, "50%": { opacity: "0.25" } },
        slideIn: { from: { opacity: "0", transform: "translateY(4px)" }, to: { opacity: "1", transform: "none" } },
      },
      animation: { pulseDot: "pulseDot 1.4s ease-in-out infinite", slideIn: "slideIn 180ms ease-out" },
    },
  },
  plugins: [],
} satisfies Config;
