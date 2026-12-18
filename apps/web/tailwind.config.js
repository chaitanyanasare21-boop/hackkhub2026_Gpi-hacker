/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./benchmark.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: {
          950: "#070b14",
          900: "#0b1220",
          800: "#111a2e",
          700: "#1a2740",
          600: "#263858",
          500: "#3a5075",
          400: "#6b84a8",
          300: "#9fb2cc",
          200: "#c8d5e6",
          100: "#e8eef7",
        },
        accent: {
          predicted: "#7c5cff",
          observed: "#19c2a0",
          baseline: "#f2a33a",
          danger: "#ff5d6c",
          warning: "#ffcc4d",
        },
      },
      fontFamily: {
        mono: ["ui-monospace", "SFMono-Regular", "Menlo", "Consolas", "monospace"],
      },
    },
  },
  plugins: [],
};
