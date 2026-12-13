import { useEffect, useState } from "react";

// Categorical palette for the clusters: eight hues in a fixed order, each with its own
// step for the light and the dark surface.  On a scatter plot every pair of clusters can
// end up side by side, and eight hues alone are not distinguishable for every reader, so a
// cluster is identified by hue AND marker shape (and always named in the legend).
const SERIES_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];
const SERIES_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];
export const SHAPES = ["circle", "square", "diamond", "triangle-up", "triangle-down", "cross", "pentagon", "star"] as const;
export type Shape = (typeof SHAPES)[number];
export const MAX_TOPICS = SERIES_LIGHT.length;

export interface Theme {
  dark: boolean;
  series: string[];
  surface: string;
  text: string;
  textSecondary: string;
  grid: string;
  neutral: string;   // unclustered documents
  good: string;
  accent: string;
}

const LIGHT: Theme = {
  dark: false, series: SERIES_LIGHT, surface: "#ffffff", text: "#191919", textSecondary: "#666666",
  grid: "#e7e7e7", neutral: "#b4b8bf", good: "#0aac23", accent: "#257de0",
};
const DARK: Theme = {
  dark: true, series: SERIES_DARK, surface: "#191919", text: "#efefef", textSecondary: "#9c9c9c",
  grid: "#303030", neutral: "#5b5f66", good: "#0aac23", accent: "#338ced",
};

/** Follows the colour scheme of the operating system. */
export function useTheme(): Theme {
  const query = "(prefers-color-scheme: dark)";
  const [dark, setDark] = useState(() => window.matchMedia(query).matches);
  useEffect(() => {
    const media = window.matchMedia(query);
    const onChange = (event: MediaQueryListEvent) => setDark(event.matches);
    media.addEventListener("change", onChange);
    return () => media.removeEventListener("change", onChange);
  }, []);
  return dark ? DARK : LIGHT;
}

/** Colour and shape of a topic; topic -1 (unclustered) and anything past the palette are neutral. */
export function topicStyle(theme: Theme, topicId: number): { color: string; shape: Shape } {
  if (topicId < 0 || topicId >= MAX_TOPICS) return { color: theme.neutral, shape: "circle" };
  return { color: theme.series[topicId], shape: SHAPES[topicId] };
}

function polygon(n: number, r: number, rotation: number): string {
  const pts = [];
  for (let i = 0; i < n; i++) {
    const a = rotation + (2 * Math.PI * i) / n;
    pts.push(`${(6 + r * Math.cos(a)).toFixed(2)},${(6 + r * Math.sin(a)).toFixed(2)}`);
  }
  return pts.join(" ");
}

function star(): string {
  const pts = [];
  for (let i = 0; i < 10; i++) {
    const r = i % 2 === 0 ? 6 : 2.6;
    const a = -Math.PI / 2 + (Math.PI * i) / 5;
    pts.push(`${(6 + r * Math.cos(a)).toFixed(2)},${(6 + r * Math.sin(a)).toFixed(2)}`);
  }
  return pts.join(" ");
}

/** The same marker the topic map uses, as a small inline SVG (legend, result cards). */
export function ShapeSwatch({ shape, color, size = 12 }: { shape: Shape; color: string; size?: number }) {
  let mark;
  switch (shape) {
    case "square": mark = <rect x="1.2" y="1.2" width="9.6" height="9.6" rx="1" />; break;
    case "diamond": mark = <polygon points={polygon(4, 5.8, 0)} />; break;
    case "triangle-up": mark = <polygon points="6,0.8 11.6,10.6 0.4,10.6" />; break;
    case "triangle-down": mark = <polygon points="6,11.2 11.6,1.4 0.4,1.4" />; break;
    case "cross": mark = <path d="M4.2 0.8h3.6v3.4h3.4v3.6H7.8v3.4H4.2V7.8H0.8V4.2h3.4z" />; break;
    case "pentagon": mark = <polygon points={polygon(5, 5.8, -Math.PI / 2)} />; break;
    case "star": mark = <polygon points={star()} />; break;
    default: mark = <circle cx="6" cy="6" r="5" />;
  }
  return (
    <svg className="swatch" width={size} height={size} viewBox="0 0 12 12" fill={color} aria-hidden="true">
      {mark}
    </svg>
  );
}
