import {
  createContext,
  createElement,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";

export type Theme = "dark" | "light";

export interface WaveformPalette {
  bg: string;
  grid: string;
  zeroLine: string;
  rawTrace: string;
  filteredTrace: string;
  label: string;
  emptyText: string;
  attnSeparator: string;
  attnGradTop: string;
  attnGradBottom: string;
  attnStroke: string;
}

export interface RiskChartPalette {
  bg: string;
  border: string;
  thresholdLine: string;
  seriesLine: string;
  label: string;
}

export const CANVAS_PALETTES: Record<
  Theme,
  { waveform: WaveformPalette; riskChart: RiskChartPalette }
> = {
  dark: {
    waveform: {
      bg: "#0A0A0A",
      grid: "#1C1C1C",
      zeroLine: "#4A4A4A",
      rawTrace: "rgba(160, 160, 160, 0.55)",
      filteredTrace: "#F5F5F5",
      label: "#949494",
      emptyText: "#707070",
      attnSeparator: "#2A2A2A",
      attnGradTop: "rgba(232, 93, 4, 0.55)",
      attnGradBottom: "rgba(232, 93, 4, 0.05)",
      attnStroke: "rgba(255, 160, 80, 0.95)",
    },
    riskChart: {
      bg: "#141414",
      border: "#2A2A2A",
      thresholdLine: "#949494",
      seriesLine: "#FFFFFF",
      label: "#949494",
    },
  },
  light: {
    waveform: {
      bg: "#FFFFFF",
      grid: "#E6E9EF",
      zeroLine: "#949BA4",
      rawTrace: "rgba(115, 124, 136, 0.65)",
      filteredTrace: "#111315",
      label: "#525860",
      emptyText: "#6C757D",
      attnSeparator: "#CFD4DC",
      attnGradTop: "rgba(232, 93, 4, 0.38)",
      attnGradBottom: "rgba(232, 93, 4, 0.04)",
      attnStroke: "rgba(208, 72, 0, 0.95)",
    },
    riskChart: {
      bg: "#FFFFFF",
      border: "#CFD4DC",
      thresholdLine: "#525860",
      seriesLine: "#111315",
      label: "#525860",
    },
  },
};

const STORAGE_KEY = "cardioguard.theme";

interface ThemeContextValue {
  theme: Theme;
  setTheme: (theme: Theme) => void;
  toggleTheme: () => void;
}

const ThemeContext = createContext<ThemeContextValue | null>(null);

function readInitialTheme(): Theme {
  let theme: Theme = "dark";
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw === "light" || raw === "dark") {
      theme = raw;
    }
  } catch {
  }
  if (typeof document !== "undefined") {
    document.documentElement.dataset.theme = theme;
  }
  return theme;
}

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setThemeState] = useState<Theme>(() => readInitialTheme());

  const setTheme = useCallback((next: Theme) => {
    setThemeState(next);
    try {
      localStorage.setItem(STORAGE_KEY, next);
    } catch {
    }
  }, []);

  const toggleTheme = useCallback(() => {
    setThemeState((prev) => {
      const next: Theme = prev === "dark" ? "light" : "dark";
      try {
        localStorage.setItem(STORAGE_KEY, next);
      } catch {
      }
      return next;
    });
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  const value = useMemo(
    () => ({ theme, setTheme, toggleTheme }),
    [theme, setTheme, toggleTheme],
  );

  return createElement(ThemeContext.Provider, { value }, children);
}

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext);
  if (!ctx) throw new Error("useTheme must be used within ThemeProvider");
  return ctx;
}
