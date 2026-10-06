/**
 * ApexCharts option/series construction for an `AIChartSpec`.
 *
 * Kept separate from the React component so it is a pure function of the
 * backend's chart payload, and can be executed directly against the real
 * ApexCharts library in a test without mounting a component tree.
 *
 * Two rules govern everything here:
 *
 * 1. No figure is derived. Values, labels and units come from the backend
 *    exactly as sent; a unit is shown only when the backend detected one.
 * 2. No option key is ever set to `undefined`. ApexCharts merges these options
 *    over its defaults and then reads several paths unconditionally --
 *    `config.markers.size`, `config.xaxis.title.text`,
 *    `config.yaxis[0].title.text`, `config.chart.events`. A key that is present
 *    with the value `undefined` REPLACES the library default instead of leaving
 *    it in place, which is a hard TypeError at render time, not a silent
 *    fallback. Optional options are spread in conditionally so the key is
 *    absent entirely when it does not apply.
 */
import type { ApexOptions } from "apexcharts";
import type { AIChartSpec } from "../api/client";
import { formatChartValue } from "../utils/formatters";

// Fixed ramp, so the same chart renders in the same colours across re-renders
// and across repeated queries. The first six match this app's own brand chart
// tokens (frontend/src/styles/theme.css --chart-1..6) rather than a generic
// imported palette, so a chart drawn here reads as part of the same product
// as the rest of the dashboard; the rest extend that same accessibility-
// audited categorical palette (smart-meter-theme.md dataviz tokens) for the
// rare chart with more than six series.
export const SERIES_COLORS = [
  "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
  "#4a3aa7", "#e34948", "#0b3c6d", "#5a9bee",
];

// Matches --text-muted / --border (theme.css) -- the same muted tone
// already used for every other secondary label in the app.
const AXIS_LABEL_COLOR = "#64748b";
const GRID_COLOR = "#e2e8f0";

// Category names in real spreadsheets run long ("TSGENCO 5X800 MW YADADRI TPS,
// NALGONDA DISTT TELANGANA"). Axis ticks are shortened to stay readable; the
// tooltip always shows the untruncated name, so nothing is actually hidden.
const MAX_CATEGORY_CHARS = 18;
const MAX_SIDE_CATEGORY_CHARS = 26;

export type ApexKind = "bar" | "pie" | "donut" | "line";

export interface ChartLayout {
  kind: ApexKind;
  horizontal: boolean;
  stacked: boolean;
}

function truncate(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

function safeNumber(value: unknown): number {
  const num = typeof value === "number" ? value : Number(value);
  return Number.isFinite(num) ? num : 0;
}

/** Backend chart type -> ApexCharts kind plus layout flags. */
export function resolveKind(type: AIChartSpec["type"]): ChartLayout {
  switch (type) {
    case "horizontal_bar":
      return { kind: "bar", horizontal: true, stacked: false };
    case "stacked_bar":
      return { kind: "bar", horizontal: false, stacked: true };
    case "pie":
      return { kind: "pie", horizontal: false, stacked: false };
    case "donut":
      return { kind: "donut", horizontal: false, stacked: false };
    case "line":
      return { kind: "line", horizontal: false, stacked: false };
    // "bar" and "heatmap" both land here. The backend does not currently emit
    // heatmap (backend/agent/shape.py only builds bar/horizontal_bar) and it
    // would need a different data shape, so it degrades to a bar chart rather
    // than rendering blank.
    default:
      return { kind: "bar", horizontal: false, stacked: false };
  }
}

export function chartCategories(chart: AIChartSpec): string[] {
  return (chart.x ?? []).map((x) => String(x ?? ""));
}

/**
 * Series payload. Circular charts take a flat number[]; axis charts take
 * named series. Values pass through untouched -- they are already the
 * backend's computed figures.
 */
export function buildChartSeries(
  chart: AIChartSpec,
  layout: ChartLayout
): number[] | { name: string; data: number[] }[] {
  const isCircular = layout.kind === "pie" || layout.kind === "donut";
  if (isCircular) return (chart.y ?? []).map(safeNumber);
  if (layout.stacked && chart.series?.length) {
    return chart.series.map((s) => ({
      name: s.name,
      data: (s.data ?? []).map(safeNumber),
    }));
  }
  return [{ name: chart.title, data: (chart.y ?? []).map(safeNumber) }];
}

export function buildChartOptions(
  chart: AIChartSpec,
  layout: ChartLayout,
  onPointClick?: (label: string) => void
): ApexOptions {
  const { kind, horizontal, stacked } = layout;
  const isCircular = kind === "pie" || kind === "donut";
  const categories = chartCategories(chart);
  const unit = chart.unit || undefined;

  const base: ApexOptions = {
    chart: {
      type: kind,
      stacked,
      toolbar: { show: false },
      fontFamily: "inherit",
      animations: {
        enabled: true,
        easing: "easeinout",
        speed: 650,
        animateGradually: { enabled: true, delay: 110 },
        dynamicAnimation: { enabled: true, speed: 350 },
      },
      ...(onPointClick
        ? {
            events: {
              dataPointSelection: (_event: unknown, _ctx: unknown, config: any) => {
                const index = config?.dataPointIndex ?? -1;
                const label = categories[index];
                if (label) onPointClick(label);
              },
            },
          }
        : {}),
    },
    colors: SERIES_COLORS,
    // Always a real object: size 0 means "no point markers", which is what bar
    // and pie charts want, while keeping `config.markers.size` readable.
    markers: { size: kind === "line" ? 4 : 0, strokeWidth: 0 },
    legend: {
      show: isCircular || stacked,
      position: "bottom",
      fontSize: "13px",
      labels: { colors: AXIS_LABEL_COLOR },
    },
    noData: { text: "No data for this chart." },
  };

  if (isCircular) {
    return {
      ...base,
      labels: categories,
      dataLabels: {
        enabled: true,
        // Deliberately the plotted value, not ApexCharts' default
        // share-of-total percentage: a percentage is a figure the backend never
        // computed, and in this app every number originates there.
        formatter: (_percent: number, opts: any) => {
          const raw = opts?.w?.config?.series?.[opts?.seriesIndex];
          return typeof raw === "number" ? formatChartValue(raw, unit) : "";
        },
        style: { fontSize: "12px" },
        dropShadow: { enabled: false },
      },
      plotOptions: {
        pie: {
          expandOnClick: false,
          donut: { size: kind === "donut" ? "58%" : "0%" },
        },
      },
      stroke: { width: 2, colors: ["#ffffff"] },
      tooltip: {
        y: { formatter: (val: number) => formatChartValue(val, unit) },
      },
    };
  }

  return {
    ...base,
    dataLabels: { enabled: false },
    plotOptions: {
      bar: {
        horizontal,
        borderRadius: 4,
        borderRadiusApplication: "end",
        columnWidth: categories.length > 8 ? "72%" : "46%",
      },
    },
    stroke: kind === "line" ? { width: 3, curve: "smooth" } : { width: 0 },
    grid: { borderColor: GRID_COLOR, strokeDashArray: 4 },
    tooltip: {
      // The value shown on hover is the backend's number with the unit the
      // backend detected -- and no unit at all when it detected none. The
      // previous implementation appended a hardcoded " Rs/Cr" to every tooltip
      // regardless of what the column actually measured.
      y: { formatter: (val: number) => formatChartValue(val, unit) },
      // Full category name on hover, however short the axis tick was cut. Only
      // meaningful on a vertical category axis; with horizontal bars the
      // categories already sit on the y axis and Apex labels them directly.
      ...(horizontal
        ? {}
        : {
            x: {
              formatter: (_value: string, opts: any) =>
                categories[opts?.dataPointIndex ?? 0] ?? "",
            },
          }),
    },
    xaxis: {
      categories,
      // With horizontal bars ApexCharts swaps the axes: the x axis becomes the
      // value axis and the y axis carries the categories.
      labels: {
        style: { colors: AXIS_LABEL_COLOR, fontSize: "12px" },
        rotate: horizontal ? 0 : -20,
        rotateAlways: !horizontal && categories.length > 4,
        trim: false,
        hideOverlappingLabels: false,
        formatter: horizontal
          ? (value: string) => formatChartValue(safeNumber(value), unit)
          : (value: string) => truncate(String(value ?? ""), MAX_CATEGORY_CHARS),
      },
      axisTicks: { show: !horizontal },
      // Only label an axis with a unit the backend actually detected. This read
      // "Amount (Rs/Cr)" whenever the unit was absent -- the normal case for a
      // generic spreadsheet -- so record counts and quantities were labelled as
      // rupee-crore amounts.
      ...(horizontal && unit
        ? { title: { text: unit, style: { color: AXIS_LABEL_COLOR } } }
        : {}),
    },
    yaxis: {
      labels: {
        style: { colors: AXIS_LABEL_COLOR, fontSize: "12px" },
        formatter: horizontal
          ? (value: any) => truncate(String(value ?? ""), MAX_SIDE_CATEGORY_CHARS)
          : (value: number) => formatChartValue(value, unit),
      },
      ...(!horizontal && unit
        ? { title: { text: unit, style: { color: AXIS_LABEL_COLOR } } }
        : {}),
    },
  };
}
