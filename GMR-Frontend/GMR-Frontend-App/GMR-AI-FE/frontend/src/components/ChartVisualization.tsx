import React, { useMemo } from "react";
import ReactApexChart from "react-apexcharts";
import type { AIChartSpec } from "../api/client";
import { buildChartOptions, buildChartSeries, chartCategories, resolveKind } from "./chartOptions";

interface ChartVisualizationProps {
  chart: AIChartSpec;
  height?: number;
  /** Called with the clicked bar/slice's category so the caller can turn a
   * click into a scoped follow-up question. Omit to render read-only. */
  onPointClick?: (label: string) => void;
}

// All option/series construction lives in ./chartOptions so it stays a pure
// function of the backend payload and can be exercised against the real
// ApexCharts library in a test (see scripts/verify-charts.mjs).
export const ChartVisualization: React.FC<ChartVisualizationProps> = ({
  chart,
  height = 320,
  onPointClick,
}) => {
  const layout = useMemo(() => resolveKind(chart.type), [chart.type]);
  const series = useMemo(() => buildChartSeries(chart, layout), [chart, layout]);
  const options = useMemo(
    () => buildChartOptions(chart, layout, onPointClick),
    [chart, layout, onPointClick]
  );

  if (!chartCategories(chart).length || !chart.y?.length) {
    return <div className="table-empty">No data for this chart.</div>;
  }

  return (
    <div className={onPointClick ? "chart-clickable" : undefined}>
      <ReactApexChart
        options={options}
        series={series}
        type={layout.kind}
        height={height}
        width="100%"
      />
    </div>
  );
};
