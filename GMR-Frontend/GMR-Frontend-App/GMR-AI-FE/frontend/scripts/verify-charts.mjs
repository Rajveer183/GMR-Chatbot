/**
 * Regression checks on the ApexCharts options this app builds.
 *
 * WHAT THIS COVERS, and why it exists: the bug it guards against is invisible
 * to TypeScript and to `vite build`. ApexCharts merges our options over its
 * own defaults and then reads several paths unconditionally --
 * `config.markers.size`, `config.xaxis.title.text`, `config.yaxis[0].title.text`,
 * `config.chart.events`. A key that is *present with the value `undefined`*
 * REPLACES the library's default rather than leaving it in place, so it becomes
 * a hard TypeError at render time. That is exactly how "Cannot read properties
 * of undefined (reading 'size')" shipped while every static check passed.
 *
 * It also checks the second rule this app runs on: a unit is displayed only when
 * the backend actually detected one, never guessed.
 *
 * WHAT THIS DOES NOT COVER: it does not render. ApexCharts draws through svg.js,
 * which needs SVG layout that jsdom does not implement ("SVG2 is not a
 * function"), so a real paint can only be verified in a browser.
 *
 * Run with:  npm run verify:charts
 */
import { execFileSync } from "node:child_process";
import { pathToFileURL } from "node:url";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

// --- Compile the pure options module to plain JS ----------------------------
const outDir = path.join(os.tmpdir(), "spreadsheet-agent-chartcheck");
fs.rmSync(outDir, { recursive: true, force: true });

// Invoked through node + the local tsc entry point rather than `npx`, because
// spawning a .cmd shim on Windows fails with EINVAL unless a shell is used.
try {
  execFileSync(
    process.execPath,
    [
      path.join("node_modules", "typescript", "bin", "tsc"),
      "--ignoreConfig",
      "src/components/chartOptions.ts", "src/utils/formatters.ts",
      "--outDir", outDir,
      "--module", "esnext", "--moduleResolution", "bundler",
      "--target", "es2022", "--skipLibCheck",
    ],
    { cwd: process.cwd(), stdio: "pipe" }
  );
} catch {
  // tsc exits non-zero over `import.meta.env` in the (type-only) api/client
  // import, which does not affect the emitted chartOptions.js. A genuinely
  // missing emit is caught by the existsSync check below instead.
}

// `moduleResolution: bundler` emits extensionless relative imports, which Node's
// ESM loader will not resolve. Add the extension back.
for (const file of fs.globSync("**/*.js", { cwd: outDir })) {
  const full = path.join(outDir, file);
  fs.writeFileSync(
    full,
    fs.readFileSync(full, "utf8").replace(/(from\s+")(\.[^"]*?)(")/g, (_m, a, spec, c) =>
      path.extname(spec) ? `${a}${spec}${c}` : `${a}${spec}.js${c}`
    )
  );
}

const compiled = path.join(outDir, "components", "chartOptions.js");
if (!fs.existsSync(compiled)) {
  console.error(`compile produced no chartOptions.js at ${compiled}`);
  process.exit(2);
}

const { buildChartOptions, buildChartSeries, resolveKind } = await import(
  pathToFileURL(compiled).href
);

// --- Payloads mirroring what backend/agent/shape.py actually produces ------
const CASES = [
  {
    name: "bar, no unit (the common generic-spreadsheet case)",
    chart: {
      id: "primary_chart", title: "Gross Weight by Depot Name", type: "bar",
      x: ["Bhopal", "Ranipet", "Jhansi", "Trichy", "Haridwar"],
      y: [5102.75, 4210.5, 3320.1, 2980.25, 1880.4],
    },
  },
  {
    name: "bar, detected unit",
    chart: {
      id: "primary_chart", title: "Revenue by Unit", type: "bar",
      x: ["A", "B", "C"], y: [10, 20, 30], unit: "Rs/Cr",
    },
  },
  {
    name: "horizontal_bar, >8 long category names",
    chart: {
      id: "primary_chart", title: "Revenue by Project", type: "horizontal_bar",
      x: Array.from({ length: 12 }, (_, i) => `TSGENCO 5X800 MW YADADRI TPS UNIT ${i + 1}`),
      y: Array.from({ length: 12 }, (_, i) => (i + 1) * 137.5),
    },
  },
  {
    name: "horizontal_bar, detected unit",
    chart: {
      id: "c", title: "Dues by Customer", type: "horizontal_bar",
      x: ["A", "B"], y: [3, 9], unit: "lakh",
    },
  },
  {
    name: "stacked_bar, multi-series",
    chart: {
      id: "primary_chart", title: "Dues by Unit", type: "stacked_bar",
      x: ["A", "B"], y: [0, 0],
      series: [
        { name: "Billed", data: [10, 20] },
        { name: "Unbilled", data: [5, 7] },
      ],
    },
  },
  { name: "pie", chart: { id: "c", title: "Share", type: "pie", x: ["A", "B", "C"], y: [1, 2, 3] } },
  { name: "donut", chart: { id: "c", title: "Share", type: "donut", x: ["A", "B"], y: [4, 6] } },
  { name: "line", chart: { id: "c", title: "Trend", type: "line", x: ["Jan", "Feb"], y: [1, 5] } },
  {
    name: "heatmap (unsupported upstream -> must degrade to bar)",
    chart: { id: "c", title: "H", type: "heatmap", x: ["A", "B"], y: [1, 2] },
  },
  { name: "single category", chart: { id: "c", title: "One", type: "bar", x: ["Only"], y: [42] } },
  {
    name: "zero / negative values",
    chart: { id: "c", title: "Net", type: "bar", x: ["A", "B", "C"], y: [0, -12.5, 8] },
  },
];

/** Every path in the object tree whose value is literally `undefined`. */
function undefinedPaths(node, prefix = "") {
  const out = [];
  if (node === null || typeof node !== "object") return out;
  if (typeof node === "function") return out;
  const entries = Array.isArray(node)
    ? node.map((v, i) => [`[${i}]`, v])
    : Object.entries(node);
  for (const [key, value] of entries) {
    const at = Array.isArray(node) ? `${prefix}${key}` : prefix ? `${prefix}.${key}` : key;
    if (value === undefined) out.push(at);
    else if (typeof value === "object") out.push(...undefinedPaths(value, at));
  }
  return out;
}

// Paths ApexCharts dereferences without guarding. Each must be either wholly
// absent (so the library default survives the merge) or fully populated.
const UNGUARDED = [
  { path: ["markers", "size"], required: true },
  { path: ["xaxis", "title", "text"], required: false },
  { path: ["yaxis", "title", "text"], required: false },
  { path: ["chart", "events"], required: false },
];

function checkUnguarded(options, problems) {
  for (const { path: keys, required } of UNGUARDED) {
    let node = options;
    for (let i = 0; i < keys.length; i += 1) {
      const key = keys[i];
      const present = node !== null && typeof node === "object" && key in node;
      if (!present) {
        if (i === 0 && required) problems.push(`"${keys.join(".")}" is missing (must always be set)`);
        // A parent that is absent entirely is fine: the default survives.
        node = undefined;
        break;
      }
      node = node[key];
      if (node === undefined) {
        problems.push(`"${keys.slice(0, i + 1).join(".")}" is present but undefined`);
        break;
      }
    }
  }
}

let failures = 0;
for (const { name, chart } of CASES) {
  for (const clickable of [false, true]) {
    const label = `${name}${clickable ? " [drilldown]" : ""}`;
    const problems = [];
    try {
      const layout = resolveKind(chart.type);
      const options = buildChartOptions(chart, layout, clickable ? () => {} : undefined);
      const series = buildChartSeries(chart, layout);
      const isCircular = layout.kind === "pie" || layout.kind === "donut";

      // 1. The defect class: no option key may be present-but-undefined.
      for (const at of undefinedPaths(options)) {
        problems.push(`option "${at}" is present but undefined`);
      }

      // 2. The specific paths ApexCharts reads without guarding.
      checkUnguarded(options, problems);

      // 3. Drilldown wiring is present exactly when a handler was supplied.
      const hasEvents = typeof options.chart?.events?.dataPointSelection === "function";
      if (hasEvents !== clickable) {
        problems.push(`chart.events.dataPointSelection ${hasEvents ? "set" : "absent"} but handler ${clickable ? "was" : "was not"} supplied`);
      }

      // 4. Series shape matches the chart kind, and carries finite numbers only.
      if (isCircular) {
        if (!Array.isArray(series) || series.some((v) => typeof v !== "number" || !Number.isFinite(v))) {
          problems.push("circular chart series must be a flat array of finite numbers");
        }
      } else {
        if (!Array.isArray(series) || series.some((s) => !s || !Array.isArray(s.data))) {
          problems.push("axis chart series must be [{name, data}]");
        } else if (series.some((s) => s.data.some((v) => typeof v !== "number" || !Number.isFinite(v)))) {
          problems.push("series data contains a non-finite value");
        }
      }

      // 5. Values reach the chart unmodified.
      if (!isCircular && !layout.stacked) {
        const sent = series[0].data;
        if (sent.length !== chart.y.length || sent.some((v, i) => v !== chart.y[i])) {
          problems.push(`series data was altered: ${JSON.stringify(sent)} vs backend ${JSON.stringify(chart.y)}`);
        }
      }

      // 6. Units are shown only when the backend detected one -- the "Rs/Cr on
      //    everything" regression. With no unit, no rendered value text may
      //    contain letters, and no axis may carry a unit title.
      const valueText = options.tooltip?.y?.formatter?.(1234.5);
      if (typeof valueText !== "string") {
        problems.push("tooltip.y.formatter did not return a string");
      } else if (chart.unit) {
        if (!valueText.endsWith(chart.unit)) {
          problems.push(`tooltip value ${JSON.stringify(valueText)} dropped the backend unit ${JSON.stringify(chart.unit)}`);
        }
      } else {
        if (/[A-Za-z]/.test(valueText)) {
          problems.push(`tooltip value ${JSON.stringify(valueText)} invented a unit for a unit-less measure`);
        }
        if (options.xaxis?.title || options.yaxis?.title) {
          problems.push("an axis title was set for a measure with no detected unit");
        }
      }

      // 7. Category labels are never dropped: axis ticks may be shortened, but
      //    the tooltip must be able to show the full name.
      if (!isCircular && !layout.horizontal) {
        const full = options.tooltip?.x?.formatter?.("", { dataPointIndex: 0 });
        if (full !== String(chart.x[0])) {
          problems.push(`tooltip x label ${JSON.stringify(full)} != full category ${JSON.stringify(chart.x[0])}`);
        }
      }
    } catch (err) {
      problems.push(`threw: ${err?.message ?? err}`);
    }

    if (problems.length) {
      failures += 1;
      console.log(`  FAIL  ${label}`);
      for (const p of problems) console.log(`          - ${p}`);
    } else {
      console.log(`  ok    ${label}`);
    }
  }
}

console.log(
  failures === 0
    ? `\nAll ${CASES.length * 2} option cases pass. (Options only -- a real paint needs a browser.)`
    : `\n${failures} case(s) failed.`
);
process.exit(failures === 0 ? 0 : 1);
