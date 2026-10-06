# Spreadsheet Intelligence Agent — Frontend

This is the frontend for the Spreadsheet Intelligence Agent — a Vite + React + TypeScript single-page app used to visualize insights and charts.

## Quick start

- Install dependencies:

```bash
npm install
```

- Run development server:

```bash
npm run dev
```

- Build for production:

```bash
npm run build
```

- Preview production build locally:

```bash
npm run preview
```

## Available scripts

- `dev` — start Vite dev server (`vite`).
- `build` — run `tsc -b` and `vite build`.
- `preview` — preview the production build (`vite preview`).
- `lint` — run `oxlint`.
- `verify:charts` — run the chart verification script (`node scripts/verify-charts.mjs`).

## Project structure

- `index.html` — HTML entry.
- `src/main.tsx` — app bootstrap.
- `src/App.tsx` — main application component.
- `src/components/` — UI components (charts, cards, modals, etc.).
- `src/api/client.ts` — API client.
- `scripts/verify-charts.mjs` — helper script for verifying charts.

## Tech stack

- Vite
- React 19
- TypeScript
- ApexCharts

## Notes

- Node version: use a recent Node.js LTS (18+ recommended).
- If you use an editor workspace, consider enabling recommended extensions and TypeScript tooling.

## Where to look

- Main entry: [src/main.tsx](src/main.tsx)
- App UI: [src/App.tsx](src/App.tsx)
- Components: [src/components/](src/components/)

If you want, I can add a development `CONTRIBUTING.md` or example env file next.
# React + TypeScript + Vite

This template provides a minimal setup to get React working in Vite with HMR and some Oxlint rules.

Currently, two official plugins are available:

- [@vitejs/plugin-react](https://github.com/vitejs/vite-plugin-react/blob/main/packages/plugin-react) uses [Oxc](https://oxc.rs)
- [@vitejs/plugin-react-swc](https://github.com/vitejs/vite-plugin-react/blob/main/packages/plugin-react-swc) uses [SWC](https://swc.rs/)

## React Compiler

The React Compiler is not enabled on this template because of its impact on dev & build performances. To add it, see [this documentation](https://react.dev/learn/react-compiler/installation).

## Expanding the Oxlint configuration

If you are developing a production application, we recommend enabling type-aware lint rules by installing `oxlint-tsgolint` and editing `.oxlintrc.json`:

```json
{
  "$schema": "./node_modules/oxlint/configuration_schema.json",
  "plugins": ["react", "typescript", "oxc"],
  "options": {
    "typeAware": true
  },
  "rules": {
    "react/rules-of-hooks": "error",
    "react/only-export-components": ["warn", { "allowConstantExport": true }]
  }
}
```

See the [Oxlint rules documentation](https://oxc.rs/docs/guide/usage/linter/rules) for the full list of rules and categories.
