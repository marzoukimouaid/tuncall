# Dashboard

React + Vite + TypeScript + Tailwind (D-60a). A landing page at `#/` with a demo player and the benchmark numbers (D-60j), then the dashboard: call list (`#/calls`; search, filters, sort and export in `src/filters.ts`, kept in the URL so Analytics bars link to it, D-60n), upload, call view and analytics. The landing demo and the call view share one transcript player (`src/Player.tsx`; word times on real calls estimated in `src/words.ts`, D-60k). Dark-first theme with a light mode; colours are CSS tokens in `src/index.css` and fonts are self-hosted (D-60i).

```bash
npm ci
npm run dev        # http://localhost:5173, proxies the API on 127.0.0.1:8000
npm run build      # type-check, then dist/ (the API serves it at /)
```

The public site (tuncall.mouaid.tech) is this build on Vercel with no API: `vercel.json` rewrites the API paths to `public/demo/`, a snapshot of the read-only API saved by `scripts/snapshot_demo.sh`. Re-run it when the sample calls change.
