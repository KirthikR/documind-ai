# DocuMind AI — frontend

Next.js (App Router) + TypeScript + Tailwind CSS. See the root [README](../README.md) for setup,
configuration and the browser-vs-container networking rules.

- `src/lib/api.ts` — the only module that calls the backend.
- `src/lib/types.ts` — hand-maintained mirrors of backend Pydantic schemas.
- `NEXT_PUBLIC_API_BASE_URL` — browser-reachable backend URL, inlined at build time. Not a secret;
  never put secrets in `NEXT_PUBLIC_*`.

```bash
npm ci && npm run dev        # http://localhost:3000
npm run lint && npx tsc --noEmit && npm run build
```
