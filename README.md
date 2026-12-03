# Portfolio 3.0
React, Tailwind, Framer Motion, Three.js, FastAPI, LangChain BM25 retrieval and Groq. The project diagrams are conceptual, not screenshots. No invented model metrics. Resume download is not enabled because no current PDF was supplied.

## Local setup
Node 18+ and Python 3.11 recommended. Run `npm install`, then `npm run dev`. In a second terminal run `python3 -m venv .venv`, `source .venv/bin/activate`, `pip install -r requirements.txt`, `cp .env.example .env`, fill in GROQ_API_KEY locally, and run `uvicorn api.index:app --reload --port 8000`. Vite proxies API calls. Never put the key in a VITE_ variable or commit .env.

## Vercel
Push this folder to a new GitHub repository. Import into Vercel, choose Vite, build `npm run build`, output `dist`. Set GROQ_API_KEY and optionally GROQ_MODEL in project environment variables, deploy. The included rewrite targets the Python FastAPI function. Verify /api/health and chat after deployment. If Python function hosting fails, host FastAPI separately and configure a same-origin proxy or approved CORS and VITE_API_URL. The local per-process rate limiter is only a basic safeguard; use a shared rate limiter and provider spend limits before public launch. Chat sends questions and selected public facts to Groq; do not submit personal information. Retrieval is lexical BM25, not vector embeddings, to keep serverless cold starts smaller.

## Personalize
Edit src/main.jsx and api/index.py together. Add actual screenshots, measured evaluation metrics, and a current resume PDF before adding a download link. Check all external links. No deployment has been performed by the assistant.

## Version 4 updates
Includes recruiter summary, public resume download, full-screen neural background, expanded skills and education, and a local lexical cosine similarity playground. The deployed resume matcher opens externally. Churn and sentiment inference are not bundled. The resume PDF contains personal contact information; remove or redact it before public deployment if desired. The AI assistant requires a server-side GROQ_API_KEY and uses BM25 retrieval. Production deployment and browser testing remain to be completed. Do not commit .env.

## Version 5 additions
- Three.js metallic torus-knot sculpture replaces the neural network. Reduced-motion users receive a static rendering.
- Three curated pinned projects plus a paginated live gallery of all public GitHub repositories, including forks and archived repositories. GitHub's unauthenticated API can be rate limited; a retry and profile link are provided.
- Repository statistics, search, language filters and sorting. No GitHub token required.
- Resume download in header and hero. The supplied resume contains a phone number; review before public deployment.
- Existing assistant, lexical similarity experiment and recruiter mode retained. Real churn and sentiment inference and actual project screenshots still require assets and hosting.
