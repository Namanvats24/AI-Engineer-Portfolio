<div align="center">

# Portfolio

**My personal portfolio: an interactive 3D hero, an AI assistant that answers questions about my work, and a live gallery of my GitHub repositories.**

<br>

<a href="https://naman-vats-portfolio.vercel.app/">
  <img src="https://img.shields.io/badge/🚀_Live_Site-Open_Portfolio-bd93f9?style=for-the-badge&labelColor=282a36" alt="Live Site" />
</a>

<br><br>

<img src="https://img.shields.io/badge/React-20232A?style=flat-square&logo=react&logoColor=61DAFB" alt="React" />
<img src="https://img.shields.io/badge/Tailwind_CSS-06B6D4?style=flat-square&logo=tailwindcss&logoColor=white" alt="Tailwind CSS" />
<img src="https://img.shields.io/badge/Three.js-000000?style=flat-square&logo=three.js&logoColor=white" alt="Three.js" />
<img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
<img src="https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white" alt="LangChain" />
<img src="https://img.shields.io/badge/Groq-F55036?style=flat-square" alt="Groq" />

</div>

---

## 🔗 Live Site

👉 **https://naman-vats-portfolio.vercel.app/**

## ✨ Features

- **3D hero:** a metallic Three.js torus-knot sculpture. Visitors who prefer reduced motion get a static rendering.
- **AI assistant:** a chat that answers questions about my projects and background using BM25 retrieval over curated public facts and a Groq-hosted LLM.
- **Recruiter summary:** a quick overview of skills, projects and education.
- **Projects:** three curated pinned projects plus a paginated live gallery of all my public GitHub repositories, with statistics, search, language filters and sorting. No GitHub token is needed.
- **Similarity playground:** a small in-browser experiment that compares two texts with lexical cosine similarity.
- **Resume download** in the header and hero.
- Skills and education sections.

## 🛠️ Tech Stack

- **Frontend:** React, Vite, Tailwind CSS, Framer Motion, Three.js
- **Backend:** FastAPI (Python)
- **Retrieval:** LangChain with BM25 (lexical search, not vector embeddings, to keep serverless cold starts small)
- **LLM:** Groq
- **Hosting:** Vercel

## 💻 Run Locally

Node 18+ and Python 3.11 are recommended.

```bash
git clone https://github.com/Namanvats24/AI-Engineer-Portfolio.git
cd AI-Engineer-Portfolio
```

**Frontend**
```bash
npm install
npm run dev
```

**Backend** (in a second terminal)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```
Open `.env` and set `GROQ_API_KEY`, then start the API:
```bash
uvicorn api.index:app --reload --port 8000
```

Vite proxies API calls to the backend. Never put the key in a `VITE_` variable and never commit `.env`.

## 🚀 Deploy on Vercel

1. Push this folder to a GitHub repository and import it into Vercel.
2. Choose the **Vite** preset, build command `npm run build`, output directory `dist`.
3. Add `GROQ_API_KEY` (and optionally `GROQ_MODEL`) under **Environment Variables**.
4. Deploy, then check `/api/health` and try the chat.

The included rewrite points to the Python FastAPI function. If Python function hosting fails, host FastAPI separately and use a same-origin proxy, or configure CORS and `VITE_API_URL`.

## 🔒 Security and Privacy

- The Groq key stays server-side only.
- The built-in rate limiter is per process, so it is only a basic safeguard. A shared rate limiter and provider spend limits are recommended.
- Chat sends questions and selected public facts to Groq. Please don't submit personal information.
- The GitHub gallery uses the unauthenticated GitHub API, which can be rate limited. A retry button and a profile link are provided.

## ⚠️ Current Limitations

- Project diagrams are conceptual illustrations, not screenshots.
- The Resume/JD Matcher opens in a new tab. The churn and sentiment models are not bundled into this site.
- No model metrics are shown, because none have been published yet.

## 🗺️ Roadmap

- [x] 3D hero, AI assistant, recruiter summary and GitHub gallery
- [x] Resume download
- [x] Deployed on Vercel
- [ ] Add real project screenshots
- [ ] Add measured evaluation metrics for the models
- [ ] Add a shared rate limiter for the assistant

## 🛠️ Customize

Edit `src/main.jsx` and `api/index.py` together so the site and the assistant's facts stay in sync.

## 👤 Author

**Naman Vats**

[![GitHub](https://img.shields.io/badge/GitHub-Namanvats24-bd93f9?style=flat-square&logo=github&logoColor=white&labelColor=282a36)](https://github.com/Namanvats24)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Naman_Vats-ff79c6?style=flat-square&logo=linkedin&logoColor=white&labelColor=282a36)](https://www.linkedin.com/in/naman-vats-191954340)

---

<p align="center">⭐ If you like this project, give it a star! ⭐</p>
