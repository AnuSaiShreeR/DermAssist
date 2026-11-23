# DermAssist web interface

A React (Vite) frontend and a FastAPI backend that wrap the existing pipeline. The backend imports the model,
Grad-CAM and decision-layer code from the repo's `src/` folder and loads the weights from `models/`, so no code or
model files are copied here. Generated Grad-CAM images go to `outputs/web/` in the repo root.

```
DermAssist/
├── src/  models/  outputs/  ...      # existing project (unchanged)
└── web-setup/
    ├── backend/    app.py, requirements.txt
    └── frontend/   index.html, package.json, src/
```

## Run (two terminals, starting from the repo root)

Backend:
```
cd web-setup/backend
pip install -r requirements.txt
python -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

Frontend (Node.js 22.12 or newer):
```
cd web-setup/frontend
npm ci
npm run dev
```

Open http://localhost:5173. API docs are at http://localhost:8000/docs and the health check is at
http://localhost:8000/api/health. If the frontend should call a different API address, copy `.env.example` to `.env`
and edit `VITE_API_URL`. Model files must be real files (run `git lfs pull` if they are tiny pointer files).

## Deploy for free

Frontend (static, free): push the repo to GitHub, import it in Vercel (or Netlify), set the root directory to
`web-setup/frontend`, and add the environment variable `VITE_API_URL` = your backend address (no trailing slash).

Backend (Docker, built from the repo root with `web-setup/Dockerfile`):

- Render: New > Web Service > your repo > Runtime Docker, Dockerfile path `web-setup/Dockerfile`, instance type Free.
  Add `CORS_ORIGINS` = your Vercel address. The free instance has 512 MB RAM and sleeps after 15 minutes idle.
- Google Cloud Run (needs a billing account, free within its monthly quota): copy `web-setup/Dockerfile` to the repo
  root as `Dockerfile`, then from the repo root run
  `gcloud run deploy dermassist-api --source . --memory 2Gi --allow-unauthenticated --set-env-vars CORS_ORIGINS=https://your-app.vercel.app`

Research prototype, not a medical device.
