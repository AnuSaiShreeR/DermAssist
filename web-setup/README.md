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

Research prototype, not a medical device.
