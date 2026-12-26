# EVidence

Ask about recalls and owner complaints for five EVs, using public US NHTSA records. Every statement shows the record it came from. It is being extended into a troubleshooting agent: see the [implementation plan](docs/IMPLEMENTATION_PLAN.md).

**Cars covered:** Hyundai Ioniq 5 and Ioniq 5 N, Tesla Model 3, Chevrolet Bolt EV and Bolt EUV.

## Set up
You need Python 3.10+, Node.js 20+, a Postgres database with pgvector (such as Neon) and a Groq API key.

1. Copy `.env.example` to `.env` and fill in `DATABASE_URL` and `GROQ_API_KEY`.
2. From the project folder:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e "./api[dev]"
cd api; ..\.venv\Scripts\alembic.exe upgrade head; cd ..
cd web; npm install; cd ..
```

3. Load the records, then build the search table (run both from the project folder):

```powershell
.venv\Scripts\python.exe -m ev_finder.cli sync
.venv\Scripts\python.exe -m ev_finder.cli index
```

## Keep the data current
- `sync` loads complaints and recalls for every covered car. It finds the names NHTSA files each car under, and reports a problem if a car that had records suddenly returns none. Add `--car "Model 3"` to limit it.
- `index` updates search for new or changed records and removes leftovers.
- `load-files --bulletins <zip> <zip> --investigations <zip>` loads NHTSA's [bulletin](https://www.nhtsa.gov/nhtsa-datasets-and-apis) and investigation files. Give every bulletin zip each time.
- `coverage` compares the database with what NHTSA returned.

All four write to or read the database in `.env`.

## Run
Use two terminals, then open http://localhost:3000.

```powershell
.venv\Scripts\python.exe -m uvicorn ev_finder.main:app --port 8000
```

```powershell
cd web; npm run dev
```

## Test
```powershell
cd api; ..\.venv\Scripts\python.exe -m pytest
```

Tests start their own temporary database. They never use the one in `.env` and never call the AI service. Accuracy checks are described in [evals/README.md](evals/README.md).

## Layout
| Folder | Contents |
|---|---|
| `api/` | FastAPI service, data loader, search, answer checks |
| `web/` | Next.js interface |
| `evals/` | Accuracy test sets and saved results |
| `docs/` | Plan and original project brief |
