# Member Messages QA

**A lightweight Question Answering API built with FastAPI**  
that answers natural-language questions (like “When is Layla planning her trip to London?”)  
using messages fetched live from the [November7 public API](https://november7-730026606190.europe-west1.run.app/docs).

### 🔍 Example Queries

| Question | Example Answer |
|-----------|----------------|
| “When is Layla planning her trip to London?” | `Likely date: 2025-06-03T00:00:00+00:00 (from 'Secure a dinner reservation at Le Bernardin for my family of five.' by Layla Kawaguchi)` |
| “How many cars does Vikram Desai have?” | `Closest match: 'Arrange a Gulfstream for a quick trip to Dubai next Friday.' (by Vikram Desai)` |
| “What are Amira’s favorite restaurants?” | `Book a villa in Santorini for the first week of December.` |

---

### ⚙️ Features
- **Automatic Data Sync** – Fetches all `/messages` pages from the November7 API  
- **Natural-Language QA** – TF-IDF + cosine similarity for semantic matching  
- **Entity Detection** – Fuzzy name matching & date/number extraction  
- **REST API** – `/ask`, `/peek`, `/health`, `/refresh` endpoints  
- **Deployable Anywhere** – Works on Render, Railway, or Google Cloud Run via Docker

---


## Quickstart (local)


```bash
python -m venv .venv && source .venv/bin/activate # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```


Open: http://127.0.0.1:8000/health


Peek data: http://127.0.0.1:8000/peek


Ask: http://127.0.0.1:8000/ask?q=How%20many%20cars%20does%20Vikram%20Desai%20have?


> Tip (Windows PowerShell):
> ```powershell
> curl http://127.0.0.1:8000/peek | ConvertFrom-Json | ConvertTo-Json -Depth 10
> ```

---

## Example

```http
GET /ask?q=When%20is%20Layla%20planning%20her%20trip%20to%20London?
-> {"answer": "Likely date: 2025-06-03T00:00:00+00:00 (from 'Secure a dinner reservation at Le Bernardin for my family of five.' by Layla Kawaguchi)."}
```


> The service retrieves semantically similar messages for a question and uses light heuristics to extract dates, numbers, or restaurant names. If no precise fact is found, it returns the most relevant snippet so product can decide how to render it.
