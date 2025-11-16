A tiny FastAPI service that ingests the public `GET /messages` dataset and exposes an `/ask` endpoint:


```http
GET /ask?q=When%20is%20Layla%20planning%20her%20trip%20to%20London?
-> {"answer": "Likely date: 2025-06-03T00:00:00+00:00 (from 'Secure a dinner reservation at Le Bernardin for my family of five.' by Layla Kawaguchi)."}
```


> The service retrieves semantically similar messages for a question and uses light heuristics to extract dates, numbers, or restaurant names. If no precise fact is found, it returns the most relevant snippet so product can decide how to render it.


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