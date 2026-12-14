# langgraph-pdf-extractor

A document-intelligence pipeline built as a [LangGraph](https://langchain-ai.github.io/langgraph/) state machine. It processes PDFs through PyMuPDF image conversion, preprocessing, page classification, chunking, ColBERT indexing, and precision extraction — with skip/retry logic so expensive steps are only run when needed.

The heavy parts (GPU, ColBERT, PyMuPDF, LLM calls) are mocked so the graph runs without any special hardware. Each node has a comment showing where your real code goes.

## Graph flow

```
START → check_index → router ─ "skip" ──► load_chunks ──────────────────────┐
                              └ "index" ─► pdf_to_images → preprocess → classify
                                             → chunk → index_colbert ────────┴► retrieve
retrieve → extract → route_after_extract
             ├─ error, retries < 3 ─► wait_retry ─► retrieve
             └─ otherwise ──────────► finish → END
(an error in any index-path node goes straight to finish)
```

## Files

| File | Purpose |
|------|---------|
| `app.py` | LangGraph pipeline: mock PDF → images → preprocess → classify → chunk → index_colbert → retrieve → extract, with skip and retry |
| `LICENSE` | MIT License |
| `README.md` | This file |

## Requirements

- Python 3.8+
- [`langgraph`](https://pypi.org/project/langgraph/)

Install:

```bash
pip install langgraph
```

## Run

```powershell
python app.py
```

## What each node does

| Node | Real step to plug in |
|------|----------------------|
| `check_index` | Hash the PDF bytes; check if `patient_id:doc_id:hash` is already indexed |
| `pdf_to_images` | `fitz.open(pdf_path)` → page pixmaps via PyMuPDF |
| `preprocess` | Grayscale, reshape, resize (e.g. OpenCV) |
| `classify` | Your page classifier → `medication` / `lab` / `vitals` |
| `chunk` | `RecursiveCharacterTextSplitter(chunk_size=100)` per page |
| `index_colbert` | Build / update the ColBERT index for the chunks |
| `retrieve` | ColBERT search, top-k per category |
| `extract` | Precision LLM prompt → structured JSON |
| `wait_retry` | Wait, then re-queue (production: ~2 min with jitter, or push to Redis) |
| `finish` | Return `success` or `failed:<error>` |

## Behavior by run

| Run | What it demonstrates |
|-----|----------------------|
| `new document` | Full index path; extract fails once, waits, retries, succeeds |
| `same document again` | **Skip** — index-path nodes bypassed; only `retrieve` + `extract` run; skip is logged |
| `force_reprocess` | Overrides skip, rebuilds the index |
| `extract always fails` | Hits the retry limit (3) and ends with `failed:` status; index stays saved |

## For Redis / background workers

Run the graph inside each worker job with `thread_id=doc_id`. Replace `time.sleep` in `wait_retry` with a delayed re-queue so a worker isn't blocked. With multiple workers, guard against two workers indexing the same document at once — use a lock on `index_key` so only one does the expensive work.

## License

MIT. See [LICENSE](LICENSE).
