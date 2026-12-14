# pip install langgraph
import hashlib
import logging
import operator
import sys
import time
from typing import TypedDict, Optional, Annotated
from langgraph.graph import StateGraph, START, END

logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
log = logging.getLogger("pipeline")

STORE = {}                                   # mock ColBERT index: key -> {"chunks": [...]}
FAIL_TIMES = {"doc-1": 1, "doc-2": 99}       # simulate extract failures
CALLS = {}
MAX_RETRIES = 3
TOP_K = 2


class S(TypedDict, total=False):
    patient_id: str
    doc_id: str
    pdf_path: str
    force_reprocess: bool
    index_key: str
    already_indexed: bool
    images: list
    page_types: list
    chunks: list
    top_chunks: dict
    result: dict
    error: Optional[str]
    retries: int
    skip_log: Annotated[list, operator.add]   # reducer: append, never overwrite
    status: str


def safe(fn):                                 # catch errors into the state
    def wrapper(s):
        try:
            return fn(s)
        except Exception as e:
            print(f"[{fn.__name__}] ERROR {e}")
            return {"error": f"{fn.__name__}: {e}"}
    wrapper.__name__ = fn.__name__
    return wrapper


# ---------- skip check ----------
def check_index(s):
    h = hashlib.sha256(s["pdf_path"].encode()).hexdigest()[:8]   # real: hash the file bytes
    key = f"{s['patient_id']}:{s['doc_id']}:{h}"
    found = key in STORE
    print(f"[check_index] already_indexed={found}")
    return {"index_key": key, "already_indexed": found}


def router(s):
    if not s.get("force_reprocess") and s["already_indexed"]:
        return "skip"
    return "index"


def load_chunks(s):                           # skip path: reuse saved chunks, log it
    msg = f"SKIP: reused saved index for {s['patient_id']}/{s['doc_id']}"
    log.info(msg)
    return {"chunks": STORE[s["index_key"]]["chunks"], "skip_log": [msg]}


# ---------- index path (expensive) ----------
@safe
def pdf_to_images(s):
    # real: doc = fitz.open(s["pdf_path"]); [p.get_pixmap(dpi=200) for p in doc]
    print("[pdf_to_images] 3 pages")
    return {"images": ["img1", "img2", "img3"]}


@safe
def preprocess(s):
    # real: grayscale, reshape, resize with OpenCV
    print("[preprocess] grayscale + resize")
    return {"images": [i + "_pre" for i in s["images"]]}


@safe
def classify(s):
    # real: your model labels each page medication / lab / vitals
    types = ["medication", "lab", "vitals"]
    print(f"[classify] {types}")
    return {"page_types": types}


@safe
def chunk(s):
    # real: RecursiveCharacterTextSplitter(chunk_size=100) on each page's text
    chunks = [{"page_type": t, "text": f"{t} chunk {i}"}
              for t in s["page_types"] for i in (1, 2)]
    print(f"[chunk] {len(chunks)} chunks")
    return {"chunks": chunks}


@safe
def index_colbert(s):
    # real: build or update the ColBERT index for these chunks
    STORE[s["index_key"]] = {"chunks": s["chunks"]}
    print(f"[index_colbert] {len(s['chunks'])} chunks indexed")
    return {}


# ---------- search + extract ----------
@safe
def retrieve(s):
    # real: ColBERT search, top-k per query ("medicines", "lab results", "vitals")
    chunks = STORE[s["index_key"]]["chunks"]
    top = {cat: [c["text"] for c in chunks if c["page_type"] == cat][:TOP_K]
           for cat in ("medication", "lab", "vitals")}
    print(f"[retrieve] top-{TOP_K} per category")
    return {"top_chunks": top}


def extract(s):
    doc = s["doc_id"]
    CALLS[doc] = CALLS.get(doc, 0) + 1
    n = CALLS[doc]
    try:
        if n <= FAIL_TIMES.get(doc, 0):
            raise TimeoutError("LLM timeout")        # or GPU OOM, JSON parse error
        print(f"[extract] call {n} ok")
        # real: precision prompt with s["top_chunks"] -> structured JSON
        return {"result": {
            "medication": [{"name": "Metformin", "dose": "500 mg"}],
            "lab": [{"test": "HbA1c", "value": "6.1%"}],
            "vitals": [{"bp": "130/85"}],
        }, "error": None}
    except Exception as e:
        print(f"[extract] call {n} failed: {e}")
        return {"error": str(e), "retries": s.get("retries", 0) + 1}


def route_after_extract(s):
    if s.get("error") and s["retries"] < MAX_RETRIES:
        return "wait_retry"
    return "finish"


def wait_retry(s):
    print(f"[wait_retry] retry {s['retries']}")
    time.sleep(0.1)          # production: ~2 min with jitter, or re-queue the job in Redis
    return {"error": None}


def finish(s):
    if s.get("error"):
        return {"status": f"failed: {s['error']}"}
    return {"status": "success"}


# ---------- wiring ----------
b = StateGraph(S)
for name, fn in [("check_index", check_index), ("load_chunks", load_chunks),
                 ("pdf_to_images", pdf_to_images), ("preprocess", preprocess),
                 ("classify", classify), ("chunk", chunk),
                 ("index_colbert", index_colbert), ("retrieve", retrieve),
                 ("extract", extract), ("wait_retry", wait_retry), ("finish", finish)]:
    b.add_node(name, fn)


def link(src, nxt):          # go to the next node, or to finish if this node set an error
    b.add_conditional_edges(
        src, lambda s: "finish" if s.get("error") else nxt,
        {nxt: nxt, "finish": "finish"})


b.add_edge(START, "check_index")
b.add_conditional_edges("check_index", router,
                        {"index": "pdf_to_images", "skip": "load_chunks"})
b.add_edge("load_chunks", "retrieve")
link("pdf_to_images", "preprocess")
link("preprocess", "classify")
link("classify", "chunk")
link("chunk", "index_colbert")
link("index_colbert", "retrieve")
link("retrieve", "extract")
b.add_conditional_edges("extract", route_after_extract,
                        {"wait_retry": "wait_retry", "finish": "finish"})
b.add_edge("wait_retry", "retrieve")         # retry: re-search, then extract again
b.add_edge("finish", END)
graph = b.compile()


def run(label, **kw):
    print(f"\n=== {label} ===")
    base = {"patient_id": "P1", "retries": 0, "skip_log": []}
    out = graph.invoke({**base, **kw})
    print({"status": out["status"], "retries": out["retries"], "skip_log": out["skip_log"]})


if __name__ == "__main__":
    run("1. new document, extract fails once", doc_id="doc-1", pdf_path="scan1.pdf")
    run("2. same document again", doc_id="doc-1", pdf_path="scan1.pdf")
    run("3. same document, force_reprocess", doc_id="doc-1", pdf_path="scan1.pdf", force_reprocess=True)
    run("4. extract always fails", doc_id="doc-2", pdf_path="scan2.pdf")
