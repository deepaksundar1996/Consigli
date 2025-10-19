
import os
import shutil
import base64
import hashlib
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from threading import RLock

from dotenv import load_dotenv
load_dotenv()  

import fitz 
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from openai import OpenAI
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

try:
    from langchain_community.vectorstores import FAISS  
except Exception:  
    from langchain.vectorstores import FAISS  


# CONFIGURATION

DATA_DIR = Path("./Data")
EXTRACTED_DIR = Path("./Extracted_data")   
IMAGES_DIR = Path("./Extracted_images")    
INDEX_DIR = Path("./faiss_index")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "15"))

# Image captioning + OCR controls
ENABLE_IMAGE_CAPTIONS = os.getenv("ENABLE_IMAGE_CAPTIONS", "1").lower() in {"1", "true", "yes"}
CAPTION_MODEL = os.getenv("CAPTION_MODEL", "gpt-4o")
CAPTION_MAX_TOKENS = int(os.getenv("CAPTION_MAX_TOKENS", "150"))
CAPTION_MAX_WORDS = int(os.getenv("CAPTION_MAX_WORDS", "80"))
CAPTION_MAX_IMAGES_PER_PAGE = int(os.getenv("CAPTION_MAX_IMAGES_PER_PAGE", "8")) 

ENABLE_IMAGE_OCR = os.getenv("ENABLE_IMAGE_OCR", "1").lower() in {"1","true","yes"}
OCR_LANG = os.getenv("OCR_LANG", "eng")
RENDER_PAGE_SNAPSHOTS = os.getenv("RENDER_PAGE_SNAPSHOTS", "1").lower() in {"1","true","yes"}
RENDER_DPI = int(os.getenv("RENDER_DPI", "300"))

# Conversation follow-ups
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "10")) 
CONDENSE_MODEL = os.getenv("CONDENSE_MODEL", os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1"))

# Default and allowed models (overridable via env)
MODEL_NAME = os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1")
ALLOWED_MODELS = [
    m.strip() for m in os.getenv(
        "ALLOWED_MODELS",
        "gpt-4o,gpt-4o-mini,gpt-4.1,gpt-4.1-mini,gpt-5"
    ).split(",") if m.strip()
]

FORCE_REINDEX = os.getenv("FORCE_REINDEX", "0").lower() in {"1", "true", "yes"}

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY is not set. Create a .env with OPENAI_API_KEY=sk-... and restart the app."
    )


# FASTAPI

app = FastAPI(title="Consigli RAG FastAPI (Data + images + captions + OCR + follow-ups)", version="1.9.0")

_vectorstore: Optional[FAISS] = None
_chain = None  
_docs_count = 0
_lock = RLock()

# Serve extracted images as static files
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static/images", StaticFiles(directory=str(IMAGES_DIR)), name="images")

# OpenAI client (captions + condenser)
client = OpenAI(api_key=OPENAI_API_KEY)

# Per-session chat history
_sessions: Dict[str, List[Dict[str, str]]] = {}
def get_history(session_id: str) -> List[Dict[str, str]]:
    return _sessions.get(session_id, [])
def add_turn(session_id: str, q: str, a: str) -> None:
    with _lock:
        hist = _sessions.get(session_id, [])
        hist.append({"q": q, "a": a})
        
        if len(hist) > MAX_HISTORY_TURNS:
            hist = hist[-MAX_HISTORY_TURNS:]
        _sessions[session_id] = hist
def reset_session(session_id: str) -> None:
    with _lock:
        _sessions[session_id] = []


# EXTRACTION PER PAGE


def _save_pixmap(pix: fitz.Pixmap, out_path: Path) -> None:
    
    try:
        if pix.n > 4:
            pix = fitz.Pixmap(fitz.csRGB, pix)
        pix.save(str(out_path))
    finally:
        if pix is not None:
            pix = None


def extract_all_pdfs(base_dir: Path = DATA_DIR, output_root: Path = EXTRACTED_DIR, images_root: Path = IMAGES_DIR) -> int:
   
   
    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    
    if images_root.exists():
        shutil.rmtree(images_root)
    images_root.mkdir(parents=True, exist_ok=True)

    pdf_count = 0
    for dirpath, _, filenames in os.walk(base_dir):
        for filename in filenames:
            if not filename.lower().endswith(".pdf"):
                continue
            pdf_count += 1
            pdf_path = Path(dirpath) / filename
            rel_parent = Path(dirpath).relative_to(base_dir) if Path(dirpath) != base_dir else Path()

            
            text_out_dir = output_root / rel_parent
            text_out_dir.mkdir(parents=True, exist_ok=True)
            img_out_dir = images_root / rel_parent / Path(filename).stem
            img_out_dir.mkdir(parents=True, exist_ok=True)

            doc = fitz.open(pdf_path)
            try:
                for i, page in enumerate(doc, start=1):
                    
                    text = page.get_text("text")
                    (text_out_dir / f"{pdf_path.stem}_p{i}.txt").write_text(text, encoding="utf-8")

                   
                    img_list = page.get_images(full=True)
                    kept = 0
                    for j, img in enumerate(img_list, start=1):
                        if kept >= CAPTION_MAX_IMAGES_PER_PAGE:
                            break
                        xref = img[0]
                        try:
                            pix = fitz.Pixmap(doc, xref)
                            
                            if pix.width * pix.height < 5000:
                                continue
                            out_path = img_out_dir / f"{pdf_path.stem}_p{i}_img{j}.png"
                            _save_pixmap(pix, out_path)
                            kept += 1
                        except Exception:
                            continue
            finally:
                doc.close()

    return pdf_count


def load_all_texts(base_dir: Path = EXTRACTED_DIR) -> List[Tuple[str, str, int]]:
   
    docs: List[Tuple[str, str, int]] = []
    if not base_dir.exists():
        return docs

    for root, _, files in os.walk(base_dir):
        for file in files:
            if not file.endswith(".txt"):
                continue
            p = Path(root) / file
            
            name = p.stem  
            
            if "_p" in name:
                try:
                    pg = int(name.split("_p")[-1])
                except ValueError:
                    pg = 1
                base_stem = name.split("_p")[0]
            else:
                base_stem, pg = name, 1

            
            rel_dir = Path(root).relative_to(base_dir)
            source_rel_pdf = (rel_dir / f"{base_stem}.pdf").as_posix()

            txt = p.read_text(encoding="utf-8")
            docs.append((txt, source_rel_pdf, pg))
    return docs


# IMAGE, CAPTIONING, OCR


def list_page_images(source_rel_pdf: str, page: Optional[int] = None) -> List[str]:
   
    safe_path = Path(source_rel_pdf)
    if safe_path.is_absolute() or ".." in safe_path.parts:
        return []

    rel_dir = safe_path.parent  
    stem = safe_path.stem       
    folder = IMAGES_DIR / rel_dir / stem
    if not folder.exists():
        return []

    results: List[str] = []
    if page is not None:
        glob_pat = f"{stem}_p{page}_img*.png"
        for p in sorted(folder.glob(glob_pat)):
            web_path = "/static/images/" + p.relative_to(IMAGES_DIR).as_posix()
            results.append(web_path)
    else:
        for p in sorted(folder.glob(f"{stem}_p*_img*.png")):
            web_path = "/static/images/" + p.relative_to(IMAGES_DIR).as_posix()
            results.append(web_path)
    return results


def page_images_b64(paths: List[str], max_images: int = 10, max_bytes: int = 4_000_000) -> List[Dict[str, str]]:
   
    out: List[Dict[str, str]] = []
    count = 0
    for web_path in paths:
        if not web_path.startswith("/static/images/"):
            continue
        fs_path = IMAGES_DIR / web_path.replace("/static/images/", "")
        if not fs_path.exists():
            continue
        try:
            data = fs_path.read_bytes()
            if len(data) > max_bytes:
                continue
            out.append({"path": web_path, "b64": base64.b64encode(data).decode("ascii")})
            count += 1
            if count >= max_images:
                break
        except Exception:
            continue
    return out


def _file_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def summarize_image_png(path: Path) -> str:
   
    try:
        b64 = _file_b64(path)
    except Exception:
        return "UNKNOWN"

    prompt = (
        "You are generating factual alt-text for an image or PDF figure. "
        "Describe what is visually present in ≤ 60 words. "
        "If text is illegible or the content is unclear, return ONLY 'UNKNOWN'. "
        "If the image shows objects with clear colors (e.g., a blue car), include that. "
        "Do not invent numeric values or trends—just describe visible elements."
    )

    try:
        resp = client.chat.completions.create(
            model=CAPTION_MODEL,
            messages=[
                {"role": "system", "content": "You produce concise, factual image captions."},
                {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ]},
            ],
            max_tokens=CAPTION_MAX_TOKENS,
            temperature=0,
        )
        text = (resp.choices[0].message.content or "").strip()
    except Exception:
        text = "UNKNOWN"

    if not text:
        return "UNKNOWN"
    if len(text.split()) > CAPTION_MAX_WORDS:
        text = " ".join(text.split()[:CAPTION_MAX_WORDS])
    return text



try:
    import pytesseract
    from PIL import Image
except Exception:
    pytesseract = None
    Image = None


def ocr_image_text(path: Path) -> str:
    if not ENABLE_IMAGE_OCR or pytesseract is None or Image is None:
        return ""
    try:
        img = Image.open(path)
        txt = pytesseract.image_to_string(img, lang=OCR_LANG)
        return (txt or "").strip()
    except Exception:
        return ""


def build_image_caption_docs() -> List[Tuple[str, str, int, dict]]:
   
    docs = []
    if not ENABLE_IMAGE_CAPTIONS or not IMAGES_DIR.exists():
        return docs

    for p in IMAGES_DIR.rglob("*.png"):
        parts = p.relative_to(IMAGES_DIR).parts
        if len(parts) < 2:
            continue
        pdf_stem = parts[-2]
        stem = p.stem
        page = 1
        if "_p" in stem:
            try:
                page = int(stem.split("_p")[1].split("_img")[0])
            except Exception:
                page = 1

        rel_dir = Path(*parts[:-2]) if len(parts) > 2 else Path()
        source_rel_pdf = (rel_dir / f"{pdf_stem}.pdf").as_posix()

        cache_file = p.with_suffix(".caption.txt")
        digest = ""
        try:
            img_bytes = p.read_bytes()
            digest = hashlib.md5(img_bytes).hexdigest()
        except Exception:
            pass

        if cache_file.exists():
            try:
                caption = cache_file.read_text(encoding="utf-8").strip()
            except Exception:
                caption = "UNKNOWN"
        else:
            caption = summarize_image_png(p)
            try:
                cache_file.write_text(caption, encoding="utf-8")
            except Exception:
                pass

        extra = {
            "image": "/static/images/" + p.relative_to(IMAGES_DIR).as_posix(),
            "kind": "image_caption",
            "caption_model": CAPTION_MODEL,
            "hash": digest,
            "ts": datetime.utcnow().isoformat() + "Z",
        }
        docs.append((caption, source_rel_pdf, page, extra))
    return docs


def build_image_ocr_docs() -> List[Tuple[str, str, int, dict]]:
    
    docs: List[Tuple[str, str, int, dict]] = []
    if not ENABLE_IMAGE_OCR or pytesseract is None or Image is None or not IMAGES_DIR.exists():
        return docs

    for p in IMAGES_DIR.rglob("*.png"):
        parts = p.relative_to(IMAGES_DIR).parts
        if len(parts) < 2:
            continue
        pdf_stem = parts[-2]
        stem = p.stem
        page = 1
        if "_p" in stem:
            try:
                page = int(stem.split("_p")[1].split("_img")[0])
            except Exception:
                page = 1

        rel_dir = Path(*parts[:-2]) if len(parts) > 2 else Path()
        source_rel_pdf = (rel_dir / f"{pdf_stem}.pdf").as_posix()

        txt = ocr_image_text(p)
        if not txt:
            continue

        extra = {
            "image": "/static/images/" + p.relative_to(IMAGES_DIR).as_posix(),
            "kind": "image_ocr",
            "ocr_lang": OCR_LANG,
        }
        docs.append((txt, source_rel_pdf, page, extra))
    return docs


def build_page_snapshot_docs() -> List[Tuple[str, str, int, dict]]:
    
    docs: List[Tuple[str, str, int, dict]] = []
    if not RENDER_PAGE_SNAPSHOTS or not ENABLE_IMAGE_OCR or pytesseract is None or Image is None:
        return docs
    for dirpath, _, filenames in os.walk(DATA_DIR):
        for filename in filenames:
            if not filename.lower().endswith(".pdf"):
                continue
            pdf_path = Path(dirpath) / filename
            rel_parent = Path(dirpath).relative_to(DATA_DIR) if Path(dirpath) != DATA_DIR else Path()
            try:
                doc = fitz.open(pdf_path)
                for i, page in enumerate(doc, start=1):
                    pix = page.get_pixmap(dpi=RENDER_DPI)
                    out_dir = IMAGES_DIR / rel_parent / Path(filename).stem
                    out_dir.mkdir(parents=True, exist_ok=True)
                    snap_path = out_dir / f"{pdf_path.stem}_p{i}_snapshot.png"
                    pix.save(str(snap_path))
                    ocr = ocr_image_text(snap_path)
                    if ocr:
                        extra = {
                            "image": "/static/images/" + snap_path.relative_to(IMAGES_DIR).as_posix(),
                            "kind": "image_ocr_page_snapshot",
                            "dpi": RENDER_DPI,
                        }
                        rel_pdf = (rel_parent / filename).as_posix()
                        docs.append((ocr, rel_pdf, i, extra))
                doc.close()
            except Exception:
                continue
    return docs


# VECTOR STORE


def build_vectorstore(documents: List[Tuple[str, str, int]]) -> FAISS:
   
    chunks = []

    # Text pages
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    for text, rel_pdf, page in documents:
        pieces = text_splitter.create_documents(
            [text], metadatas=[{"source": rel_pdf, "page": page, "kind": "page_text"}]
        )
        chunks.extend(pieces)

    # Image captions as small chunks
    if ENABLE_IMAGE_CAPTIONS:
        cap_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
        for caption, rel_pdf, page, extra in build_image_caption_docs():
            pieces = cap_splitter.create_documents(
                [caption], metadatas=[{"source": rel_pdf, "page": page, **extra}]
            )
            chunks.extend(pieces)

    # OCR on extracted page images
    if ENABLE_IMAGE_OCR:
        ocr_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        for ocr_text, rel_pdf, page, extra in build_image_ocr_docs():
            pieces = ocr_splitter.create_documents(
                [ocr_text], metadatas=[{"source": rel_pdf, "page": page, **extra}]
            )
            chunks.extend(pieces)

        # Opt: OCR full page snapshots
        if RENDER_PAGE_SNAPSHOTS:
            for ocr_text, rel_pdf, page, extra in build_page_snapshot_docs():
                pieces = ocr_splitter.create_documents(
                    [ocr_text], metadatas=[{"source": rel_pdf, "page": page, **extra}]
                )
                chunks.extend(pieces)

    embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY)
    return FAISS.from_documents(chunks, embeddings)


def save_index(vectorstore: FAISS, index_dir: Path = INDEX_DIR) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_dir))


def load_index(index_dir: Path = INDEX_DIR) -> Optional[FAISS]:
    if not index_dir.exists():
        return None
    try:
        embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY)
        return FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)
    except Exception:
        return None


# RAG CHAIN


def _prompt_template() -> PromptTemplate:
    template = """
You are an analyst specializing in the analysis of Annual Reports within the automotive sector. 
Your daily tasks involve extracting key financial metrics such as revenue, EBITDA, growth numbers, 
and conducting comparative analyses across different car companies, as well as comparing them to other sectors.


WARNING: IF YOU CANNOT FIND SOMETHING IN THE DOCUMENT, SAY "NOT PROVIDED IN THE DOCUMENT" (after rechecking).

For very generic questions, answer it like a common person.

Context:
{context}

Question:
{input}

Answer as clearly and concisely as possible. If multiple chunks conflict, prefer kind=page_text, then kind=image_ocr, then kind=image_caption:
"""
    return PromptTemplate(template=template, input_variables=["context", "input"])


def build_chain(vectorstore: FAISS, model: Optional[str] = None):
    chosen_model = (model or MODEL_NAME).strip()
    llm = ChatOpenAI(model=chosen_model, temperature=0, api_key=OPENAI_API_KEY)

    retriever = vectorstore.as_retriever(
        search_type="similarity", search_kwargs={"k": TOP_K}
    )

    prompt = _prompt_template()

    stuff_chain = create_stuff_documents_chain(llm, prompt)
    chain = create_retrieval_chain(retriever, stuff_chain)
    return chain



# QUESTION FOLLOW UP CONDENSE MODEL

def condense_question(session_id: str, user_q: str) -> str:
   
    hist = get_history(session_id)
    if not hist:
        return user_q.strip()

    
    parts = []
    for i, t in enumerate(hist[-MAX_HISTORY_TURNS:], 1):
        q = (t.get("q") or "").strip().replace("\n", " ")
        a = (t.get("a") or "").strip().replace("\n", " ")
        parts.append(f"{i}) Q: {q}\n   A: {a}")
    history_block = "\n".join(parts)

    prompt = (
        "You are a question re-writer for a Retrieval-Augmented QA system over corporate PDFs. "
        "Rewrite the user's follow-up as a single, fully-specified question that can be answered "
        "from the documents. Use the chat history strictly for resolving pronouns, references, "
        "and omitted entities/time ranges. Do not add facts that aren't implied by the history. "
        "Return ONLY the rewritten question."
    )
    try:
        resp = client.chat.completions.create(
            model=CONDENSE_MODEL,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"Chat history:\n{history_block}\n\nFollow-up: {user_q}\n\nStandalone question:"},
            ],
            max_tokens=128,
            temperature=0,
        )
        rewritten = (resp.choices[0].message.content or "").strip()
        return rewritten or user_q.strip()
    except Exception:
        return user_q.strip()


# LOAD INDEX


def build_or_load_index() -> None:

    global _vectorstore, _chain, _docs_count
    with _lock:
        if not FORCE_REINDEX:
            vs = load_index()
            if vs is not None:
                _vectorstore = vs
                _chain = build_chain(vs, model=MODEL_NAME)
                
                if EXTRACTED_DIR.exists():
                    seen = set()
                    for root, _, files in os.walk(EXTRACTED_DIR):
                        for f in files:
                            if f.endswith(".txt"):
                                name = f.rsplit("_p", 1)[0] if "_p" in f else f.rsplit(".", 1)[0]
                                rel = Path(root).relative_to(EXTRACTED_DIR) / f"{name}.pdf"
                                seen.add(rel.as_posix())
                    _docs_count = len(seen)
                return

        
        if not DATA_DIR.exists():
            raise RuntimeError(f"DATA_DIR not found: {DATA_DIR.resolve()}")
        pdf_count = extract_all_pdfs(DATA_DIR, EXTRACTED_DIR, IMAGES_DIR)
        docs = load_all_texts(EXTRACTED_DIR)
        if not docs:
            raise RuntimeError("No text extracted from PDFs in ./Data. Add PDFs and restart.")
        vs = build_vectorstore(docs)
        save_index(vs)
        _vectorstore = vs
        _chain = build_chain(vs, model=MODEL_NAME)
        _docs_count = pdf_count



# MODELS AND FASTAPI ROUTES

class AskRequest(BaseModel):
    question: str
    k: Optional[int] = None
    model: Optional[str] = None  
    include_images: Optional[bool] = True  
    inline_b64_images: Optional[bool] = False  
    max_inline_images: Optional[int] = 8
    session_id: Optional[str] = "default"
    reset_session: Optional[bool] = False


@app.on_event("startup")
def _startup():
    build_or_load_index()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "data_dir": str(DATA_DIR.resolve()),
        "indexed_pdfs": _docs_count,
        "default_model": MODEL_NAME,
        "models": ALLOWED_MODELS,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "top_k_default": TOP_K,
        "images_mount": "/static/images",
        "image_captions": ENABLE_IMAGE_CAPTIONS,
        "image_ocr": ENABLE_IMAGE_OCR,
        "render_page_snapshots": RENDER_PAGE_SNAPSHOTS,
        "caption_model": CAPTION_MODEL if ENABLE_IMAGE_CAPTIONS else None,
        "ocr_lang": OCR_LANG if ENABLE_IMAGE_OCR else None,
        "render_dpi": RENDER_DPI if RENDER_PAGE_SNAPSHOTS else None,
        "max_history_turns": MAX_HISTORY_TURNS,
        "condense_model": CONDENSE_MODEL,
    }


@app.post("/ask")
def ask(req: AskRequest):
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="Question is required.")
    session_id = (req.session_id or "default").strip()

    if req.reset_session:
        reset_session(session_id)

    # Select model with validation
    chosen_model = (req.model or MODEL_NAME).strip()
    if chosen_model not in ALLOWED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{chosen_model}' not allowed. Allowed: {ALLOWED_MODELS}"
        )

    # Rewrite followup standalone using session history
    standalone_q = condense_question(session_id, req.question)

    # Build a chain with the chosen model and desired 'k'
    if req.k and req.k > 0:
        retriever = _vectorstore.as_retriever(
            search_type="similarity", search_kwargs={"k": req.k}
        )
        llm = ChatOpenAI(model=chosen_model, temperature=0, api_key=OPENAI_API_KEY)
        prompt = _prompt_template()
        stuff_chain = create_stuff_documents_chain(llm, prompt)
        chain = create_retrieval_chain(retriever, stuff_chain)
    else:
        chain = build_chain(_vectorstore, model=chosen_model)

    # Invoke chain
    try:
        result = chain.invoke({"input": standalone_q})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Build response to lisr sources
    sources: List[str] = []
    page_images: Dict[str, List[str]] = {}
    page_images_b64_payload: Dict[str, List[Dict[str, str]]] = {}

    for doc in result.get("context", []) or []:
        meta = getattr(doc, "metadata", {}) or {}
        src = meta.get("source", "unknown")
        pg = meta.get("page")
        key = f"{src}#p{pg}" if pg is not None else src
        if key not in sources:
            sources.append(key)

        if req.include_images and src != "unknown" and pg is not None and isinstance(pg, int):
            try:
                urls = list_page_images(src, pg)
                if urls:
                    page_images[key] = urls
                    if req.inline_b64_images:
                        page_images_b64_payload[key] = page_images_b64(urls, max_images=req.max_inline_images or 8)
            except Exception:
                continue

    answer = result.get("answer", "")

    # Update session history
    add_turn(session_id, req.question.strip(), answer)

    payload = {
        "answer": answer,
        "sources": sources,
        "model": chosen_model,
        "session_id": session_id,
        "standalone_question": standalone_q,
    }
    if req.include_images:
        payload["page_images"] = page_images
        if req.inline_b64_images:
            payload["page_images_b64"] = page_images_b64_payload

    return JSONResponse(payload)


@app.get("/session/{session_id}")
def get_session(session_id: str):
    return {"session_id": session_id, "history": get_history(session_id)}


class ResetSessionRequest(BaseModel):
    session_id: str


@app.post("/session/reset")
def reset_session_route(req: ResetSessionRequest):
    if not req.session_id:
        raise HTTPException(status_code=400, detail="session_id is required")
    reset_session(req.session_id)
    return {"ok": True, "session_id": req.session_id}


@app.get("/")
def root():
    return {
        "message": "RAG API ready. Place PDFs in ./Data and use POST /ask. Images under /static/images; captions/OCR indexed (toggle via env flags). Follow-ups supported via session_id.",
        "endpoints": [
            {"method": "GET", "path": "/health"},
            {"method": "POST", "path": "/ask", "body": {"question": "...", "k": 15, "model": MODEL_NAME, "include_images": True, "session_id": "default"}},
            {"method": "GET", "path": "/images", "query": {"source": "Acme/Report2023.pdf", "page": 12, "inline_b64": False}},
            {"method": "GET", "path": "/session/{session_id}"},
            {"method": "POST", "path": "/session/reset", "body": {"session_id": "default"}},
        ],
    }


# Dev entrypoint
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
