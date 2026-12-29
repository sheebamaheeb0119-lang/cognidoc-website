import os, re, json
from typing import List
import fitz
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"
app = FastAPI(title="CogniDoc AI API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])

def client():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(500, "Gemini API key is not configured on the server.")
    return genai.Client(api_key=key)

def pdf_docs(files):
    docs = {}
    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            raise HTTPException(400, "Please upload PDF files only.")
        data = f.file.read()
        try:
            docs[f.filename] = fitz.open(stream=data, filetype="pdf")
        except Exception:
            raise HTTPException(400, f"Could not read {f.filename}. Please check that it is a valid PDF.")
    if not docs:
        raise HTTPException(400, "Upload at least one PDF.")
    return docs

def ask_json(prompt):
    response = client().models.generate_content(model=MODEL, contents=prompt, config=types.GenerateContentConfig(response_mime_type="application/json"))
    try:
        return json.loads(response.text)
    except Exception:
        raise HTTPException(502, "Gemini returned an unreadable response. Please try again.")

@app.get("/health")
def health():
    return {"status": "ok", "service": "CogniDoc AI"}

@app.post("/quiz")
async def quiz(file: UploadFile = File(...), start_page: int = Form(1), end_page: int = Form(1)):
    data = await file.read()
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception:
        raise HTTPException(400, "Please upload a valid PDF.")
    if start_page < 1 or end_page < start_page or end_page > len(doc):
        raise HTTPException(400, f"Choose pages between 1 and {len(doc)}.")
    text = "".join(doc[p].get_text() for p in range(start_page-1, end_page))
    if not text.strip():
        raise HTTPException(400, "No selectable text found in these pages. Scanned PDFs are not supported yet.")
    prompt = ("You are a VTU exam paper setter. From the notes below, write 8 multiple-choice questions. Use only the notes. Return ONLY a JSON list. Each item has: question, options (4 short strings, no A/B/C/D prefix), answer (the letter A, B, C or D), explanation (one short line).\n\nNOTES:\n" + text)
    return {"label": f"{file.filename}, pages {start_page}-{end_page}", "items": ask_json(prompt)}

@app.post("/summarize")
async def summarize(topic: str = Form(...), marks: int = Form(...), files: List[UploadFile] = File(...)):
    if marks not in (2,5,8):
        raise HTTPException(400, "Marks must be 2, 5 or 8.")
    docs = pdf_docs(files)
    chunks, page_map = [], {}
    for name, doc in docs.items():
        for i, page in enumerate(doc):
            marker = f"[File: {name} | Page {i+1}]"
            chunks.append(marker + "\n" + page.get_text())
            page_map[(name, i+1)] = (doc, i)
    full_text = "\n".join(chunks)
    if len(full_text) > 400000:
        raise HTTPException(413, "Too much text. Upload fewer or smaller PDFs.")
    rules = {
      2: ("Give only the definition in 1-2 lines. Nothing else.", "give exactly that many numbered points, each a bold keyword and one short line. Nothing else.", 0, False, 0, 0, 0),
      5: ("Write a 5-mark answer of at least 250 words: 3-4 paragraphs, then 1 example.", "give exactly that many numbered points. Start each point with a bold keyword and then explain it in full sentences. The points together must be at least 250 words.", 1, False, 250, 300, 230),
      8: ("Write an 8-mark answer of 300-400 words: 4-5 paragraphs covering the definition, explanation and key points, then 2 examples as bullet points.", "give exactly that many numbered points. Start each point with a bold keyword and then explain it in full sentences. The points together must be 300-400 words.", 1, True, 300, 400, 280)
    }
    rule, points, n_diagrams, fallback, lo, hi, minimum = rules[marks]
    nums = {"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9,"ten":10}
    n_pts = next((nums.get(w, int(w) if w.isdigit() else 0) for w in re.findall(r"[a-z]+|\\d+", topic.lower()) if nums.get(w, int(w) if w.isdigit() else 0) in range(2,11)), 0)
    hint = ""
    if n_pts and hi:
        hint = f"The question asks for {n_pts} points, so write about {round((lo+hi)/2/n_pts)} words for each point."
    prompt = ("You are a VTU exam answer writer. Answer exactly what is asked in the topic or question below, using ONLY the notes. " + rule + " But if the question asks for a number of points, principles, steps or types (for example 'explain 5' or 'any two'), ignore that format and " + points + " " + hint + " If the question says apply or illustrate, add a short example to each point. Write a standalone exam answer. Never write 'the notes' or 'according to the notes' in the answer. Do not describe images. If the question asks to compare or differentiate, use a table. Return ONLY JSON with two keys. Key answer: the answer as markdown text. Key sources: a list of up to 3 objects, each with file (the file name) and page (the page number), taken from the [File | Page] markers, that the answer is based on, most relevant first. If the notes do not cover it, answer must be 'Not found in the notes.' and sources must be [].\n\nTOPIC OR QUESTION: " + topic + "\n\nNOTES:\n" + full_text)
    result = ask_json(prompt)
    answer = result.get("answer", "")
    if len(answer.split()) < minimum and "Not found" not in answer:
        expanded = client().models.generate_content(model=MODEL, contents=("This exam answer is too short for its marks. Rewrite it in about " + str(lo) + "-" + str(hi) + " words. Keep the same points in the same order, keep the numbering and bold keywords, and explain each point in full sentences with its meaning, how it works and a short example. Use only the notes below. Never write 'the notes' in the answer. Return only the rewritten answer in markdown.\n\nQUESTION: " + topic + "\n\nSHORT ANSWER:\n" + answer + "\n\nNOTES:\n" + full_text))
        answer = expanded.text
    sources = []
    for s in result.get("sources", [])[:3]:
        name, pg = s.get("file"), s.get("page")
        if name in docs and str(pg).isdigit() and 1 <= int(pg) <= len(docs[name]):
            doc, idx = page_map[(name, int(pg))]
            images = []
            if n_diagrams:
                for item in doc[idx].get_images(full=True):
                    if item[2] > 100 and item[3] > 100:
                        rects = doc[idx].get_image_rects(item[0])
                        pix = doc[idx].get_pixmap(clip=rects[0], dpi=120) if rects and not rects[0].is_empty else None
                        if pix:
                            import base64
                            images.append("data:image/png;base64," + base64.b64encode(pix.tobytes("png")).decode())
                            break
            sources.append({"file": name, "page": int(pg), "diagrams": images})
    return {"answer": answer, "sources": sources}

@app.post("/pages")
async def pages(files: List[UploadFile] = File(...)):
    docs = pdf_docs(files)
    result = []
    for name, doc in docs.items():
        pages = []
        for i, page in enumerate(doc):
            pix = page.get_pixmap(dpi=90)
            import base64
            pages.append({"number": i+1, "text": page.get_text(), "preview": "data:image/png;base64," + base64.b64encode(pix.tobytes("png")).decode()})
        result.append({"filename": name, "page_count": len(doc), "pages": pages})
    return {"documents": result}
