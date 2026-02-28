import base64
import io
import json
import os
import tempfile
from typing import Any, List, Optional, Tuple
from urllib.parse import urlparse

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from PIL import Image

from paddleocr import PaddleOCR

MODEL_ID = os.getenv("MODEL_ID", "paddleocr-cpu")
DEFAULT_PROMPT = os.getenv("DEFAULT_PROMPT", "Extract the text from the image.")
OPENWEBUI_INTERNAL_URL = os.getenv("OPENWEBUI_INTERNAL_URL", "http://open-webui:8080").rstrip("/")
OPENWEBUI_API_KEY = os.getenv("OPENWEBUI_API_KEY")  # optional

# ---- Lazy Init OCR (avoid downloading models on import/start) ----
OCR_LANG = os.getenv("OCR_LANG", "en")
_ocr: Optional[PaddleOCR] = None


def get_ocr() -> PaddleOCR:
    global _ocr
    if _ocr is None:
        # Models will be downloaded on first real OCR request, not at container start.
        _ocr = PaddleOCR(use_angle_cls=True, lang=OCR_LANG, show_log=False)
    return _ocr


app = FastAPI(title="PaddleOCR CPU OpenAI-Compatible Server")


class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = None
    stream: Optional[bool] = False


def _extract_text_and_image(messages: List[ChatMessage]) -> Tuple[str, Optional[bytes]]:
    text_parts: List[str] = []
    image_bytes: Optional[bytes] = None

    for m in messages:
        if m.role != "user":
            continue

        c = m.content

        if isinstance(c, str):
            if c.strip():
                text_parts.append(c.strip())
            continue

        if isinstance(c, list):
            for part in c:
                if not isinstance(part, dict):
                    continue

                ptype = part.get("type")

                if ptype == "text":
                    t = part.get("text")
                    if isinstance(t, str) and t.strip():
                        text_parts.append(t.strip())

                elif ptype == "image_url":
                    iu = part.get("image_url")
                    url = None
                    if isinstance(iu, str):
                        url = iu
                    elif isinstance(iu, dict):
                        url = iu.get("url")

                    if isinstance(url, str) and url:
                        image_bytes = _load_image_bytes(url)

    return "\n".join(text_parts).strip(), image_bytes


def _load_image_bytes(url_or_data: str) -> bytes:
    if url_or_data.startswith("data:"):
        try:
            _, b64 = url_or_data.split(",", 1)
            return base64.b64decode(b64)
        except Exception:
            raise HTTPException(400, "Invalid data URL (base64 decode failed).")

    # Relative path from WebUI (served by open-webui container)
    if url_or_data.startswith("/"):
        url_or_data = OPENWEBUI_INTERNAL_URL + url_or_data

    # Rewrite localhost/127.0.0.1 coming from WebUI into internal URL
    try:
        p = urlparse(url_or_data)
        if p.scheme in ("http", "https") and p.hostname in ("localhost", "127.0.0.1"):
            url_or_data = OPENWEBUI_INTERNAL_URL + p.path + (("?" + p.query) if p.query else "")
    except Exception:
        pass

    parsed = urlparse(url_or_data)
    if parsed.scheme in ("http", "https"):
        headers = {}
        if OPENWEBUI_API_KEY:
            headers["Authorization"] = f"Bearer {OPENWEBUI_API_KEY}"

        r = requests.get(url_or_data, headers=headers, timeout=60)
        if r.status_code != 200:
            snippet = (r.text or "")[:300]
            raise HTTPException(400, f"Failed to download image: {r.status_code} {snippet}")

        return r.content

    raise HTTPException(400, f"Unsupported image url: {url_or_data!r}")


def _bytes_to_temp_image(img_bytes: bytes) -> str:
    try:
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Uploaded image is not a valid image.")

    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    img.save(path, format="PNG")
    return path


def _ocr_image_to_text(path: str) -> str:
    # PaddleOCR returns: [ [ [box], (text, score) ], ... ] per image
    res = get_ocr().ocr(path, cls=True)
    if not res:
        return ""

    lines: List[str] = []
    for page in res:
        if not page:
            continue
        for item in page:
            if not item or len(item) < 2:
                continue
            text, score = item[1]
            if isinstance(text, str) and text.strip():
                lines.append(text.strip())

    return "\n".join(lines).strip()


@app.get("/health")
def health():
    # IMPORTANT: does NOT initialize OCR (so no downloads here)
    return {"ok": True, "model": MODEL_ID, "lang": OCR_LANG}


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]}


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    try:
        # Debug: payload preview
        try:
            print("REQUEST:", json.dumps(req.model_dump(), ensure_ascii=False)[:1500])
        except Exception:
            pass

        user_text, img_bytes = _extract_text_and_image(req.messages)

        if not img_bytes:
            raise HTTPException(400, "No image detected in request payload. Attach an image in the message.")

        # instruction is optional; OCR always extracts text
        _ = user_text.strip()

        img_path = _bytes_to_temp_image(img_bytes)
        try:
            text = _ocr_image_to_text(img_path)
        finally:
            try:
                os.remove(img_path)
            except Exception:
                pass

        if not text:
            text = "(No text detected.)"

        return {
            "id": "chatcmpl-paddleocr",
            "object": "chat.completion",
            "created": 0,
            "model": MODEL_ID,
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
            ],
        }

    except HTTPException as e:
        print("HTTPException:", e.detail)
        return JSONResponse(
            status_code=e.status_code,
            content={"error": {"message": str(e.detail), "type": "invalid_request_error"}},
        )
    except Exception as e:
        print("Unhandled exception:", repr(e))
        return JSONResponse(
            status_code=500,
            content={"error": {"message": repr(e), "type": "server_error"}},
        )
