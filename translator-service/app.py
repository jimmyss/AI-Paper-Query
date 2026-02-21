from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from translator import SUPPORTED_LANGUAGES, translate_text


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to translate")
    source_lang: str = Field(..., description="Source language code (en/es/fr/it)")
    target_lang: str = Field(..., description="Target language code (en/es/fr/it)")


class TranslateResponse(BaseModel):
    translated_text: str
    source_lang: str
    target_lang: str


app = FastAPI(
    title="Translator Service",
    description="Translates text between English, Spanish, French, and Italian.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/languages")
def languages():
    return {"supported_languages": sorted(SUPPORTED_LANGUAGES)}


@app.post("/translate", response_model=TranslateResponse)
def translate(body: TranslateRequest):
    try:
        result = translate_text(body.text, body.source_lang, body.target_lang)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Translation failed: {str(e)}")

    return TranslateResponse(
        translated_text=result,
        source_lang=body.source_lang.lower(),
        target_lang=body.target_lang.lower(),
    )
