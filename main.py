from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict
from datetime import datetime, timezone
from dotenv import dotenv_values
import cohere
import asyncio
import uuid
import os
import traceback
import json


env_vars = dotenv_values(".env")
api_key = env_vars.get("COHERE_API_KEY") or os.getenv("COHERE_API_KEY")

if not api_key:
    raise RuntimeError("COHERE_API_KEY not found in environment")


co = cohere.AsyncClient(api_key)


MODEL_NAME = "command-r-plus"  

app = FastAPI(
    title="AI Chatbot API",
    description="A FastAPI server to interact with Cohere API using streamed responses",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://devin-bot.vercel.app", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TranslationRequest(BaseModel):
    word: str
    language: str
    translateInto: Optional[str] = None

class TranslationResponse(BaseModel):
    original: str
    sourceLanguage: str
    translations: Dict[str, str]


async def get_translations(word: str, source_lang: str, target_langs: list) -> Dict[str, str]:
    results = {}

    for target_lang in target_langs:
        try:
            prompt = (
                f"Translate the word '{word}' from {source_lang} to {target_lang}. "
                f"Only give the translated word, no explanation or context."
            )

            stream = co.chat_stream(
                message=prompt,
                model=MODEL_NAME,
                temperature=0.3
            )

            translated_text = ""
            async for event in stream:
                if event.event_type == "text-generation":
                    translated_text += event.text

            results[target_lang] = translated_text.strip()

        except Exception as e:
            results[target_lang] = f"Error: {e}"

    return results



# --- API Endpoints ---
@app.get("/", response_model=Dict[str, str])
async def root():
    return {"message": "server sahi chal raha h! Don't worry."}

@app.post("/translate", response_model=TranslationResponse)
async def translate_word(req: TranslationRequest):
    try:
        # Default translation languages
        target_languages = ["Vietnamese", "English"]
        if req.translateInto:
            target_languages.append(req.translateInto)

        translations = await get_translations(req.word, req.language, target_languages)

        return TranslationResponse(
            original=req.word,
            sourceLanguage=req.language,
            translations=translations
        )

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Translation failed: {str(e)}")


@app.get("/health", response_model=Dict[str, str])
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now(timezone.utc).isoformat()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


