from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from sentence_transformers import SentenceTransformer, util
import torch
import os
import asyncio
import re

app = FastAPI()

# CORS config (allow all for dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load context lines
if not os.path.exists("context.txt"):
    raise FileNotFoundError("context.txt not found.")

with open("context.txt", "r", encoding="utf-8") as f:
    context_lines = [line.strip() for line in f if line.strip()]

context_embeddings = model.encode(
    [line.lower() for line in context_lines],
    convert_to_tensor=True
)

def format_response_multiple(matches: list) -> str:
    causes_section = []
    care_suggestions = set()
    red_flags = set()

    for condition, description, treatment, redflag in matches:
        causes_section.append(f"- **{condition}** — {description}")
        if treatment:
            for tip in treatment.split(";"):
                care_suggestions.add(tip.strip())
        if redflag:
            for flag in redflag.split(";"):
                red_flags.add(flag.strip())

    response_parts = []

    if causes_section:
        response_parts.append("**Possible causes**")
        response_parts.extend(causes_section)

    if care_suggestions:
        response_parts.append("**What you can do now**")
        for tip in care_suggestions:
            response_parts.append(f"- {tip}")

    if red_flags:
        response_parts.append("**Red flags — seek urgent care if any occur**")
        for flag in red_flags:
            response_parts.append(f"- {flag}")

    response_parts.append("This is general guidance and not a diagnosis. Please consult a healthcare professional if symptoms worsen or do not improve.")
    return "\n".join(response_parts)

@app.post("/chat")
async def chat(request: Request):
    data = await request.json()
    user_input = data.get("message", "").strip()

    greetings = ["hi", "hello", "hey"]
    if user_input.lower() in greetings:
        greeting_msg = "Hello! I am ArogyaAI, your AI medical assistant. How can I help you today?"
        return StreamingResponse(
            (line + "\n" for line in [greeting_msg]),
            media_type="text/plain"
        )

    if not user_input:
        msg = "Please provide a medical query."
        return StreamingResponse((line + "\n" for line in [msg]), media_type="text/plain")

    query_embedding = model.encode(user_input.lower(), convert_to_tensor=True)
    cosine_scores = util.cos_sim(query_embedding, context_embeddings)[0]

    matches = []
    threshold = 0.55
    top_results = torch.topk(cosine_scores, k=min(5, len(context_lines)))
    for idx, score in zip(top_results.indices, top_results.values):
        if float(score) >= threshold:
            parts = re.split(r'\s*[–—-]\s*', context_lines[int(idx)])
            condition = parts[0].strip() if len(parts) > 0 else ""
            description = parts[1].strip() if len(parts) > 1 else ""
            treatment = parts[2].strip() if len(parts) > 2 else ""
            redflag = parts[3].strip() if len(parts) > 3 else ""
            matches.append((condition, description, treatment, redflag))

    if matches:
        formatted_response = format_response_multiple(matches)
    else:
        formatted_response = "I'm not certain about that. Could you please provide more details about your symptoms?"

    lines = formatted_response.split("\n")

    async def event_generator():
        for line in lines:
            yield line + "\n"
            await asyncio.sleep(0.3)
    return StreamingResponse(event_generator(), media_type="text/plain")

# Serve React frontend
if os.path.exists("frontend_build"):
    app.mount("/static", StaticFiles(directory="frontend_build/static"), name="static")

    @app.get("/")
    async def serve_react_app():
        return FileResponse("frontend_build/index.html")

    # Catch-all route for React routing
    @app.get("/{full_path:path}")
    async def catch_all(full_path: str):
        if os.path.exists("frontend_build/index.html"):
            return FileResponse("frontend_build/index.html")
        return {"detail": "Not Found"}

# Run locally
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
