from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import os

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Model (Lazy loading recommended for production, but eager here for simplicity)
MODEL_NAME = "aubmindlab/aragpt2-medium"
print(f"Loading model: {MODEL_NAME}...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    tokenizer = None

class TextRequest(BaseModel):
    text: str
    max_length: int = 50
    num_return_sequences: int = 1

@app.post("/suggest")
async def suggest_next_word(request: TextRequest):
    if not model or not tokenizer:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    input_text = request.text
    if not input_text:
        return {"suggestions": []}

    input_ids = tokenizer.encode(input_text, return_tensors="pt")
    
    # Generate a few tokens to find the next likely word
    with torch.no_grad():
        outputs = model.generate(
            input_ids, 
            max_new_tokens=5, # Generate a few tokens
            num_return_sequences=3, # Get top 3 variations
            do_sample=True, 
            top_k=50, 
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id
        )

    suggestions = []
    for output in outputs:
        generated_text = tokenizer.decode(output, skip_special_tokens=True)
        # Extract the new part
        new_text = generated_text[len(input_text):].strip()
        # Get the first word of the new text
        first_word = new_text.split(' ')[0] if new_text else ""
        if first_word and first_word not in suggestions:
            suggestions.append(first_word)

    return {"suggestions": suggestions[:3]}

@app.post("/complete")
async def complete_sentence(request: TextRequest):
    if not model or not tokenizer:
        raise HTTPException(status_code=503, detail="Model not loaded")

    input_text = request.text
    input_ids = tokenizer.encode(input_text, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            input_ids, 
            max_length=request.max_length + len(input_ids[0]), 
            num_return_sequences=1, 
            do_sample=True, 
            top_k=50, 
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id
        )

    completed_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return {"completion": completed_text}

# Serve static files (Frontend)
app.mount("/", StaticFiles(directory=".", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
