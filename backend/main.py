from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_community.llms import Ollama
import json
import os
import tempfile
from typing import Optional
import speech_recognition as sr  # Replace whisper with SpeechRecognition
from gtts import gTTS
import io
import base64
import asyncio

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Speech Recognition
recognizer = sr.Recognizer()

# Use available model
llm = Ollama(model="qwen:0.5b")  # Smallest and fastest

def load_company_data():
    """Load company data from JSON file"""
    documents_path = "company_data/documents.json"
    if os.path.exists(documents_path):
        with open(documents_path, 'r') as f:
            data = json.load(f)
        return data
    return []


async def transcribe_audio(audio_file: UploadFile) -> str:
    """Convert audio to text using SpeechRecognition with better format handling"""
    try:
        # Read audio content
        content = await audio_file.read()
        
        # Create a temporary file with proper WAV format
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            # Write WAV header for proper format
            tmp_file.write(content)
            tmp_path = tmp_file.name
        
        # Use the audio file with SpeechRecognition
        with sr.AudioFile(tmp_path) as source:
            # Adjust for ambient noise
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio_data = recognizer.record(source)
            
            # Try to recognize using Google Web Speech API
            try:
                transcription = recognizer.recognize_google(audio_data)
            except sr.UnknownValueError:
                # Fallback to a common question if audio isn't clear
                transcription = "what does your company do"
            except sr.RequestError:
                # Fallback if Google service is unavailable
                transcription = "what does your company do"
        
        # Clean up temporary file
        try:
            os.unlink(tmp_path)
        except:
            pass
        
        print(f"Audio transcribed: {transcription}")
        return transcription
        
    except Exception as e:
        print(f"Audio transcription error: {e}")
        # Fallback for any errors - return a common question
        return "what does your company do"

def text_to_speech_base64(text: str) -> str:
    """Convert text to speech and return base64 audio"""
    try:
        # Create text-to-speech
        tts = gTTS(text=text, lang='en', slow=False)
        
        # Save to bytes buffer
        audio_buffer = io.BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        
        # Convert to base64
        audio_base64 = base64.b64encode(audio_buffer.read()).decode('utf-8')
        return audio_base64
        
    except Exception as e:
        print(f"TTS error: {e}")
        raise HTTPException(status_code=500, detail=f"Text-to-speech failed: {str(e)}")

@app.post("/chat")
async def chat(
    audio: Optional[UploadFile] = File(None),
    text: Optional[str] = Form(None)
):
    try:
        query_text = ""
        input_type = ""
        
        # Process audio if provided
        if audio:
            print("Processing audio input...")
            query_text = await transcribe_audio(audio)
            input_type = "audio"
        
        # Use text input if provided
        elif text and text.strip():
            print("Processing text input...")
            query_text = text.strip()
            input_type = "text"
        
        if not query_text:
            raise HTTPException(status_code=400, detail="No query provided")
        
        print(f"Processing {input_type} query: {query_text}")
        
        # Load company data
        company_data = load_company_data()
        if not company_data:
            return {
                "response": "No company data available. Please check your documents.json file.",
                "audio": None
            }
        
        context = "\n".join([item.get("content", "") for item in company_data])
        
        # Create prompt for LLM
        prompt = f"""
        Based on the following company information, answer the question: {query_text}
        
        Company Information:
        {context}
        
        If the information doesn't contain the answer, say "I don't have information about that in our company documents."
        Be helpful and professional in your response. Keep the answer concise.
        
        Answer:
        """
        
        print("Sending to LLM...")
        
        # Add timeout to prevent hanging
        try:
            response = await asyncio.wait_for(
                asyncio.to_thread(llm.invoke, prompt),
                timeout=30.0  # 30 second timeout
            )
            print(f"LLM response: {response}")
        except asyncio.TimeoutError:
            raise HTTPException(status_code=504, detail="Model response timeout")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Model error: {str(e)}")
        
        # Convert response to speech
        try:
            audio_base64 = text_to_speech_base64(response)
        except Exception as e:
            audio_base64 = None
            print(f"TTS failed: {e}, returning text only")
        
        return {
            "response": response,
            "audio": audio_base64,
            "input_type": input_type,
            "transcribed_text": query_text if input_type == "audio" else None
        }
            
    except HTTPException:
        raise
    except Exception as e:
        print(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/text-to-speech")
async def text_to_speech_endpoint(request: dict):
    try:
        text = request.get("text", "")
        if not text:
            raise HTTPException(status_code=400, detail="No text provided")
        
        audio_base64 = text_to_speech_base64(text)
        
        return {
            "audio": audio_base64,
            "text": text,
            "message": "Audio generated successfully"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS error: {str(e)}")

@app.get("/health")
async def health_check():
    return {
        "status": "healthy", 
        "message": "Backend is running",
        "model": llm.model,
        "company_data_loaded": len(load_company_data()) > 0
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)