from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
import json
import os
import tempfile
from typing import Optional
import speech_recognition as sr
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
llm = Ollama(model="qwen:0.5b")
embeddings = OllamaEmbeddings(model="qwen:0.5b")
vector_store = None

def load_company_data():
    """Load company data from JSON file"""
    documents_path = "company_data/documents.json"
    if os.path.exists(documents_path):
        with open(documents_path, 'r') as f:
            data = json.load(f)
        print(f"Loaded {len(data)} documents from company_data/documents.json")
        return data
    print("No documents.json file found!")
    return []

def initialize_vector_store():
    """Initialize or load vector store with proper RAG"""
    global vector_store
    persist_directory = "chroma_db"
    
    # Load documents
    company_data = load_company_data()
    if not company_data:
        print("No company data to create vector store")
        return
    
    # Convert to LangChain Documents
    documents = []
    for item in company_data:
        doc = Document(
            page_content=item["content"],
            metadata=item.get("metadata", {})
        )
        documents.append(doc)
    
    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    split_docs = text_splitter.split_documents(documents)
    
    # Create or load vector store
    if os.path.exists(persist_directory) and os.listdir(persist_directory):
        print("Loading existing vector store...")
        vector_store = Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings
        )
    else:
        print("Creating new vector store...")
        vector_store = Chroma.from_documents(
            documents=split_docs,
            embedding=embeddings,
            persist_directory=persist_directory
        )
        vector_store.persist()
    
    print(f"Vector store initialized with {len(split_docs)} document chunks")

# Initialize vector store on startup
initialize_vector_store()

async def transcribe_audio(audio_file: UploadFile) -> str:
    """Convert audio to text using SpeechRecognition"""
    try:
        # Read audio content
        content = await audio_file.read()
        
        # Create a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_file.write(content)
            tmp_path = tmp_file.name
        
        # Use the audio file with SpeechRecognition
        with sr.AudioFile(tmp_path) as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio_data = recognizer.record(source)
            
            transcription = recognizer.recognize_google(audio_data)
        
        # Clean up
        try:
            os.unlink(tmp_path)
        except:
            pass
        
        print(f"Audio transcribed: {transcription}")
        return transcription
        
    except sr.UnknownValueError:
        return "what does your company do"
    except sr.RequestError:
        return "what does your company do"
    except Exception as e:
        print(f"Audio transcription error: {e}")
        return "what does your company do"

def text_to_speech_base64(text: str) -> str:
    """Convert text to speech and return base64 audio"""
    try:
        tts = gTTS(text=text, lang='en', slow=False)
        audio_buffer = io.BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        audio_base64 = base64.b64encode(audio_buffer.read()).decode('utf-8')
        return audio_base64
    except Exception as e:
        print(f"TTS error: {e}")
        raise HTTPException(status_code=500, detail=f"Text-to-speech failed: {str(e)}")

def retrieve_relevant_info(query: str, k: int = 5) -> str:
    """Retrieve relevant information from vector store with better search"""
    if not vector_store:
        return "No company data available."
    
    try:
        query_lower = query.lower()
        
        # Specific search terms for different types of queries
        search_terms = []
        
        # Software department queries
        if any(term in query_lower for term in ["software", "it", "technology", "developer", "programming"]):
            search_terms = ["software department", "technologies", "reactjs", "python", "net core", "ibm notes", "domino server"]
        elif any(term in query_lower for term in ["shahid", "ghauri", "general manager"]):
            search_terms = ["shahid ghauri", "general manager", "software department"]
        elif any(term in query_lower for term in ["mohammad", "abbas", "manager"]):
            search_terms = ["mohammad abbas", "manager", "software department"]
        elif any(term in query_lower for term in ["founder", "malik", "riaz"]):
            search_terms = ["malik riaz", "founder", "founded"]
        else:
            search_terms = [query]
        
        # Try each search term
        all_results = []
        for term in search_terms:
            try:
                results = vector_store.similarity_search(term, k=3)
                all_results.extend(results)
                print(f"Search for '{term}' found {len(results)} results")
            except Exception as e:
                print(f"Search error for '{term}': {e}")
        
        # Remove duplicates
        seen = set()
        unique_results = []
        for doc in all_results:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                unique_results.append(doc)
        
        if unique_results:
            relevant_info = "\n\n".join([doc.page_content for doc in unique_results[:k]])
            print(f"Retrieved {len(unique_results)} relevant documents")
            return relevant_info
        else:
            print("No relevant documents found")
            return "No relevant information found."
            
    except Exception as e:
        print(f"Retrieval error: {e}")
        return "Error retrieving information."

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
        
        # Retrieve relevant information using RAG
        context = retrieve_relevant_info(query_text)
        
        # Create prompt for LLM
        prompt = f"""
        Based on the following company information, answer the question: {query_text}
        
        Company Information:
        {context}
        
        If the information doesn't contain the answer, say "I don't have information about that."
        Be helpful and professional in your response. Use only the information provided.
        
        Answer:
        """
        
        print("Sending to LLM...")
        
        # Add timeout to prevent hanging
        try:
            response = await asyncio.wait_for(
                asyncio.to_thread(llm.invoke, prompt),
                timeout=30.0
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

# ... keep the rest of your endpoints the same ...

# ... [your existing code] ...

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting server on http://localhost:8000")
    print("📊 Health check: http://localhost:8000/health")
    print("💬 Frontend: http://localhost:3000")
    uvicorn.run(app, host="0.0.0.0", port=8000)  # REMOVED reload=True