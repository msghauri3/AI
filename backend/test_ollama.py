from langchain_community.llms import Ollama
import time

def test_model(model_name):
    try:
        print(f"Testing model: {model_name}")
        llm = Ollama(model=model_name)
        start_time = time.time()
        response = llm.invoke("Hello, how are you?")
        end_time = time.time()
        print(f"✅ Success! Response time: {end_time - start_time:.2f}s")
        print(f"Response: {response[:100]}...")
        return True
    except Exception as e:
        print(f"❌ Error with {model_name}: {e}")
        return False

# Test the models you actually have
models = ["qwen:0.5b", "gemma:2b", "phi:latest", "mistral:latest"]
for model in models:
    if test_model(model):
        print(f"🎉 Using model: {model}")
        break