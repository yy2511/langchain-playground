from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

try:
    # Try using gpt-3.5-turbo which is the most likely to have compatibility shims
    model = ChatOpenAI(model="gpt-3.5-turbo")
    print("Testing gpt-3.5-turbo with ChatOpenAI class...") 
    res = model.stream("Test")
    for chunk in res:
        if chunk.content:
            print(chunk.content, end="", flush=True)
except Exception as e:
    print(f"Failed: {e}")
