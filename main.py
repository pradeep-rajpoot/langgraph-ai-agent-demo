from typing import Annotated, List, Tuple, TypedDict, Union
from fastapi import FastAPI, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import base64
from openai import OpenAI
import os
from dotenv import load_dotenv
from langgraph.graph import Graph, StateGraph, END
from langgraph.prebuilt import ToolExecutor
from pydantic import BaseModel
from agents import AgentState
from graph import create_agent_graph

# Load environment variables
load_dotenv()

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
print("from main.py", os.getenv("OPENAI_API_KEY"))

# Initialize FastAPI app
app = FastAPI(title="LangGraph Multimodal Q&A Agent")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Response(BaseModel):
    """Response model for the API."""
    answer: str
    generated_images: List[str]

# Create the agent graph
agent_graph = create_agent_graph()

@app.post("/ask", response_model=Response)
async def ask_question(
    question: str = Form(...),
    images: List[UploadFile] = []
):
    print(f"Question received: {question}")
    print(f"Images received: {images}")
    try:
        # Process images if provided
        image_contents = []
        for image in images:
            print(f"Processing image: {image.filename}")
            contents = await image.read()
            base64_image = base64.b64encode(contents).decode('utf-8')
            image_contents.append(base64_image)
        
        print(f"Processed {len(image_contents)} images")

        # Initialize state with subject
        initial_state = AgentState(
            question=question,
            images=image_contents,
            messages=[],
            response="",
            generated_images=[],
            subject=""  # Added subject field
        )

        # Run the graph
        final_state = agent_graph.invoke(initial_state)
        print(f"Subject determined: {final_state['subject']}")

        return Response(
            answer=final_state["response"],
            generated_images=final_state["generated_images"]
        )

    except Exception as e:
        print(f"Error occurred: {str(e)}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
