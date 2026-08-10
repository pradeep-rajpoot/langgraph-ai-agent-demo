from typing import TypedDict, List
from openai import OpenAI
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

print("from agents.py", os.getenv("OPENAI_API_KEY"))

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

class AgentState(TypedDict):
    """State definition for the agent."""
    question: str
    images: List[str]
    messages: List[dict]
    response: str
    generated_images: List[str]
    subject: str  # Added to track the subject

class SubjectDeterminer:
    """Agent for determining the subject of the question."""
    
    ALLOWED_SUBJECTS = ["algebra", "geometry"]
    
    @staticmethod
    def determine_subject(state: AgentState) -> AgentState:
        """Determine the subject of the question."""
        try:
            # Use OpenAI to classify the subject
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a subject classifier. Determine if the question is about algebra or geometry. "
                                 "Respond with ONLY the word 'algebra' or 'geometry'. If neither, respond with 'other'."
                    },
                    {
                        "role": "user",
                        "content": state["question"]
                    }
                ],
                max_tokens=10
            )
            
            subject = response.choices[0].message.content.lower().strip()
            print(f"Detected subject: {subject}")
            state["subject"] = subject
            
            #if subject not in SubjectDeterminer.ALLOWED_SUBJECTS:
            #    state["response"] = "I can only help with algebra or geometry questions. Please rephrase your question."
            #    state["generated_images"] = []
            
        except Exception as e:
            print(f"Error determining subject: {str(e)}")
            state["subject"] = "error"
            state["response"] = f"Error determining subject: {str(e)}"
            
        return state

class QuestionAnalyzer:
    """Agent for analyzing the input question and preparing messages."""
    
    @staticmethod
    def analyze(state: AgentState) -> AgentState:
        """Analyze question and prepare appropriate messages."""
        # Only proceed if subject is allowed
        #if state["subject"] not in SubjectDeterminer.ALLOWED_SUBJECTS:
        #    return state
            
        if state["images"]:
            # If we have both text and images
            messages = [
                {
                    "role": "system",
                    "content": f"You are a {state['subject']} expert. Analyze the question and image(s) in that context."
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": state["question"]
                        },
                        *[{
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{img}"
                            }
                        } for img in state["images"]]
                    ]
                }
            ]
        else:
            # If we only have text
            messages = [
                {
                    "role": "system",
                    "content": f"You are a {state['subject']} expert. Answer the question in that context."
                },
                {
                    "role": "user",
                    "content": state["question"]
                }
            ]
        
        state["messages"] = messages
        return state

class ResponseGenerator:
    """Agent for generating responses using OpenAI's APIs."""
    
    @staticmethod
    def generate(state: AgentState) -> AgentState:
        """Generate response using appropriate OpenAI model."""
        print(f"Generating response for question: {state['question']}")
        
        try:
            print(f"Using GPT-4 Vision for multimodal queries")
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=state["messages"],
                max_tokens=500
            )
            print(f"Response: {response.choices[0].message.content}")
            state["response"] = response.choices[0].message.content

            # Check if image generation is requested
            if "generate image" in state["question"].lower() or "create image" in state["question"].lower():
                image_response = client.images.generate(
                    model="dall-e-3",
                    prompt=state["response"],
                    size="1024x1024",
                    quality="standard",
                    n=1,
                )
                state["generated_images"] = [image_response.data[0].url]
            else:
                state["generated_images"] = []

        except Exception as e:
            state["response"] = f"Error: {str(e)}"  # This will trigger error handling
            state["generated_images"] = []
        
        return state

class ErrorHandler:
    """Agent for handling errors in the workflow."""
    
    @staticmethod
    def handle(state: AgentState) -> AgentState:
        """Handle any errors in the response."""
        state["response"] = "I apologize, but I encountered an error processing your request. Please try again."
        state["generated_images"] = []
        return state 