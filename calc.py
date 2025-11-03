from google import genai
from google.genai import types
import os
import requests
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(
    vertexai={
        "project": "project-7e450e91-b4e6-471b-b55", 
        "location": "us-central1"                    
    }
)

addition_func = {
    "name": "add_numbers",
    "description": "Adds two numbers and returns the sum.",
    "parameters": {
        "type": "object",
        "properties": {
            "num1": {"type": "number"},
            "num2": {"type": "number"},
        },
        "required": ["num1", "num2"],
    },
}

def addition(num1: int, num2: int) -> dict:
    """Add the two numbers

    Args:
        num1: First number
        num2: Second number

    Returns:
        Sum of the two numbers.
    """
    return {"Sum": num1 + num2}


tools = types.Tool(function_declarations=[types.FunctionDeclaration(**addition_func)])
config = types.GenerateContentConfig(tools=[tools])

contents = [
    types.Content(role="user", parts=[types.Part(text="What is the sum of 5 and 7?")])
]
response = client.models.generate_content(
    model="gemini-2.0-flash",
    contents=contents,
    config=config,
)
tool_call = response.candidates[0].content.parts[0].function_call
print("Function called by Gemini:", tool_call)

if tool_call.name == "add_numbers":
    result = addition(**tool_call.args)
    print(f"Function execution result: {result}")


function_response_part = types.Part.from_function_response(
    name=tool_call.name,
    response={"result": result},
)

contents.append(response.candidates[0].content)
contents.append(types.Content(role="user", parts=[function_response_part]))

final_response = client.models.generate_content(
    model="gemini-2.0-flash",
    config=config,
    contents=contents,
)

print("Gemini:", final_response.text)



