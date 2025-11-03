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

weather_function = {
    "name": "get_current_weather",
    "description": "Gets the current temperature for a given location.",
    "parameters": {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "The city name, e.g. San Francisco",
            },
        },
        "required": ["location"],
    },
}

def get_current_weather(location):
    api_key = os.getenv("OPENWEATHER_API_KEY")
    city = location.split(",")[0]
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
    response = requests.get(url)
    data = response.json()

    if response.status_code == 200:
        return {
            "temperature": data["main"]["temp"],
            "condition": data["weather"][0]["description"],
            "humidity": data["main"]["humidity"]
        }
    else:
        return {"error": data.get("message", "Failed to fetch weather")}


tools = types.Tool(function_declarations=[types.FunctionDeclaration(**weather_function)])
config = types.GenerateContentConfig(tools=[tools])

contents = [
    types.Content(role="user", parts=[types.Part(text="What is the weather in Ahmedabad?")])
]

response = client.models.generate_content(
    model="gemini-2.0-flash",
    contents=contents,
    config=config,
)

tool_call = response.candidates[0].content.parts[0].function_call
print("Function called by Gemini:", tool_call)

if tool_call.name == "get_current_weather":
    result = get_current_weather(**tool_call.args)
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

print("Gemini says:", final_response.text)
