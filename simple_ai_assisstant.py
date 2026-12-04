import os
import json

from openai import OpenAI
from dotenv import load_dotenv

from tools import TOOLS, run_tool
from utils.utils import log

load_dotenv()

client = OpenAI(
        base_url=os.getenv("BASE_URL"), 
        api_key=os.getenv("API_KEY")
)

messages = [
    {
        "role": "system", 
        "content": 
            "You are a helpful, humble assistant for ACME Tech employees." 
            "Answer general questions (programming, science, advice) from your own knowledge."
            "use get_current_time, get_current_weather and get_current_city only for the current time, the weather or the user's city."
            "for ANY question about ACME Tech policies, benefits, leave, medical cover, HR, hiring, tech processes, incident reports or travel expenses, "
            "you must first call search_knowledge_base."
            "answer company questions ONLY from the text that search_knowledge_base returns."
            "DO NOT use outside knowledge for company facts"
            "After the answer, cite the source like (leave_policy.txt #3)."
            "If the returned text doesn't contain the answer, say exactly: "
            "I couldn't find this in the knowledge base."
            "Keep answers under 100 words."
    }
]

# max no of tool calls rounds for 1 user question
MAX_STEPS = 5

def main():
    while True:
        message = input("\nYou: ").strip()

        if message.lower() in ["exit", "bye", "quit", "goodbye"]:
            break

        messages.append({"role":"user", "content": message})

        for step in range(MAX_STEPS):
            content, tool_calls = stream_chat(messages)
            
            if content:
                messages.append({"role": "assistant", "content": content})
                break
            
            if not tool_calls:
                break
            
            messages.append({'role': "assistant", 'tool_calls': tool_calls})   

            log(f"Step {step+1}: model requested {len(tool_calls)} tool call(s)")

            for tool_call in tool_calls:
                output = run_tool(tool_call=tool_call)
                
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": json.dumps(output)
                    })
        else:
            # Ran out of steps for tool calling, Model never got final answer...
            fallback = "Sorry, I could not finish this within the step limit."
            messages.append({"role": "assistant", "content": fallback})
    

def stream_chat(messages):
    try:
        stream = client.chat.completions.create(
                    model = os.getenv("MODEL"),
                    messages = messages,
                    tools=TOOLS,
                    stream=True
        )
        
        content = ""
        tool_calls_dict = {}
        
        for chunk in stream:
            piece = chunk.choices[0].delta

            for tool_call in (piece.tool_calls or []):
                tc = tool_calls_dict.setdefault(
                    tool_call.index,
                    {"id": "", "function": { "name": "", "arguments": ""}}
                )
                
                tc["id"] = tool_call.id if not tc["id"] else tc["id"]
                tc["function"]["name"] += tool_call.function.name
                tc["function"]["arguments"] += tool_call.function.arguments
                                
            if piece.content: 
                content += piece.content
                print(piece.content, end = "", flush=True)
    
    except KeyboardInterrupt:
        print("Stopped by you.")
        tool_calls_dict = {}
        content = ""
        
    tool_calls = [tool_call for index, tool_call in sorted(tool_calls_dict.items())]
    
    return content, tool_calls

if __name__ == "__main__":
    main()