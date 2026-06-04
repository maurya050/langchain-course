from dotenv import load_dotenv
import inspect
import re
load_dotenv()

import ollama
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"


@traceable(run_type="tool")
def get_product_price(product_name: str) -> float:
    """A tool to get the price of a product."""
    # In a real implementation, this would query a database or an API.
    prices = {
        "laptop": 999.0,
        "smartphone": 499.0,
        "headphones": 199.0
    }
    return prices.get(product_name.lower(), 0.0)

@traceable(run_type="tool") 
def apply_discount(price: float, discount_tier: str) -> float:
    """A tool to apply a discount to a price."""
    price = float(price)  # Ensure price is a float
    discounts = {
        "gold": 0.20,
        "silver": 0.10,
        "bronze": 0.05
    }
    discount = discounts.get(discount_tier.lower(), 0.0)
    return round(price * (1 - discount), 2) 

tools = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount
}

def get_tool_description(tool_dict):
    description = []
    for tool_name, tool_func in tool_dict.items():
        #__wrapped__ bypass decorators to get the original function for accurate signature and docstring parsing eg: @traceable
        # Get the original function if it's wrapped by a decorator
        original_function = getattr(tool_func, "__wrapped__", tool_func)  
        signature = inspect.signature(original_function)
        docstring = inspect.getdoc(original_function) or ""
        description.append(f"{tool_name}{signature} - {docstring}")
    return "\n".join(description)

tool_description = get_tool_description(tools)
tool_names = ", ".join(tools.keys()) 

react_prompt = f"""
"STRICT RULES - you must follow these exactly:\n"
" 1. Use the get_product_price tool to find the price of the product.\n"
" 2. Use the apply_discount tool to apply a discount to the price.\n"
" 3. Always use the tools for calculations, never guess or make assumptions.\n" 
" 4. Only call apply_discount after you have the price from get_product_price. and pass the exact price retured by get_product_price.\n "  
" 5. Never calculate the discount manually, always use the apply_discount tool and pass the correct discount tier based on the customer's membership level mentioned in the question.\n"
" 6. If the question does not mention a membership tier, ask user for the membership tier  - do NOT make assumptions.\n" 

Answer the the following question using only the following tools: 
{tool_description}

Use the following format for your response, and follow the rules strictly:

Question: the input questiion you must answer
Thought: you should always think about what to do
Action: the tool you want to use, must be one of {tool_names}
Action Input: the input to the action, as comma separated values
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {{question}}
Thought: 
"""
        

@traceable(name="Ollama Chat", run_type="llm")
def ollama_chat_traced(model, messages, options):
    return ollama.chat(model=model, messages= messages, options=options)
    
# agent loop
@traceable(name="Ollama Agent loop", project="Agent-Under-the-Hood")
def run_agent(question: str):

    print(f"Question: {question}")
    print("-" * 50)

    # One prompt string replaces the system/user message split.
    promt = react_prompt.format(question=question)
    scratchpad = ""


    for iteration in range(1 , MAX_ITERATIONS+1):

        print(f"\n --- Iteration {iteration} ---")
        full_prompt = promt + scratchpad
        
        # Stop token prevents the LLM from generating its own Observation -
        # we inject the real tool result instead.

        response = ollama_chat_traced(
            model=MODEL,
            messages=[{"role": "user", "content": full_prompt}],
            options={"stop": ["\nObservation:"], "temperature": 0}, 
        )
        output = response.message.content
       
        print(f"LLM Output:\n{output}")


        print(f" [Parsing] Looking for the final answer in the LLM output...")
        final_answer_match = re.search(r"Final Answer:\s*(.+)", output)
        if final_answer_match:
            final_answer = final_answer_match.group(1).strip()
            print("\n" + "-"*20 + "\n")
            print(f" [Parsing] Final answer found: {final_answer}")
            return final_answer
        

        # Parse too calls from raw text with regex - this is brittle but serves as an example of how to do it without langchain's tool calling format
        print(f" [Parsing] Looking for tool calls in the LLM output...")
        
        action_match = re.search(r"Action:\s*(.+)", output)
        action_input_match = re.search(r"Action Input:\s*(.+)", output)

        if not action_match and  not action_input_match:
            
            print(
                " [Parsing] Error : could not  parse Action or Action Input from the LLM output. Please check if the LLM is following the specified format strictly. If the issue persists, consider adding more examples to the prompt to guide the LLM's output format."
            )
            break

        tool_name = action_match.group(1).strip()
        tool_input_raw = action_input_match.group(1).strip()

        print(f" [Parsing] Tool call found - Tool: {tool_name}, Raw Input: {tool_input_raw}")


        raw_args = [x.strip() for x in tool_input_raw.split(",")]
        args  = [x.split("=", 1)[-1].strip().strip("'\"") for x in raw_args]
        
        print(f" [Tool Execution] Calling tool {tool_name} with args {args}...")
        if tool_name not in tools:
            orbservation = f"Error: tool {tool_name} not found"
        else:
            orbservation = str(tools[tool_name](*args))
        print(f" [Tool Execution] Observation: {orbservation}")
        scratchpad += output + f"\nObservation: {orbservation}\nThought: "

        



    

        




if __name__ == "__main__":
    print("Hello from langchain-course!")
    result = run_agent("What is the price of a laptop for a gold member?")

