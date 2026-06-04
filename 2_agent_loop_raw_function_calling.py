from dotenv import load_dotenv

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
    discounts = {
        "gold": 0.20,
        "silver": 0.10,
        "bronze": 0.05
    }
    discount = discounts.get(discount_tier.lower(), 0.0)
    return round(price * (1 - discount), 2) 

tools_for_llm = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "A tool to get the price of a product.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_name": {
                        "type": "string",
                        "description": "The name of the product to get the price for. e.g. laptop, smartphone, headphones"
                    }
                },
                "required": ["product_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "A tool to apply a discount to a price.",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {
                        "type": "number",
                        "description": "The price to apply the discount to."
                    },
                    "discount_tier": {
                        "type": "string",
                        "description": "The discount tier to apply. e.g. gold, silver, bronze"
                    }
                },
                "required": ["price", "discount_tier"]
            }
        }
    }
]

#NOTE:  Ollama can also automatically convert python functions to tools using the @tool decorator from langchain, 
# but here we are manually defining the tool schema to have more control and to demonstrate how to use custom tools with ollama.
# However, this requires your docstrings to follow the Google docstring format for ollama to be able to parse the function signature and arguments correctly.
#Ex: 
#. def get_product_price(product_name: str) -> float:
#    """A tool to get the price of a product.
#
#    Args:
#        product_name (str): The name of the product to get the price for. e.g. laptop, smartphone, headphones
#
#    Returns:
#        float: The price of the product.
#    """

# --- traced ollama agent loop with manual tool schema definition and raw function calling ---
# WITHOUT using langchain's create_agent or tool decorators - 
# we are directly using ollama's python SDK to demonstrate 
# the underlying mechanism of how an agent can call tools in a loop with raw function calling 
# and manual tool schema definition.
@traceable(name="Ollama Chat", run_type="llm")
def ollama_chat_traced(messages):
    response = ollama.chat(model=MODEL, messages=messages, tools=tools_for_llm)
    return response 

# agent loop
@traceable(name="Ollama Agent loop", project="Agent-Under-the-Hood")
def run_agent(question: str):
    
    tool_dict = {
        "get_product_price": get_product_price,
        "apply_discount": apply_discount
    }


    
    
    print(f"Question: {question}")
    print("-" * 50)
    messages = [
        {
            "role": "system",
            "content": ("You are a helpful assistant that answers questions about product prices and applies discounts for customers based on their membership tier." \
            "STRICT RULES - you must follow these exactly:\n"
            " 1. Use the get_product_price tool to find the price of the product.\n"
            " 2. Use the apply_discount tool to apply a discount to the price.\n"
            " 3. Always use the tools for calculations, never guess or make assumptions.\n" 
            " 4. Only call apply_discount after you have the price from get_product_price. and pass the exact price retured by get_product_price.\n "  
            " 5. Never calculate the discount manually, always use the apply_discount tool and pass the correct discount tier based on the customer's membership level mentioned in the question.\n"
            " 6. If the question does not mention a membership tier, ask user for the membership tier  - do NOT make assumptions.\n" 
            )
        },
        {"role": "user", "content": question}
    ]

    for iteration in range(1 , MAX_ITERATIONS+1):

        print(f"\n --- Iteration {iteration} ---")
        response = ollama_chat_traced(messages=messages)
        # ai_message = response['choices'][0]['message']
        # tool_calls = ai_message.get("tool_calls", [])
        ai_message = response.message
        tool_calls = ai_message.tool_calls

        # if no tool calls, we assume the agent has generated the final answer
        if not tool_calls:
            print("Agent has generated the final answer.")
            print(f"Answer: {ai_message.content}")
            return ai_message.content


        messages.append(ai_message)

        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            tool_args = tool_call.function.arguments

            print(f"Tool called: {tool_name} with args: {tool_args}")

            tool_to_use = tool_dict.get(tool_name)
            if tool_to_use is None:
                raise ValueError(f"Tool {tool_name} not found")

            observation = tool_to_use(**tool_args)
            print(f"Observation: {observation}")

            messages.append(
                {
                    "role": "tool",
                    "name": tool_name,
                    "content": str(observation)
                }
            )

    print("ERROR: Max iterations reached without generating a final answer.")  
    return None

        




if __name__ == "__main__":
    print("Hello from langchain-course!")
    result =  ("What is the price of a laptop for a gold member?")

