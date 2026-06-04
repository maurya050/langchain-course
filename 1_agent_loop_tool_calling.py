from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"


@tool
def get_product_price(product_name: str) -> float:
    """A tool to get the price of a product."""
    # In a real implementation, this would query a database or an API.
    prices = {
        "laptop": 999.0,
        "smartphone": 499.0,
        "headphones": 199.0
    }
    return prices.get(product_name.lower(), 0.0)

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """A tool to apply a discount to a price."""
    discounts = {
        "gold": 0.20,
        "silver": 0.10,
        "bronze": 0.05
    }
    discount = discounts.get(discount_tier.lower(), 0.0)
    return round(price * (1 - discount), 2) 


# agent loop
@traceable(name="agent_loop_tool_calling", project="Agent-Under-the-Hood")
def run_agent(question: str) -> str:
    tools =[get_product_price, apply_discount]
    tool_dict = {tool.name: tool for tool in tools}
    llm = init_chat_model(f"ollama:{MODEL}", temperature=0)
    llm_with_tools = llm.bind_tools(tools)
    
    print(f"Question: {question}")
    print("-" * 50)
    messages = [SystemMessage(
        content=("You are a helpful assistant that answers questions about product prices and applies discounts for customers based on their membership tier." \
            "STRICT RULES - you must follow these exactly:\n"
            " 1. Use the get_product_price tool to find the price of the product.\n"
            " 2. Use the apply_discount tool to apply a discount to the price.\n"
            " 3. Always use the tools for calculations, never guess or make assumptions.\n" 
            " 4. Only call apply_discount after you have the price from get_product_price. and pass the exact price retured by get_product_price.\n "  
            " 5. Never calculate the discount manually, always use the apply_discount tool and pass the correct discount tier based on the customer's membership level mentioned in the question.\n"
            " 6. If the question does not mention a membership tier, ask user for the membership tier  - do NOT make assumptions.\n" 
            )
            ),
            HumanMessage(content=question)
        ]

    for iteration in range(1 , MAX_ITERATIONS+1):

        print(f"\n --- Iteration {iteration} ---")
        ai_message = llm_with_tools.invoke(messages)

        tool_calls = ai_message.tool_calls

        # if no tool calls, we assume the agent has generated the final answer
        if not tool_calls:
            print("Agent has generated the final answer.")
            print(f"Answer: {ai_message.content}")
            return ai_message.content


        # process only the first tool call - force one tool call per iteration
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"Tool called: {tool_name} with args: {tool_args}") 

        tool_to_use = tool_dict.get(tool_name)

        if tool_to_use is None:
            raise ValueError(f"Tool {tool_name} not found")
        
        observation = tool_to_use.invoke(tool_args)
        print(f"Observation: {observation}")
    
        # add the tool message and observation to the message history

        messages.append(ai_message) # add the ai message with tool call to the history
        # add the observation as a tool message to the history for the agent to see in the next iteration
        messages.append(ToolMessage(content=str(observation), tool_call_id=tool_call_id))

    print("ERROR: Max iterations reached without generating a final answer.")  
    return None

        




if __name__ == "__main__":
    print("Hello from langchain-course!")
    result = run_agent("What is the price of a laptop for a gold member?")

