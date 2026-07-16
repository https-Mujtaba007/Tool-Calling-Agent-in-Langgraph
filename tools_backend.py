from langgraph.graph import StateGraph,START,END
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage,HumanMessage,SystemMessage
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
import requests

from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
load_dotenv()

llm= ChatGroq( 
    model = 'qwen/qwen3-32b'
    )



search_tool= DuckDuckGoSearchRun(region= 'us-en')

@tool
def calculator(first_num: float, second_num: float, operation: str)->dict:
    """   
    Perform a basic arithmetic operation on two numbers.
    Supported operations are : add, subtract, multiply, divide
    """

    try:
        if operation == 'add':
            result = first_num + second_num
        elif operation == 'subtract':
            result= first_num - second_num 
        elif operation == 'multiply':
            result= first_num * second_num
        elif operation == 'divide':
            if second_num==0:
               return{'error': 'Number cannot be divided by zero'}
            result= first_num / second_num 
        else:
            return{'error': f"unsupported operation '{operation}'"}

        return {'first_num': first_num, 'second_num': second_num, 'operation': operation, 'result': result}    
    except Exception as e:
        return {'error': str(e)}


@tool 
def stock_price(symbol:str)->dict:

    """ 
    Fetch latest stock price for given symbopl (eg , AAPL, TSLA)
    using alpha vantage with api key in URL
    """
    url= f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=6EGFOUT9OJDT00MN"
    r=  requests.get(url)
    return r.json



tools = [stock_price, search_tool, calculator]

llm_with_tools= llm.bind_tools(tools)



class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# def chat_node(state:ChatState):

#     """ LLM node that may answer or request a too call"""
#     messages= state['messages']

#     response= llm_with_tools.invoke(messages)

#     return{'messages': [response]}




def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call"""
    messages = state['messages']
    
    system_msg = SystemMessage(content="""You have access to these tools: stock_price, search_tool, calculator.

When search_tool returns results, they will be unstructured text snippets from search engines — this is normal and expected. Do NOT say "not enough information" just because the format isn't a clean list.

Instead:
1. Read through the entire search result text carefully
2. Extract the key facts, events, or headlines mentioned
3. Summarize them clearly for the user in 2-4 bullet points or sentences
4. Only say information is insufficient if the search result is truly empty or completely irrelevant

Always attempt to answer using whatever relevant information is present in the tool output.""")
    
    response = llm_with_tools.invoke([system_msg] + messages)
    
    return {'messages': [response]}

tool_node = ToolNode(tools)


conn = sqlite3.connect(database='chatbot.db', check_same_thread= False)

checkpointer= SqliteSaver(conn=conn)

graph = StateGraph(ChatState)

graph.add_node('chat_node', chat_node)
graph.add_node('tools', tool_node)

graph.add_edge(START, 'chat_node')

graph.add_conditional_edges('chat_node', tools_condition)

graph.add_edge('tools', 'chat_node')

graph.add_edge('chat_node', END)

chatbot= graph.compile(checkpointer=checkpointer)



def retrieve_all_threads():
    all_threads= set()
    for checkpoint in checkpointer.list((None)):
        all_threads.add(checkpoint.config['configurable']['thread_id'])
    return list(all_threads)    
