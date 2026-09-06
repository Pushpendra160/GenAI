from dotenv import load_dotenv
load_dotenv()
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver  
# import streamlit as st


search=GoogleSerperAPIWrapper()

model = ChatGroq(model="openai/gpt-oss-20b")

agent= create_agent(
    model=model,
    tools=[search.run],
    system_prompt="You are a agent and can search any question on google",
     checkpointer=InMemorySaver(),
)
thread_config = {"configurable": {"thread_id": "1"}}
# question = "what is contact details of ikounselor ed tech"
# res=agent.invoke({
#     "messages":[{"role":"user","content":question}]
# })
while True:
    query = input("User : ")
    if(query.lower()=="quit"):
        print("Good Bye")
        break
    
    res= agent.invoke({"messages":[{"role":"user","content":query}]},thread_config)
    print("AI:", res["messages"][-1].content)
    
    
