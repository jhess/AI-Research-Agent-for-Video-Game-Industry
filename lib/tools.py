import os
from datetime import datetime
from typing import List, Dict
from tavily import TavilyClient
import chromadb
from chromadb.utils import embedding_functions
from chromadb.api.models.Collection import Collection
from lib.llm import LLM
from lib.tooling import Tool, tool
from lib.memory import LongTermMemory, MemoryFragment
from lib.parsers import EvaluationReport, PydanticOutputParser

@tool
def retrieve_game(query : str):
    """
    Tool Docstring:
    Semantic search: Finds most results in the vector DB
    args:
    - query: a question about game industry. 

    You'll receive results as list. Each element contains:
    - Platform: like Game Boy, Playstation 5, Xbox 360...)
    - Name: Name of the Game
    - YearOfRelease: Year when that game was released for that platform
    - Description: Additional details about the game
    """

    # It should use chroma client and collection you created
    chroma_client = chromadb.PersistentClient(path="chromadb")
    collection = chroma_client.get_collection("udaplay")

    result = collection.query(
        query_texts=[query],
        include=['metadatas', 'documents', 'distances']
    )

    return result['metadatas'][0]

@tool
def evaluate_retrieval(question : str, retrieved_docs : List[Dict]):
   """
   Tool Docstring:
      Based on the user's question and on the list of retrieved documents, 
      it will analyze the usability of the documents to respond to that question.
      args: 
      - question: original question from user
      - retrieved_docs: retrieved documents most similar to the user query in the Vector Database
      The result includes:
      - useful: whether the documents are useful to answer the question
      - description: description about the evaluation result
   """

   judge_prompt = f"""
   Your task is to evaluate if the documents are enough to respond the query.
   Give a detailed explanation, so it's possible to take an action to accept it or not.

   User Query: {question}
   Documents: {retrieved_docs}

   Rate the response on:
   1. Usefulness: Are the documents are useful to answer the question?

   Provide your evaluation with a brief explanation as well as a simple yes or no if the documents
   were sufficient or not to answer the question.
   """
   llm_judge = LLM(model="gpt-4o-mini")
   # Use structured output with Pydantic model
   judge_response = llm_judge.invoke(
      input=judge_prompt,
      response_format=EvaluationReport
   )

   # Parse the structured response
   parser = PydanticOutputParser(model_class=EvaluationReport)
   try:
      evaluation = parser.parse(judge_response)
   except Exception as e:
      print(f"Debug: Structured parsing error: {e}")
      print(f"Debug: Judge response content: {judge_response.content}")
      
      # Fallback evaluation based on simple heuristics
      useful_docs = any(keyword in agent_response.lower() 
                        for keyword in ["yes", "accurate"])
      
      evaluation = EvaluationReport(
            useful=useful_docs,
            explanation=f"Fallback evaluation due to parsing error: {str(e)}"
      )

   return evaluation

@tool
def game_web_search(question : str) -> Dict:
   """
   Tool Docstring:
      Semantic search: Finds most results in the vector DB
      args:
      - question: a question about game industry.
   """
   api_key = os.getenv("TAVILY_API_KEY")
   client = TavilyClient(api_key=api_key)
   
   # Perform the search using Tavily Client
   search_result = client.search(
      query=question,
      search_depth="advanced",
      include_answer=True,
      include_raw_content=False,
      include_images=False
   )
   
   # Format the results
   formatted_results = {
      "answer": search_result.get("answer", ""),
      "results": search_result.get("results", []),
      "search_metadata": {
         "timestamp": datetime.now().isoformat(),
         "query": question
      }
   }
   
   return formatted_results

def build_memory_registration_tool(ltm:LongTermMemory, owner:str, namespace:str):
    """
    Create a tool for agents to register new memories.
    
    This factory function creates a tool that allows AI agents to store new
    information about users in the long-term memory system. The tool is
    pre-configured with specific owner and namespace parameters.
    
    Args:
        ltm (LongTermMemory): The memory system instance to use
        owner (str): User identifier for memory ownership
        namespace (str): Namespace for organizing memories
        
    Returns:
        Tool: A configured tool for memory registration
    """
    def _register(content:str):
        ltm.register(
            MemoryFragment(
                content=content, 
                owner=owner,
                namespace=namespace
            )
        )
        return "Saved new memory"

    return Tool(
        func=_register, 
        name="register_memory", 
        description=(
            "Register a new memory or preference about the user, " 
            "so it can be useful later as context.\n"
            "Args:\n"
            "    content: The information to save"
        )
    )

def build_memory_search_tool(ltm:LongTermMemory, owner:str, namespace:str):
    """
    Create a tool for agents to search existing memories.
    
    This factory function creates a tool that allows AI agents to retrieve
    relevant memories from the long-term memory system based on semantic
    similarity to a search query.
    
    Args:
        ltm (LongTermMemory): The memory system instance to use
        owner (str): User identifier for memory ownership
        namespace (str): Namespace to search within
        
    Returns:
        Tool: A configured tool for memory search
    """
    def _search(content:str):
        result = ltm.search(
            query_text=content,
            owner=owner,
            namespace=namespace,
            limit=3,
        )
        return str(tuple(zip(result.fragments, result.metadata['distances'])))

    return Tool(
        func=_search, 
        name="search_memory", 
        description=(
            "Search for a stored memory or preference about the user, " 
            "so it's useful as a context.\n"
            "Args:\n"
            "    content: The information to look for"
        )
    )