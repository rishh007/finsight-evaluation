from state import FinanceAgentState
import re
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException,Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, Any, List,Tuple
import json
from datetime import datetime,timedelta
from langchain_core.messages import AIMessage, HumanMessage, BaseMessage
import asyncio
from pathlib import Path
from database import db, init_db, close_db
from contextlib import asynccontextmanager
import re
from state import FinanceAgentState
from workflows.extract_entities import extract_entities_node
from workflows.get_stock_data_and_chart import get_stock_data_and_chart_node
from workflows.get_financial_news import get_financial_news_node
from workflows.get_sec_filing_section import get_sec_filing_section_node
from workflows.curate_report import curate_report_node
from workflows.rag_filing_analysis import run_rag_query
from langchain_ollama import OllamaLLM
from fastapi.staticfiles import StaticFiles
from bson import ObjectId
from fastapi.responses import Response,FileResponse
from dotenv import load_dotenv
from langchain_groq import ChatGroq
load_dotenv()

try:
    # llm = ChatGroq(model="llama-3.3-70b-versatile", format="json")
    # llm = OllamaLLM(model="llama3", format="json")
    llm = OllamaLLM(model="llama3")
    print("✓ Claude initialized")
except Exception as e:
    print(f"✗ Error initializing Claude: {e}")
    llm = None


def non_financial_query_node(state: FinanceAgentState) -> dict:
    """Return a canned response for queries that are clearly non-financial or failed classification."""
    
    response = "🤖 **Sorry!** My focus is financial analysis. Please ask me about a specific company's stock, news, or SEC filings (e.g., 'Show me Apple's stock chart' or 'What are the risks in Microsoft's 10-K?')."
    
    return {
        "final_answer": response,
        "user_friendly_message": response,
        "messages": [AIMessage(content=response)]
    }

def is_non_financial_query(query: str) -> bool:
    keywords = [
        "weather", "joke", "capital of",
        "cook", "recipe", "sports",
        "football", "basketball", "cricket"
    ]
    return any(k in query.lower() for k in keywords)

def check_for_chart_keywords(query: str) -> bool:
    query = query.lower()
    return any(keyword in query for keyword in ["chart", "plot", "graph", "visualize", "visualise"])


def classify_intent(state: FinanceAgentState) -> dict:
    """Classify user intent using LLM"""
    user_query = state["user_query"]

    # Deterministic pre-routing (for evaluation stability)

    if is_non_financial_query(user_query):
        return {"intent": "non_financial_query", "messages": [HumanMessage(content=user_query)]}

    if re.search(r"\b(chart|plot|graph)\b", user_query.lower()):
        return {"intent": "get_stock_data_and_chart", "create_chart": True, "messages": [HumanMessage(content=user_query)]}

    if re.search(r"\b(news|headline|headlines|article|articles|developments|press|updates|announcement|announcements)\b", user_query.lower()):
        return {"intent": "get_financial_news", "messages": [HumanMessage(content=user_query)]}

    if re.search(r"\b(10-k|10-q|item 1a|risk factors|risks|md&a|extract)\b", user_query.lower()):
        return {"intent": "get_sec_filing_section", "messages": [HumanMessage(content=user_query)]}

    if re.search(r"\b(strategy|approach|view|position|plans|investments|technology|competitive|growth|cloud|battery|ai|metaverse|content|semiconductor)\b", user_query.lower()):
        return {"intent": "rag_filing_lookup", "messages": [HumanMessage(content=user_query)]}

    if re.search(r"\b(report|analyst report|analysis|full analysis|comprehensive|full report)\b", user_query.lower()):
            return {"intent": "get_report", "messages": [HumanMessage(content=user_query)]}

    if re.search(r"\b(hello|hi|hey|thanks|thank you|help|what can you do)\b", user_query.lower()):
        return {"intent": "greeting_help", "messages": [HumanMessage(content=user_query)]}

    
    
    few_shot_prompt = f"""
You are an expert at routing a user's query about financial analysis to the correct tool.

Your ONLY job is to return a JSON object with a single key, "step".

IMPORTANT:
- Return ONLY valid JSON.
- Do NOT include explanations.
- Do NOT include markdown.
- Do NOT include extra keys.
- Output must be a single JSON object with exactly one key: "step".

The JSON format must be:
{{"step": "<tool_name>"}}


You MUST choose exactly one of the following tools:
- get_sec_filing_section
- get_financial_news
- get_report
- greeting_help
- get_stock_data_and_chart
- rag_filing_lookup
- non_financial_query

STRICT RULES:

1. If the user wants to EXTRACT a specific SEC section 
   (e.g., "risk factors section", "Item 1A", "MD&A section", 
   "show me the 10-K section", "extract the 10-Q section"),
   return: get_sec_filing_section

2. If the user asks an ANALYTICAL or interpretive question about SEC filings 
   (e.g., "Why does Apple mention supply chain risk?", 
   "How does Microsoft describe AI strategy?", 
   "What concerns does Tesla highlight about regulation?"),
   return: rag_filing_lookup

3. If the user asks for stock metrics (price, P/E ratio, market cap),
   performance, or requests a chart/plot/graph,
   return: get_stock_data_and_chart

4. If the user asks for recent headlines or news,
   return: get_financial_news

5. If the user asks for a full, comprehensive, or detailed report,
   return: get_report

6. If the user greets, asks what you can do, or how to use the system,
   return: greeting_help

7. If the query is clearly unrelated to finance 
   (weather, cooking, jokes, geography, sports),
   return: non_financial_query

Examples:

Query: What were the business risks listed in Apple's (AAPL) most recent 10-K?
JSON: {{"step": "get_sec_filing_section"}}

Query: How does Apple describe their AI strategy?
JSON: {{"step": "rag_filing_lookup"}}

Query: What is the current P/E ratio for NVIDIA (NVDA)?
JSON: {{"step": "get_stock_data_and_chart"}}

Query: Summarize recent news about Tesla (TSLA).
JSON: {{"step": "get_financial_news"}}

Query: Generate a full analyst report for Salesforce (CRM).
JSON: {{"step": "get_report"}}

Query: Hello, can you help me?
JSON: {{"step": "greeting_help"}}

Query: Tell me a joke
JSON: {{"step": "non_financial_query"}}

Now classify the following:

Query: {user_query}
JSON:
"""
# Initialize LLM

    try:
        response_str = llm.invoke(few_shot_prompt)
        decision_json = json.loads(response_str)
        intent = decision_json["step"]
    except Exception as e:
        print(f"Intent classification error: {e}")
        intent = "greeting_help"
    
    updates = {
        "intent": intent,
        "messages": [HumanMessage(content=user_query)],
    }
    
    if intent == "get_stock_data_and_chart":
        is_chart_requested = check_for_chart_keywords(user_query)
        updates["create_chart"] = is_chart_requested
    
    return updates

def merge_entities(state, updates):
    """Safely merge new entities without overwriting previous ones with None"""
    if updates is None:
        return state

    if updates.get("company_name"):
        state["company_name"] = updates["company_name"]

    if updates.get("ticker"):
        state["ticker"] = updates["ticker"]

    if updates.get("intent"):
        state["intent"] = updates["intent"]
    
    # Handle chart flag
    if "create_chart" in updates:
        state["create_chart"] = updates["create_chart"]
    
    # Handle filing type and section
    if updates.get("filing_type"):
        state["filing_type"] = updates["filing_type"]
    
    if updates.get("section"):
        state["section"] = updates["section"]
    
    if updates.get("time_period"):
        state["time_period"] = updates["time_period"]

    return state

def greeting_help_node(state: FinanceAgentState) -> dict:
    """Return initial greeting with full capabilities - only for first interaction"""
    
    instructions = """Hello! 😉

I am FinSight 💰📈 - your personal Financial Analyst ...

Here are some things you can ask me:
- Generate a stock performance chart for Amazon (AMZN)
- What are the risks in Microsoft's latest 10-K filing?
- Summarize recent news about Tesla (TSLA)
- What is the current P/E ratio for NVIDIA (NVDA)?
- Generate a full analyst report for Salesforce (CRM)
- How does Microsoft describe their cybersecurity risks?"""
    
    return {
        "final_answer": instructions,
        "user_friendly_message": instructions,
        "messages": [AIMessage(content=instructions)]
    }

def conversational_llm_node(state: FinanceAgentState) -> dict:
    """Fallback conversational responses using LLM for natural dialogue"""
    
    # Build conversation history
    history = ""
    for msg in state["messages"][-6:]:  # Last 6 messages for context
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        history += f"{role}: {msg.content}\n"
    
    # System prompt with capabilities
    system_prompt = f"""You are FinSight 💰📈, a friendly financial analysis AI assistant.

YOUR CAPABILITIES:
✅ Generate stock performance charts (need ticker symbol like AAPL, TSLA)
✅ Get current stock data: price, P/E ratio, market cap
✅ Fetch recent financial news about companies
✅ Extract SEC filing sections (10-K, 10-Q risk factors, business description, etc.)
✅ Answer analytical questions about SEC filings using semantic search
✅ Generate comprehensive analyst reports combining all data

CONVERSATION RULES:
- Be warm, conversational, and helpful
- Keep responses brief (2-4 sentences max)
- If user asks about a company, remind them to include ticker symbol
- Never make up stock prices, financial data, or news
- Guide users toward your capabilities naturally
- If they thank you or make small talk, respond naturally then suggest next steps
- For vague questions, ask for specific company/ticker

Previous conversation:
{history}

User's latest message: {state["user_query"]}

Respond naturally and guide them to use your features:"""
    
    try:
        if llm:
            # Use LLM without JSON format for natural conversation
            # llm_conversational = ChatGroq(model="llama-3.3-70b-versatile")  # No format constraint
            llm_conversational = OllamaLLM(model="llama-3")  # No format constraint
            response = llm_conversational.invoke(system_prompt)
            
            # Clean up response if needed
            response = response.strip()
            
            print(f"💬 Conversational LLM response: {response[:100]}...")
            
            return {
                "final_answer": response,
                "user_friendly_message": response,
                "messages": [AIMessage(content=response)]
            }
        else:
            # Fallback if LLM not available
            fallback = "I'm here to help with financial analysis! Ask me about any publicly traded company (include the ticker symbol like AAPL or TSLA)."
            return {
                "final_answer": fallback,
                "user_friendly_message": fallback,
                "messages": [AIMessage(content=fallback)]
            }
            
    except Exception as e:
        print(f"⚠️ Conversational LLM error: {e}")
        fallback = "I'm your financial analyst! Try asking me about a specific company's stock, news, or SEC filings."
        return {
            "final_answer": fallback,
            "user_friendly_message": fallback,
            "messages": [AIMessage(content=fallback)]
        }
    
def create_user_friendly_message(intent: str, state: dict) -> str:
    """Create user-friendly messages based on intent and data"""
    company_name = state.get("company_name", "the company")
    ticker = state.get("ticker", "")
    
    if intent == "get_stock_data_and_chart":
        metrics = state.get("structured_data") or {}
        current_price = metrics.get("current_price", "N/A")
        pe_ratio = metrics.get("pe_ratio", "N/A")
        market_cap = metrics.get("market_cap", "N/A")
        
        # Format market cap
        if isinstance(market_cap, (int, float)) and market_cap > 0:
            if market_cap >= 1e12:
                market_cap_str = f"${market_cap/1e12:.2f}T"
            elif market_cap >= 1e9:
                market_cap_str = f"${market_cap/1e9:.2f}B"
            else:
                market_cap_str = f"${market_cap/1e6:.2f}M"
        else:
            market_cap_str = str(market_cap)
        
        if state.get("create_chart"):
            message = f"📊 Here's the stock performance for **{company_name}** ({ticker}):\n\n"
        else:
            message = f"📈 Here are the key metrics for **{company_name}** ({ticker}):\n\n"
        
        message += f"💵 **Current Price:** ${current_price}\n"
        message += f"📊 **Market Cap:** {market_cap_str}\n"
        message += f"📉 **P/E Ratio:** {pe_ratio}\n"
        
        if state.get("data_range"):
            message += f"\n📅 Data Range: {state.get('data_range')}"
        
        return message
    
    elif intent == "get_financial_news":
        news_results = state.get("news_results", [])
        if news_results:
            message = f"📰 I found **{len(news_results)}** recent news articles about **{company_name}**. Here's what's happening:"
        else:
            message = f"📰 No recent news found for {company_name}."
        return message
    
    elif intent == "get_sec_filing_section":
        filing_type = state.get("filing_type", "10-K")
        section = state.get("section", "")
        tool_result = state.get("tool_result")

        if not tool_result:
            return f"I couldn't retrieve the {filing_type} filing for {company_name}. It may not be available."

        preview = tool_result[:500] + "..." if len(tool_result) > 500 else tool_result

        message = f"📋 Here's what I found in **{company_name}'s** latest **{filing_type}** filing"
        if section:
            message += f" ({section})"
        message += f":\n\n{preview}"

        return message
    
    elif intent == "get_report":
        message = f"📊 I've generated a comprehensive financial analysis report for **{company_name}**.\n\n"
        message += "The report includes:\n"
        message += "• Key business risks from SEC filings\n"
        message += "• Recent market performance and metrics\n"
        message += "• Latest news and market catalysts\n\n"
        message += "You can download the full report below."
        return message
    
    elif intent == "rag_filing_lookup":
      return state.get("rag_answer", "I could not find any matching filing information.")

    
    return state.get("final_answer", "I've processed your request.")


async def rag_filing_lookup_node(state: FinanceAgentState) -> dict:
    try:
        ticker = state.get("ticker")
        query = state.get("user_query")
        
        # Validate ticker exists
        if not ticker:
            error_message = "I need a company ticker symbol (e.g., AAPL, MSFT) to search their SEC filings. Please include a ticker in your question."
            print(f"✗ RAG lookup failed: No ticker provided")
            return {
                "rag_answer": None,
                "final_answer": error_message,
                "user_friendly_message": error_message,
                "messages": []
            }
        
        print(f"🔍 Running RAG query for {ticker}...")
        print(f"   Query: {query[:100]}...")
        
        print(f"🔍 Running RAG query for {ticker}...")
        print(f"   Query: {query[:100]}...")

        # Call RAG function
        rag_answer = run_rag_query(query, ticker)
        
        # Check if answer is valid
        if not rag_answer or rag_answer.strip() == "":
            error_message = f"I couldn't find relevant information in {ticker}'s SEC filings for your query."
            print(f"⚠️  RAG returned empty answer")
            return {
                "rag_answer": None,
                "final_answer": error_message,
                "user_friendly_message": error_message,
                "messages": []
            }
        
        # Check for error messages from RAG
        if rag_answer.startswith("Error:") or "error" in rag_answer.lower()[:50]:
            print(f"⚠️  RAG returned error: {rag_answer[:100]}")
            return {
                "rag_answer": rag_answer,
                "final_answer": rag_answer,
                "user_friendly_message": rag_answer,
                "messages": []
            }
        
        print(f"✓ RAG returned {len(rag_answer)} characters")
        
        # Format answer nicely
        formatted_answer = f"📄 Based on {ticker}'s SEC filings:\n\n{rag_answer}"
        
        return {
            "rag_answer": rag_answer,
            "final_answer": formatted_answer,
            "user_friendly_message": formatted_answer,
            "messages": []
        }
        
    except FileNotFoundError as e:
        error_message = f"I couldn't find SEC filing documents for {state.get('ticker', 'this company')}. The filing may not be available in my database."
        print(f"✗ File not found: {e}")
        return {
            "rag_answer": None,
            "final_answer": error_message,
            "user_friendly_message": error_message,
            "messages": []
        }
        
    except Exception as e:
        error_message = f"I encountered an error while searching the SEC filings: {str(e)}"
        print(f"✗ RAG error: {e}")
        import traceback
        traceback.print_exc()
        return {
            "rag_answer": None,
            "final_answer": error_message,
            "user_friendly_message": error_message,
            "messages": []
        }

def detect_follow_up(state: FinanceAgentState) -> bool:
    """
    Detect if this is a follow-up question that references previous context
    """
    query_lower = state["user_query"].lower()
    
    follow_up_indicators = [
        # Continuation words
        "also", "and", "now", "then", "next",
        # Comparative words
        "what about", "how about", "versus", "vs", "compared to", "compare",
        # Additive words
        "too", "as well", "additionally",
        # Reference words
        "same for", "do the same", "repeat for"
    ]
    
    return any(indicator in query_lower for indicator in follow_up_indicators)


def resolve_coreferences(query: str, state: FinanceAgentState) -> str:
    """
    Replace pronouns and references with actual entity names from context
    
    Examples:
    - "What about its revenue?" -> "What about Microsoft's revenue?"
    - "Show me their risks" -> "Show me Apple's risks"
    - "Compare it to Tesla" -> "Compare Microsoft to Tesla"
    """
    resolved_query = query
    last_company = state.get("company_name")
    last_ticker = state.get("ticker")
    
    if not last_company:
        return query  # Nothing to resolve
    
    # Pronoun mappings
    possessive_pronouns = {
        r'\bits\b': f"{last_company}'s",
        r'\btheir\b': f"{last_company}'s",
        r'\bits\'\b': f"{last_company}'s",
    }
    
    subject_pronouns = {
        r'\bit\b': last_company,
        r'\bthey\b': last_company,
        r'\bthem\b': last_company,
    }
    
    references = {
        r'\bthat company\b': last_company,
        r'\bthis company\b': last_company,
        r'\bthe company\b': last_company,
        r'\bsame company\b': last_company,
    }
    
    # Apply replacements (case-insensitive)
    for pattern, replacement in {**possessive_pronouns, **subject_pronouns, **references}.items():
        resolved_query = re.sub(pattern, replacement, resolved_query, flags=re.IGNORECASE)
    
    print(f"🔄 Resolved: '{query}' -> '{resolved_query}'")
    return resolved_query


def extract_entities_with_context(state: FinanceAgentState) -> dict:
    """
    Enhanced entity extraction that considers conversational context
    
    Priority order:
    1. Explicitly mentioned entities in current query
    2. Entities from previous turn (if follow-up detected)
    3. Default to None
    """
    # First, run normal entity extraction
    entities = extract_entities_node(state) or {}

    # Guarantee structured keys
    entities.setdefault("ticker", None)
    entities.setdefault("company_name", None)
    entities.setdefault("filing_type", None)
    entities.setdefault("section", None)
    
    # Check if this is a follow-up question
    is_follow_up = detect_follow_up(state)
    
    # If no entities found AND this is a follow-up AND we have previous context
    if is_follow_up:
        if not entities.get("ticker") and state.get("ticker"):
            print(f"💡 Follow-up detected - using previous ticker: {state.get('ticker')}")
            entities["ticker"] = state.get("ticker")
            entities["company_name"] = state.get("company_name")
        
        if not entities.get("filing_type") and state.get("filing_type"):
            entities["filing_type"] = state.get("filing_type")
    
    # Handle implicit references (no company mentioned at all)
    query_lower = state["user_query"].lower()

    has_pronoun = bool(re.search(r"\b(it|its|they|their|them)\b", query_lower))
    has_reference = bool(re.search(r"\b(that company|this company|the company)\b", query_lower))

    if (has_pronoun or has_reference) and not entities.get("ticker") and state.get("ticker"):
        print(f"💡 Pronoun/reference detected - using previous ticker: {state.get('ticker')}")
        entities["ticker"] = state.get("ticker")
        entities["company_name"] = state.get("company_name")
    
    return entities


async def process_query(state: FinanceAgentState) -> FinanceAgentState:
    """Process a query through the agent workflow"""
    
    # Extract entities
    state.update(extract_entities_with_context(state))
    
    # Classify intent
    state.update(classify_intent(state))
    
    intent = state.get("intent")
    print(f"   Intent: {intent}")
    
    # STEP 4: Route based on intent (same as before)
    print(f"🚀 Step 4: Executing {intent}...")
    
    if intent == "greeting_help":
        state.update(greeting_help_node(state))
        
    elif intent == "get_stock_data_and_chart":
        result = await asyncio.to_thread(get_stock_data_and_chart_node, state)
        state.update(result)
        friendly_message = create_user_friendly_message(intent, state)
        state["user_friendly_message"] = friendly_message
        
    elif intent == "get_financial_news":
        result = await asyncio.to_thread(get_financial_news_node, state)
        state.update(result)
        friendly_message = create_user_friendly_message(intent, state)
        state["user_friendly_message"] = friendly_message
        
    elif intent == "get_sec_filing_section":
        result = await asyncio.to_thread(get_sec_filing_section_node, state)
        state.update(result)
        friendly_message = create_user_friendly_message(intent, state)
        state["user_friendly_message"] = friendly_message
        
    elif intent == "get_report":
        # Execute report workflow
        state.update(get_stock_data_and_chart_node(state))
        state.update(get_financial_news_node(state))
        state.update(get_sec_filing_section_node(state))
        state.update(curate_report_node(state))
        friendly_message = create_user_friendly_message(intent, state)
        state["user_friendly_message"] = friendly_message

    elif intent == "rag_filing_lookup":
        result = await rag_filing_lookup_node(state)
        state.update(result)
        friendly_message = create_user_friendly_message(intent, state)
        state["user_friendly_message"] = friendly_message

    
    
    return state
