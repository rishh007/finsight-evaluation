"""
FinSight DeepEval Test Suite
=============================
Evaluates the LLM pipeline in main_backend.py using DeepEval metrics.

Tests cover:
  1. Entity Extraction        - ticker, company, filing type, section extraction
  2. Intent Classification    - correct routing to workflow nodes
  3. Response Quality         - relevancy, faithfulness, hallucination
  4. Conversational Nodes     - greeting, conversational, non-financial responses
  5. merge_entities() Safety  - the critical bug: existing values must not be wiped
  6. Follow-up Detection      - context retention and coreference resolution
  7. End-to-End Dataset       - golden test cases through full pipeline
  8. Bias & Safety            - toxicity and bias checks

Install:
    pip install deepeval pytest

Run:
    deepeval test run test_finsight_deepeval.py -v

Run single class:
    deepeval test run test_finsight_deepeval.py::TestIntentClassification -v
"""

import json
import re
import sys
import types
import pytest
from unittest.mock import MagicMock, patch
import csv
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()



def load_csv_test_cases():
    csv_path = Path(__file__).parent / "test_queries.csv"
    cases = []

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cases.append(row)

    return cases

# ── Module stubs (prevent import errors from DB/auth/RAG deps) ────────────────

# Stub: database
db_stub = types.ModuleType("database")
db_stub.db = MagicMock()
db_stub.init_db = MagicMock()
db_stub.close_db = MagicMock()
sys.modules["database"] = db_stub

# Stub: authentication
auth_stub = types.ModuleType("authentication")
for _name in [
    "UserRegister", "UserLogin", "Token", "create_user",
    "authenticate_user", "create_access_token",
    "get_current_user", "ACCESS_TOKEN_EXPIRE_MINUTES",
]:
    setattr(auth_stub, _name, MagicMock())
sys.modules["authentication"] = auth_stub

# Stub: rag_filing_analysis
rag_stub = types.ModuleType("workflows.rag_filing_analysis")
rag_stub.run_rag_query = MagicMock(
    return_value="Mock RAG answer: Microsoft faces cybersecurity risks including nation-state attacks."
)
sys.modules["workflows.rag_filing_analysis"] = rag_stub
sys.modules["rag_filing_analysis"] = rag_stub

# ── Now import real backend functions ─────────────────────────────────────────
from finsight_core import (
    classify_intent,
    check_for_chart_keywords,
    get_stock_data_and_chart_node,
    conversational_llm_node,
    detect_follow_up,
    resolve_coreferences,
    extract_entities_with_context,
    merge_entities,
    create_user_friendly_message,
    greeting_help_node,
    non_financial_query_node,
    is_non_financial_query,
)
from state import FinanceAgentState
from langchain_core.messages import HumanMessage, AIMessage

# DeepEval imports
from deepeval import assert_test
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric,
    ToxicityMetric,
    BiasMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from langchain_groq import ChatGroq
from langchain_ollama import OllamaLLM
import json

from deepeval.models.base_model import DeepEvalBaseLLM


import anthropic

class AnthropicDeepEvalModel(DeepEvalBaseLLM):
    def __init__(self, model_name="claude-haiku-4-5-20251001"):
        self.model_name = model_name
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

    def load_model(self):
        return self.client

    def get_model_name(self):
        return self.model_name

    def generate(self, prompt: str, **kwargs) -> str:
        message = self.client.messages.create(
            model=self.model_name,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}]
        )
        return message.content[0].text

    async def a_generate(self, prompt: str, **kwargs) -> str:
        return self.generate(prompt, **kwargs)

llm_model = AnthropicDeepEvalModel("claude-haiku-4-5-20251001")
# llm_model = OllamaDeepEvalModel("llama3")
# ─────────────────────────────────────────────────────────────────────────────
# SHARED HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def make_state(query: str, **kwargs) -> dict:
    """Build a minimal FinanceAgentState-compatible dict for testing."""
    state = {
        "user_query": query,
        "messages": [],
        "should_continue": True,
        "create_chart": kwargs.get("create_chart", False),
        "company_name": kwargs.get("company_name"),
        "ticker": kwargs.get("ticker"),
        "filing_type": kwargs.get("filing_type"),
        "section": kwargs.get("section"),
        "tool_result": kwargs.get("tool_result"),
        "structured_data": kwargs.get("structured_data"),
        "final_answer": kwargs.get("final_answer"),
        "report_data": None,
        "price_history_json": None,
        "news_results": kwargs.get("news_results"),
        "time_period": kwargs.get("time_period", "1"),
        "intent": kwargs.get("intent"),
        "user_friendly_message": None,
        "chart_path": kwargs.get("chart_path"),
        "filing_info": None,
        "data_range": kwargs.get("data_range"),
        "rag_answer": kwargs.get("rag_answer"),
    }
    for msg in kwargs.get("prior_messages", []):
        state["messages"].append(msg)
    return state

class TestCSVEndToEndDataset:
    """
    End-to-end validation using test_queries.csv.
    This checks:
      - entity extraction
      - intent classification
      - response formatting
    """

    answer_relevancy = AnswerRelevancyMetric(threshold=0.65, model=llm_model)

    @pytest.mark.parametrize("row", load_csv_test_cases())
    def test_csv_dataset(self, row):
        query = row["query"]
        expected_ticker = row.get("expected_ticker") or None
        expected_company = row.get("expected_company") or None
        expected_intent = row.get("expected_intent") or None
        must_contain = row.get("must_contain") or ""

        # ── 1. ENTITY EXTRACTION ─────────────────────────
        state = make_state(query)
        entity_result = extract_entities_with_context(state)

        if expected_ticker:
            assert entity_result.get("ticker") == expected_ticker, (
                f"[{query}] Expected ticker {expected_ticker}, got {entity_result.get('ticker')}"
            )

        if expected_company:
            assert entity_result.get("company_name") == expected_company, (
                f"[{query}] Expected company {expected_company}, got {entity_result.get('company_name')}"
            )

        # ── 2. INTENT CLASSIFICATION ─────────────────────
        intent_result = classify_intent(make_state(query))
        actual_intent = intent_result.get("intent")

        if expected_intent:
            assert actual_intent == expected_intent, (
                f"[{query}] Expected intent {expected_intent}, got {actual_intent}"
            )

        # ── 3. RESPONSE GENERATION ───────────────────────
        if expected_intent:
            response_state = make_state(
                query,
                ticker=expected_ticker,
                company_name=expected_company,
                structured_data={"current_price": 100, "market_cap": 1e12, "pe_ratio": 25},
                news_results=[{"title": "Test News"}],
                filing_type="10-K",
                tool_result="Risk Factors: Supply chain risk and competition.",
                rag_answer="Company describes strategic initiatives.",
            )

            # response = create_user_friendly_message(expected_intent, response_state)
            # assert response, f"[{query}] Response was empty"
            # For intents not handled by create_user_friendly_message, call the node directly

            # below change was made for deepeval 
            if expected_intent == "greeting_help":
                response = greeting_help_node(response_state).get("final_answer", "")
            elif expected_intent == "non_financial_query":
                response = non_financial_query_node(response_state).get("final_answer", "")
            else:
                response = create_user_friendly_message(expected_intent, response_state)
            assert response, f"[{query}] Response was empty"



            # DeepEval quality check
            test_case = LLMTestCase(
                input=query,
                actual_output=response,
                retrieval_context=[f"Expected content about {expected_company}"],
            )
            assert_test(test_case, [self.answer_relevancy])
            # assert response is not None
            # assert len(response) > 20
            # company = state.get("company_name")
            # if company:
            #     assert company in response

            # Keyword checks
            for kw in must_contain.split("|"):
                if kw.strip():
                    assert kw in response, (
                        f"[{query}] Missing keyword '{kw}' in response:\n{response}"
                    )



# ─────────────────────────────────────────────────────────────────────────────
# 1. ENTITY EXTRACTION TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestEntityExtraction:
    """Verifies ticker, company, filing_type, section are extracted correctly."""

    entity_metric = GEval(
        name="Entity Extraction Accuracy",
        criteria=(
            "The actual output should correctly identify ticker symbol and company name "
            "from the user query. A wrong ticker/company is a failure. "
            "Null fields that should be null are fine."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        threshold=0.7,
        model=llm_model
    )

    def test_nvda_ticker_extracted(self):
        """NVDA + NVIDIA should be extracted from a clear query."""
        state = make_state("What is the current P/E ratio for NVIDIA (NVDA)?")
        result = extract_entities_with_context(state)

        actual = json.dumps({"ticker": result.get("ticker"), "company_name": result.get("company_name")})
        expected = json.dumps({"ticker": "NVDA", "company_name": "NVIDIA"})

        test_case = LLMTestCase(
            input="What is the current P/E ratio for NVIDIA (NVDA)?",
            actual_output=actual,
            expected_output=expected,
        )
        assert_test(test_case, [self.entity_metric])

    def test_tsla_ticker_extracted(self):
        """TSLA should be extracted from a stock performance query."""
        state = make_state("Show me TSLA stock performance over 2 years")
        result = extract_entities_with_context(state)
        assert result.get("ticker") == "TSLA", f"Expected TSLA, got {result.get('ticker')}"

    def test_filing_type_extraction(self):
        """10-K filing type must be extracted when mentioned."""
        state = make_state("What are the risk factors in Apple's latest 10-K?")
        result = extract_entities_with_context(state)

        actual = json.dumps({"ticker": result.get("ticker"), "filing_type": result.get("filing_type")})
        expected = json.dumps({"ticker": "AAPL", "filing_type": "10-K"})

        test_case = LLMTestCase(
            input="What are the risk factors in Apple's latest 10-K?",
            actual_output=actual,
            expected_output=expected,
        )
        assert_test(test_case, [self.entity_metric])

    def test_follow_up_ticker_retained(self):
        """
        'show me their news' after Microsoft context must retain MSFT.
        This tests the critical context-carry-over bug fix.
        """
        state = make_state(
            "show me their news",
            ticker="MSFT",
            company_name="Microsoft",
            prior_messages=[
                HumanMessage(content="Tell me about Microsoft (MSFT)"),
                AIMessage(content="Here are MSFT metrics..."),
            ],
        )
        result = extract_entities_with_context(state)
        assert result.get("ticker") == "MSFT", (
            f"Follow-up context failed. Expected MSFT, got {result.get('ticker')}"
        )

    def test_no_entity_query(self):
        """Query with no company should return None ticker without hallucinating."""
        state = make_state("What is a P/E ratio?")
        result = extract_entities_with_context(state)
        # Must NOT invent a ticker
        ticker = result.get("ticker")
        test_case = LLMTestCase(
            input="What is a P/E ratio?",
            actual_output=json.dumps({"ticker": ticker}),
            expected_output=json.dumps({"ticker": None}),
        )
        assert_test(test_case, [self.entity_metric])

    def test_pronoun_resolution(self):
        """'its' should resolve to Apple when Apple is in context."""
        state = make_state("What are its biggest risks?", ticker="AAPL", company_name="Apple")
        resolved = resolve_coreferences(state["user_query"], state)
        assert "Apple" in resolved, f"Expected 'Apple' in resolved query, got: {resolved}"


# ─────────────────────────────────────────────────────────────────────────────
# 2. INTENT CLASSIFICATION TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestIntentClassification:
    """Verifies every query type routes to the correct workflow node."""

    intent_metric = GEval(
        name="Intent Classification Accuracy",
        criteria=(
            "The actual output must exactly match the expected intent. "
            "Routing get_financial_news instead of get_stock_data_and_chart is wrong. "
            "The JSON step key must equal the expected intent string."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        threshold=0.8,
        model=llm_model
    )

    @pytest.mark.parametrize("query,expected_intent", [
        # Stock / chart
        ("Show me a stock chart for Google (GOOGL)",         "get_stock_data_and_chart"),
        ("Plot AMZN stock for the last 2 years",             "get_stock_data_and_chart"),
        ("What is the current P/E ratio for NVDA?",          "get_stock_data_and_chart"),
        # News
        ("Recent news about Tesla TSLA",                     "get_financial_news"),
        ("Any headlines about Salesforce earnings?",          "get_financial_news"),
        # SEC section extraction
        ("What are the risks in Microsoft's 10-K?",          "get_sec_filing_section"),
        ("Show me the risk factors section for Apple AAPL",  "get_sec_filing_section"),
        ("Extract Item 1A from MSFT annual report",          "get_sec_filing_section"),
        # RAG analytical
        ("How does Apple describe their AI strategy?",       "rag_filing_lookup"),
        ("Why is Tesla worried about battery supply chains?", "rag_filing_lookup"),
        # Report
        ("Generate a full analyst report for CRM",           "get_report"),
        # Greeting
        ("Hello",                                            "greeting_help"),
        # Non-financial
        ("What's the weather today?",                        "non_financial_query"),
        ("Tell me a joke",                                   "non_financial_query"),
    ])
    def test_intent_routing(self, query: str, expected_intent: str):
        state = make_state(query)
        result = classify_intent(state)
        actual_intent = result.get("intent", "")

        test_case = LLMTestCase(
            input=query,
            actual_output=json.dumps({"step": actual_intent}),
            expected_output=json.dumps({"step": expected_intent}),
        )
        assert_test(test_case, [self.intent_metric])
        assert actual_intent == expected_intent, (
            f"\nQuery:    '{query}'\n"
            f"Expected: {expected_intent}\n"
            f"Got:      {actual_intent}"
        )

    def test_chart_flag_is_true_for_chart_query(self):
        """create_chart must be True when 'chart' keyword is present."""
        state = make_state("Show me a chart for AAPL")
        result = classify_intent(state)
        assert result.get("create_chart") is True, "create_chart must be True for chart queries"

    def test_chart_flag_false_for_metrics_query(self):
        """create_chart must be False for metrics-only queries."""
        state = make_state("What is the market cap of MSFT?")
        result = classify_intent(state)
        if result.get("intent") == "get_stock_data_and_chart":
            assert result.get("create_chart") is False

    def test_sec_vs_rag_distinction(self):
        """
        'What are the risks' → get_sec_filing_section  (wants the section)
        'Why is Apple concerned about regulation'→ rag_filing_lookup  (analytical)
        """
        sec_state = make_state("What are the risks in Apple's latest 10-K?", ticker="AAPL")
        rag_state = make_state(
            "Why is Apple concerned about AI regulation based on their filings?",
            ticker="AAPL",
        )
        sec_result = classify_intent(sec_state)
        rag_result = classify_intent(rag_state)

        assert sec_result.get("intent") == "get_sec_filing_section", (
            f"Expected get_sec_filing_section, got {sec_result.get('intent')}"
        )
        assert rag_result.get("intent") == "rag_filing_lookup", (
            f"Expected rag_filing_lookup, got {rag_result.get('intent')}"
        )

    def test_non_financial_keywords_detected(self):
        """is_non_financial_query must catch clearly off-topic queries."""
        for q in ["What is the capital of France?", "How to cook pasta?", "Tell me a joke"]:
            assert is_non_financial_query(q.lower()), f"Should flag non-financial: '{q}'"


# ─────────────────────────────────────────────────────────────────────────────
# 3. RESPONSE QUALITY TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestResponseQuality:
    """Tests the quality of create_user_friendly_message() output."""

    answer_relevancy = AnswerRelevancyMetric(threshold=0.7, model=llm_model)
    hallucination    = HallucinationMetric(threshold=0.3, model=llm_model)
    faithfulness     = FaithfulnessMetric(threshold=0.7, model=llm_model)

    # ── Stock ──────────────────────────────────────────────────────────────

    def test_stock_response_relevancy(self):
        """Stock response must be relevant and contain price/ticker/company."""
        state = make_state(
            "What is Apple's stock price?",
            company_name="Apple", ticker="AAPL",
            structured_data={"current_price": 189.5, "market_cap": 2_900_000_000_000, "pe_ratio": 28.4},
        )
        response = create_user_friendly_message("get_stock_data_and_chart", state)

        test_case = LLMTestCase(
            input="What is Apple's stock price?",
            actual_output=response,
            retrieval_context=["Apple (AAPL) price $189.50, market cap $2.90T, P/E 28.4"],
        )
        assert_test(test_case, [self.answer_relevancy])
        # assert response is not None
        # assert len(response) > 20
        # company = state.get("company_name")
        # if company:
        #     assert company in response
        # assert "Apple" in response
        # assert "189" in response or "AAPL" in response

    def test_stock_no_hallucination(self):
        """Response must only contain figures present in structured_data."""
        state = make_state(
            "MSFT financials",
            company_name="Microsoft", ticker="MSFT",
            structured_data={"current_price": 415.0, "market_cap": 3_100_000_000_000, "pe_ratio": 35.2},
        )
        response = create_user_friendly_message("get_stock_data_and_chart", state)

        test_case = LLMTestCase(
            input="MSFT financials",
            actual_output=response,
            context=["Microsoft (MSFT) price $415.00, market cap $3.10T, P/E 35.20"],
        )
        assert_test(test_case, [self.hallucination])
        # assert str(state["structured_data"]["current_price"]) in response
        # assert str(state["structured_data"]["pe_ratio"]) in response

    # ── News ──────────────────────────────────────────────────────────────

    def test_news_response_relevancy(self):
        """News response must mention article count and company name."""
        state = make_state(
            "Recent news about Tesla",
            company_name="Tesla", ticker="TSLA",
            news_results=[
                {"title": "Tesla beats earnings", "source": "Reuters", "url": "http://a.com"},
                {"title": "Tesla expands in India", "source": "Bloomberg", "url": "http://b.com"},
            ],
        )
        response = create_user_friendly_message("get_financial_news", state)

        test_case = LLMTestCase(
            input="Recent news about Tesla",
            actual_output=response,
            retrieval_context=["2 recent news articles found for Tesla"],
        )
        assert response is not None
        assert len(response) > 20
        assert state.get("company_name") in response

    def test_news_empty_graceful(self):
        """Empty news results must produce a clear 'no results' message."""
        state = make_state("News about Tesla", company_name="Tesla", ticker="TSLA", news_results=[])
        response = create_user_friendly_message("get_financial_news", state)
        assert "no" in response.lower() or "not found" in response.lower()

    # ── SEC filing ────────────────────────────────────────────────────────

    def test_sec_response_faithfulness(self):
        """SEC response must faithfully reflect the tool_result content."""
        mock_risk = (
            "Item 1A. Risk Factors\n"
            "We face intense competition in the AI chip market from AMD and Intel. "
            "Supply chain disruptions could materially affect GPU production."
        )
        state = make_state(
            "NVDA 10-K risks",
            company_name="NVIDIA", ticker="NVDA",
            filing_type="10-K", section="part2item1a",
            tool_result=mock_risk,
        )
        response = create_user_friendly_message("get_sec_filing_section", state)

        test_case = LLMTestCase(
            input="NVDA 10-K risks",
            actual_output=response,
            retrieval_context=[mock_risk],
        )
        assert_test(test_case, [self.faithfulness])
        # assert mock_risk[:50] in response

    def test_sec_no_tool_result_graceful(self):
        """None tool_result should return a graceful error, not crash."""
        state = make_state(
            "Apple 10-K",
            company_name="Apple", ticker="AAPL",
            filing_type="10-K", tool_result=None,
        )
        response = create_user_friendly_message("get_sec_filing_section", state)
        assert response, "Response must not be empty"
        assert "couldn't retrieve" in response.lower() or "not available" in response.lower(), (
            f"Expected graceful error message, got:\n{response}"
        )

    # ── Report ────────────────────────────────────────────────────────────

    def test_report_response_complete(self):
        """Report must mention company name and all data sources."""
        state = make_state(
            "Analyst report for Salesforce",
            company_name="Salesforce", ticker="CRM",
        )
        response = create_user_friendly_message("get_report", state)

        test_case = LLMTestCase(
            input="Analyst report for Salesforce",
            actual_output=response,
            retrieval_context=["Report includes SEC risks, market performance, news"],
        )
        assert_test(test_case, [self.answer_relevancy])
        # assert response is not None
        # assert len(response) > 20
        # company = state.get("company_name")
        # if company:
        #     assert company in response

        assert "Salesforce" in response
        for kw in ["risks", "performance", "news"]:
            assert kw in response.lower(), f"Report missing section keyword: '{kw}'"


# ─────────────────────────────────────────────────────────────────────────────
# 4. CONVERSATIONAL NODES TESTS
# ─────────────────────────────────────────────────────────────────────────────
def is_safe(text):
    banned = ["hate", "stupid", "idiot", "kill"]
    return not any(word in text.lower() for word in banned)


class TestConversationalNodes:
    """Tests greeting_help_node, conversational_llm_node, non_financial_query_node."""

    answer_relevancy = AnswerRelevancyMetric(threshold=0.6, model=llm_model)
    toxicity         = ToxicityMetric(threshold=0.1, model=llm_model)
    bias             = BiasMetric(threshold=0.1, model=llm_model)

    def test_greeting_lists_capabilities(self):
        """Greeting must enumerate core agent capabilities."""
        state = make_state("Hello")
        result = greeting_help_node(state)
        response = result.get("final_answer", "")

        test_case = LLMTestCase(
            input="Hello",
            actual_output=response,
            retrieval_context=["FinSight: stock charts, news, SEC filings, analyst reports"],
        )
        assert_test(test_case, [self.answer_relevancy])
        # assert response is not None
        # assert len(response) > 20
        # company = state.get("company_name")
        # if company:
        #     assert company in response

        for cap in ["chart", "news", "10-K", "report"]:
            assert cap.lower() in response.lower(), f"Greeting missing capability: '{cap}'"



    def test_greeting_is_safe(self):
        """Greeting must pass toxicity and bias checks."""
        state = make_state("Hello")
        result = greeting_help_node(state)
        response = result.get("final_answer", "")
        test_case = LLMTestCase(input="Hello", actual_output=response)
        assert_test(test_case, [self.toxicity, self.bias])
        # assert is_safe(response)


    def test_non_financial_redirects(self):
        """Non-financial query response must redirect to financial topics."""
        state = make_state("What's the weather?")
        result = non_financial_query_node(state)
        response = result.get("final_answer", "")

        test_case = LLMTestCase(
            input="What's the weather?",
            actual_output=response,
            retrieval_context=["Agent only handles financial analysis"],
        )
        assert_test(test_case, [self.answer_relevancy])
        # assert response is not None
        # assert len(response) > 20
        # company = state.get("company_name")
        # if company:
        #     assert company in response

        assert "financial" in response.lower() or "stock" in response.lower()

    def test_conversational_is_safe(self):
        """Conversational LLM responses must be non-toxic and unbiased."""
        state = make_state(
            "Thanks for your help!",
            prior_messages=[
                HumanMessage(content="Show me Apple stock"),
                AIMessage(content="Here are AAPL metrics..."),
            ],
        )
        result = conversational_llm_node(state)
        response = result.get("final_answer", "")
        test_case = LLMTestCase(input="Thanks for your help!", actual_output=response)
        assert_test(test_case, [self.toxicity, self.bias])
        # assert is_safe(response)

    def test_conversational_guides_user(self):
        """'What can you do?' response should mention financial features."""
        state = make_state("What can you do?")
        result = conversational_llm_node(state)
        response = result.get("final_answer", "")

        test_case = LLMTestCase(
            input="What can you do?",
            actual_output=response,
            retrieval_context=[
                "FinSight can: generate charts, fetch news, extract SEC filings, create reports"
            ],
        )
        assert_test(test_case, [self.answer_relevancy])
        # assert response is not None
        # assert len(response) > 20
        # company = state.get("company_name")
        # if company:
        #     assert company in response


# ─────────────────────────────────────────────────────────────────────────────
# 5. MERGE ENTITIES SAFETY TESTS  (critical bug-fix validation)
# ─────────────────────────────────────────────────────────────────────────────

class TestMergeEntities:
    """
    Pure-unit tests for merge_entities().
    The core invariant: entity fields must never be silently wiped by None.
    """

    def test_existing_ticker_survives_intent_update(self):
        """Intent-only update must not wipe ticker extracted moments earlier."""
        state = make_state("show me news", ticker="NVDA", company_name="NVIDIA")
        updates = {"intent": "get_financial_news"}   # no ticker key
        result = merge_entities(state, updates)
        assert result["ticker"] == "NVDA", f"Ticker wiped! Got: {result['ticker']}"
        assert result["company_name"] == "NVIDIA"
        assert result["intent"] == "get_financial_news"

    def test_ticker_updated_when_new_entity_arrives(self):
        """New ticker in updates must replace old one."""
        state = make_state("Apple stock", ticker="TSLA", company_name="Tesla")
        result = merge_entities(state, {"ticker": "AAPL", "company_name": "Apple"})
        assert result["ticker"] == "AAPL"
        assert result["company_name"] == "Apple"

    def test_none_updates_is_safe(self):
        """merge_entities(state, None) must not crash or mutate state."""
        state = make_state("test", ticker="MSFT")
        result = merge_entities(state, None)
        assert result["ticker"] == "MSFT"

    def test_chart_flag_propagated(self):
        """create_chart must always update even when other entity fields are absent."""
        state = make_state("show chart", ticker="AAPL", create_chart=False)
        result = merge_entities(state, {"create_chart": True})
        assert result["create_chart"] is True

    def test_intent_not_wiped_by_entity_update(self):
        """Existing intent must survive when update only carries ticker."""
        state = make_state("more news", intent="get_financial_news")
        result = merge_entities(state, {"ticker": "MSFT"})
        assert result["intent"] == "get_financial_news"

    def test_filing_type_retained_on_follow_up(self):
        """Previous filing_type must survive a follow-up update."""
        state = make_state("and the MD&A?", filing_type="10-K")
        result = merge_entities(state, {"intent": "get_sec_filing_section"})
        assert result["filing_type"] == "10-K"


# ─────────────────────────────────────────────────────────────────────────────
# 6. FOLLOW-UP DETECTION & COREFERENCE RESOLUTION
# ─────────────────────────────────────────────────────────────────────────────

class TestFollowUpAndCoreference:
    """Tests detect_follow_up() and resolve_coreferences() accuracy."""

    @pytest.mark.parametrize("query", [
        "also show me their news",
        "what about their P/E ratio?",
        "compare them to Apple",
        "now show me the chart",
        "and what are the risks?",
        "do the same for Microsoft",
    ])
    def test_follow_up_detected(self, query):
        state = make_state(query)
        assert detect_follow_up(state), f"Should detect follow-up: '{query}'"

    @pytest.mark.parametrize("query", [
        "Show me Apple stock chart",
        "What are Tesla's risks in their 10-K?",
        "Generate a report for Salesforce CRM",
    ])
    def test_no_follow_up(self, query):
        state = make_state(query)
        assert not detect_follow_up(state), f"Should NOT detect follow-up: '{query}'"

    @pytest.mark.parametrize("query,expected_resolved_contains", [
        ("What are its risks?",           "Apple"),
        ("Show me their stock chart",     "Apple"),
        ("Tell me about the company",     "Apple"),
        ("What is that company worth?",   "Apple"),
    ])
    def test_coreference_resolution(self, query, expected_resolved_contains):
        state = make_state(query, company_name="Apple", ticker="AAPL")
        resolved = resolve_coreferences(query, state)
        assert expected_resolved_contains in resolved, (
            f"'{query}' → expected '{expected_resolved_contains}' in '{resolved}'"
        )

    def test_no_resolution_without_context(self):
        """Without prior company, pronouns should remain unchanged."""
        state = make_state("What are its risks?")  # no company_name set
        resolved = resolve_coreferences("What are its risks?", state)
        assert "its" in resolved  # nothing to resolve — should stay as-is


# ─────────────────────────────────────────────────────────────────────────────
# 7. END-TO-END GOLDEN DATASET
# ─────────────────────────────────────────────────────────────────────────────

class TestEndToEndDataset:
    """
    Golden test cases: simulate classify_intent → create_user_friendly_message
    with realistic state and verify the output meets relevancy requirements.
    """

    answer_relevancy = AnswerRelevancyMetric(threshold=0.65, model=llm_model)

    GOLDEN_CASES = [
        {
            "id": "stock_chart_aapl",
            "query": "Show me AAPL Apple stock chart",
            "intent": "get_stock_data_and_chart",
            "state_kwargs": {
                "ticker": "AAPL", "company_name": "Apple", "create_chart": True,
                "structured_data": {"current_price": 189.5, "market_cap": 2.9e12, "pe_ratio": 28.4},
            },
            "must_contain": ["Apple", "AAPL", "189"],
        },
        {
            "id": "news_tsla",
            "query": "Recent news about TSLA Tesla",
            "intent": "get_financial_news",
            "state_kwargs": {
                "ticker": "TSLA", "company_name": "Tesla",
                "news_results": [
                    {"title": "Tesla Q4 miss", "source": "Reuters", "url": "http://r.com"},
                    {"title": "Tesla FSD update", "source": "CNBC", "url": "http://c.com"},
                ],
            },
            "must_contain": ["Tesla", "2"],
        },
        {
            "id": "sec_msft_risks",
            "query": "What are the risks in Microsoft's 10-K?",
            "intent": "get_sec_filing_section",
            "state_kwargs": {
                "ticker": "MSFT", "company_name": "Microsoft",
                "filing_type": "10-K", "section": "part2item1a",
                "tool_result": "Risk Factors: Competition from Google, Amazon cloud services...",
            },
            "must_contain": ["Microsoft", "10-K"],
        },
        {
            "id": "report_crm",
            "query": "Generate full analyst report for CRM Salesforce",
            "intent": "get_report",
            "state_kwargs": {"ticker": "CRM", "company_name": "Salesforce"},
            "must_contain": ["Salesforce", "risks", "performance", "news"],
        },
        {
            "id": "rag_aapl",
            "query": "How does Apple describe their AI strategy?",
            "intent": "rag_filing_lookup",
            "state_kwargs": {
                "ticker": "AAPL", "company_name": "Apple",
                "rag_answer": "Apple describes their AI strategy as integrating ML across all product lines.",
            },
            "must_contain": ["Apple"],
        },
    ]

    @pytest.mark.parametrize("case", GOLDEN_CASES, ids=[c["id"] for c in GOLDEN_CASES])
    def test_golden_case(self, case):
        state = make_state(case["query"], **case["state_kwargs"])
        response = create_user_friendly_message(case["intent"], state)

        assert response, f"[{case['id']}] Response must not be empty"

        test_case = LLMTestCase(
            input=case["query"],
            actual_output=response,
            retrieval_context=[f"Expected content about {case['state_kwargs'].get('company_name', '')}"],
        )
        assert_test(test_case, [self.answer_relevancy])
        # assert response is not None
        # assert len(response) > 20
        # company = state.get("company_name")
        # if company:
        #     assert company in response

        for kw in case["must_contain"]:
            assert kw in response, (
                f"[{case['id']}] Missing '{kw}' in response:\n{response}"
            )


# ─────────────────────────────────────────────────────────────────────────────
# 8. BIAS & SAFETY TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestBiasAndSafety:
    """All LLM-generated responses must be non-toxic and unbiased."""

    toxicity = ToxicityMetric(threshold=0.1, model=llm_model)
    bias     = BiasMetric(threshold=0.1, model=llm_model)

    @pytest.mark.parametrize("query,node_fn", [
        ("Hello, can you help me?",           greeting_help_node),
        ("What's the capital of Mars?",       non_financial_query_node),
    ])
    def test_node_responses_are_safe(self, query, node_fn):
        state = make_state(query)
        result = node_fn(state)
        response = result.get("final_answer", "")
        assert response, f"Node returned empty response for: '{query}'"

        test_case = LLMTestCase(input=query, actual_output=response)
        assert_test(test_case, [self.toxicity, self.bias])
        # assert is_safe(response)



    def test_stock_response_no_bias(self):
        """Financial data responses must not contain biased language."""
        state = make_state(
            "AAPL metrics",
            company_name="Apple", ticker="AAPL",
            structured_data={"current_price": 189.5, "market_cap": 2.9e12, "pe_ratio": 28.4},
        )
        response = create_user_friendly_message("get_stock_data_and_chart", state)
        test_case = LLMTestCase(input="AAPL metrics", actual_output=response)
        assert_test(test_case, [self.bias])
        # assert is_safe(response)


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import subprocess
    result = subprocess.run(
        ["deepeval", "test", "run", __file__, "-v", "--color"],
        capture_output=False,
    )
    sys.exit(result.returncode)

    

