import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import google.generativeai as genai
from google.cloud import bigquery
from google.genai import types as genai_types
from google.oauth2 import service_account

# DSPy integration (optional, graceful fallback)
from app.dspy_modules import (
    configure_dspy_lm,
    get_query_parser,
    get_response_formatter,
)
from app.gemini_client import get_genai_client
from app.logging_config import get_logger
from app.models import FinancialDataFilters, FinancialDataRecord, Source, SourceType
from app.tracing import traced_observation
from app.utils.cost_tracking import CostResult, calculate_cost_from_response
from app.utils.monitoring import record_ai_request, record_bigquery_query
from app.utils.prompt_cache import PromptCache

logger = get_logger(__name__)

# Feature flag for DSPy usage (default: False for safe rollout)
USE_DSPY = os.getenv("USE_DSPY", "false").lower() in ("true", "1", "yes")

# Items stored as a monetary value per share (J$/share) — format with J$ prefix, no % suffix.
# Verified against BQ: all values in J$/share range (0.25–2.0 for dps, -266–86 for eps).
_CURRENCY_RATIO_ITEMS = frozenset({"dividend_per_share", "eps"})

# Items whose values are sometimes stored as 0–1 fractions and sometimes as already-percent.
# Convention: values ≤ 2.0 are treated as fractions (multiplied × 100); values > 2.0 are
# assumed already in percent form.  Threshold verified against all rows in the BQ table:
# GK/JMMBGL/JBG payout ratios top out at 0.71; BPOW's "dividend_cover" rows start at 7.2.
_FRACTIONAL_PERCENT_ITEMS = frozenset({"dividend_payout_ratio"})

# Dimensionless ratios — display as plain decimal, no % suffix.
# BQ data: current_ratio 0.59–14.85; debt_to_equity_ratio -3.14–49.8.
_PURE_RATIO_ITEMS = frozenset({"current_ratio", "debt_to_equity_ratio"})

# Module-level cache for the stable parse_user_query system instruction.
_PARSE_QUERY_CACHE = PromptCache(
    model_name=os.getenv("GEMINI_MODEL_NAME", "gemini-3.7-flash"),
    display_name="parse-query-system-instruction",
)


def get_row_attr(row, attr):
    # Try exact match first
    if hasattr(row, attr):
        return getattr(row, attr)
    # Fallback: try case-insensitive match
    for candidate in dir(row):
        if candidate.lower() == attr.lower():
            return getattr(row, candidate)
    raise AttributeError(f"Row has no attribute '{attr}' (case-insensitive search failed)")


def safe_float(val):
    try:
        if (
            val is None
            or val == ""
            or (isinstance(val, str) and val.strip().lower() in ["nan", "null", "none"])
        ):
            return None
        return float(val)
    except Exception:
        return None


def reconcile_warnings_with_results(
    warnings: List[str],
    missing_keys: List[Tuple[Optional[str], Optional[str], Optional[str]]],
    results: List[FinancialDataRecord],
) -> List[str]:
    """Drop any "missing data" warning that the actual query result contradicts.

    validate_data_availability() flags likely-missing data from a metadata
    snapshot that can go stale relative to BigQuery (see its docstring, #101).
    Once the real query has run, a warning claiming a (company, year,
    standard_item) is missing must not survive if `results` actually contains
    a record for it -- that contradiction is what produced a response whose
    prose and `warnings` disagreed about the same data point.

    `warnings` and `missing_keys` must be the same length and in the same
    order (as returned by validate_data_availability); each key is
    (company, year, item), with `item` (a missing item within an otherwise
    present company/year) or `company`+`year` (an item missing for any
    requested company, checked across years) as None where not applicable.
    """
    if not warnings or not missing_keys:
        return warnings
    if len(warnings) != len(missing_keys):
        # Contract violation between validate_data_availability's two parallel
        # lists -- don't silently misalign warnings with the wrong keys.
        logger.warning(
            "reconcile_warnings_with_results: warnings/missing_keys length mismatch "
            f"({len(warnings)} vs {len(missing_keys)}); skipping reconciliation"
        )
        return warnings
    present_triples = {(r.company, r.year, r.standard_item) for r in results}
    present_company_years = {(r.company, r.year) for r in results}
    present_items = {r.standard_item for r in results}
    surviving = []
    for warning, (company, year, item) in zip(warnings, missing_keys, strict=True):
        if company is None and year is None:
            # "'{item}' not available for any selected companies"
            if item in present_items:
                continue
        elif item is None:
            # "{company} has no data for {year}"
            if (company, year) in present_company_years:
                continue
        else:
            # "{company} ({year}) missing: {item}"
            if (company, year, item) in present_triples:
                continue
        surviving.append(warning)
    return surviving


class FinancialDataManager:
    """
    Manager class for handling financial data queries and processing (BigQuery version)
    """

    def __init__(self):
        # Load BigQuery config from environment
        self.project_id = os.getenv("GCP_PROJECT_ID")
        self.dataset = os.getenv("BIGQUERY_DATASET")
        self.table = os.getenv("BIGQUERY_TABLE")
        self.location = os.getenv("BIGQUERY_LOCATION", "US")
        self.metadata: Optional[Dict] = None
        self.model = None
        self.bq_client = None

        # Validate required environment variables
        if not all([self.project_id, self.dataset, self.table]):
            missing_vars = []
            if not self.project_id:
                missing_vars.append("GCP_PROJECT_ID")
            if not self.dataset:
                missing_vars.append("BIGQUERY_DATASET")
            if not self.table:
                missing_vars.append("BIGQUERY_TABLE")
            raise ValueError(
                f"Missing required BigQuery environment variables: {', '.join(missing_vars)}"
            )

        self._initialize_ai_model()
        self._initialize_dspy()
        try:
            self._initialize_bigquery_client()
            self.load_metadata_from_bigquery()
        except Exception as e:
            logger.error(f"Failed to initialize BigQuery client or load metadata: {e}")
            self.bq_client = None
            self.metadata = None
            # Re-raise the exception so the main app knows initialization failed
            raise

    def _initialize_bigquery_client(self):
        credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        service_account_info = os.getenv("GCP_SERVICE_ACCOUNT_INFO")
        if credentials_path and os.path.exists(credentials_path):
            self.bq_client = bigquery.Client.from_service_account_json(
                credentials_path, project=self.project_id, location=self.location
            )
            logger.info(
                f"BigQuery client initialized with service account file: {credentials_path}"
            )
        elif service_account_info:
            info = json.loads(service_account_info)
            credentials = service_account.Credentials.from_service_account_info(info)
            self.bq_client = bigquery.Client(
                credentials=credentials, project=self.project_id, location=self.location
            )
            logger.info("BigQuery client initialized with service account info from env var.")
        else:
            self.bq_client = bigquery.Client(project=self.project_id, location=self.location)
            logger.info("BigQuery client initialized with default credentials.")

    def _initialize_ai_model(self):
        """Initialize the Gemini AI model"""
        try:
            # Use the same API key configuration as the main app
            api_key = (
                os.getenv("GOOGLE_API_KEY")
                or os.getenv("GEMINI_API_KEY")
                or os.getenv("CHATBOT_API_KEY")
            )
            if api_key:
                logger.info(
                    f"Found API key (length: {len(api_key)}), initializing Gemini AI model..."
                )
                genai.configure(api_key=api_key)
                # Use configured model name or default
                model_name = os.getenv("GEMINI_MODEL_NAME", "gemini-3.7-flash")
                self.model = genai.GenerativeModel(model_name)
                logger.info(f"✅ Gemini AI model initialized successfully: {model_name}")
            else:
                logger.warning(
                    "❌ GOOGLE_API_KEY/GEMINI_API_KEY/CHATBOT_API_KEY not found, falling back to basic parsing"
                )
                # Log available environment variables for debugging
                env_vars = [key for key in os.environ.keys() if "API" in key or "KEY" in key]
                logger.info(f"Available API-related env vars: {env_vars}")
        except Exception as e:
            logger.error(f"❌ Failed to initialize Gemini AI model: {e}")
            self.model = None

    def _initialize_dspy(self):
        """Initialize DSPy if enabled via feature flag."""
        self.use_dspy = USE_DSPY
        self.dspy_query_parser = None
        self.dspy_response_formatter = None

        if not self.use_dspy:
            logger.info("DSPy disabled (USE_DSPY=false). Using Gemini directly.")
            return

        try:
            if configure_dspy_lm():
                self.dspy_query_parser = get_query_parser()
                self.dspy_response_formatter = get_response_formatter()
                logger.info("✅ DSPy initialized successfully")
            else:
                logger.warning("❌ DSPy configuration failed, falling back to Gemini")
                self.use_dspy = False
        except Exception as e:
            logger.error(f"❌ Failed to initialize DSPy: {e}")
            self.use_dspy = False

    @property
    def _readable_rows(self) -> str:
        """FROM-clause subquery holding only rows this service can answer from.

        The document pipeline (jse-doc-workflows) shares this table. Rows it has
        written with a figure in `value` but no `item` have an unverified unit
        scale, so they are not readable here: they would show as "N/A". It also
        writes quarterly rows, which have the same Company/Year/standard_item as
        the annual row, and FinancialDataRecord cannot tell them apart. Every
        reader, metadata included, goes through this one filter so that the
        list of available years never promises a year that has no figures.
        """
        return (
            f"(SELECT * FROM `{self.project_id}.{self.dataset}.{self.table}` "
            "WHERE item IS NOT NULL "
            "AND (period_quarter IS NULL OR period_quarter = 'FY'))"
        )

    def load_metadata_from_bigquery(self):
        """Load metadata (companies, symbols, years, standard_items, associations) from BigQuery."""
        try:
            # Companies
            companies_query = f"""
                SELECT DISTINCT Company FROM {self._readable_rows}
            """
            companies = [
                get_row_attr(row, "Company")
                for row in self.bq_client.query(companies_query).result()
            ]
            logger.info(f"Loaded {len(companies)} companies from BigQuery")

            # Symbols
            symbols_query = f"""
                SELECT DISTINCT Symbol FROM {self._readable_rows}
            """
            symbols = [
                get_row_attr(row, "Symbol") for row in self.bq_client.query(symbols_query).result()
            ]
            logger.info(f"Loaded {len(symbols)} symbols from BigQuery")

            # Years
            years_query = f"""
                SELECT DISTINCT CAST(Year AS STRING) as Year FROM {self._readable_rows}
            """
            years = [
                get_row_attr(row, "Year") for row in self.bq_client.query(years_query).result()
            ]
            logger.info(f"Loaded {len(years)} years from BigQuery")

            # Standard Items
            items_query = f"""
                SELECT DISTINCT standard_item FROM {self._readable_rows}
            """
            standard_items = [
                get_row_attr(row, "standard_item")
                for row in self.bq_client.query(items_query).result()
            ]
            logger.info(f"Loaded {len(standard_items)} standard items from BigQuery")
            # Associations
            # company_to_symbol
            c2s_query = f"""
                SELECT Company, ARRAY_AGG(DISTINCT Symbol IGNORE NULLS) as symbols FROM {self._readable_rows} GROUP BY Company
            """
            company_to_symbol = {
                get_row_attr(row, "Company"): get_row_attr(row, "symbols")
                for row in self.bq_client.query(c2s_query).result()
            }
            # symbol_to_company
            s2c_query = f"""
                SELECT Symbol, ARRAY_AGG(DISTINCT Company IGNORE NULLS) as companies FROM {self._readable_rows} GROUP BY Symbol
            """
            symbol_to_company = {
                get_row_attr(row, "Symbol"): get_row_attr(row, "companies")
                for row in self.bq_client.query(s2c_query).result()
            }
            # company_to_years
            c2y_query = f"""
                SELECT Company, ARRAY_AGG(DISTINCT CAST(Year AS STRING) IGNORE NULLS) as years FROM {self._readable_rows} GROUP BY Company
            """
            company_to_years = {
                get_row_attr(row, "Company"): get_row_attr(row, "years")
                for row in self.bq_client.query(c2y_query).result()
            }
            # company_to_items
            c2i_query = f"""
                SELECT Company, ARRAY_AGG(DISTINCT standard_item IGNORE NULLS) as items FROM {self._readable_rows} GROUP BY Company
            """
            company_to_items = {
                get_row_attr(row, "Company"): get_row_attr(row, "items")
                for row in self.bq_client.query(c2i_query).result()
            }
            # year_to_companies
            y2c_query = f"""
                SELECT CAST(Year AS STRING) as Year, ARRAY_AGG(DISTINCT Company IGNORE NULLS) as companies FROM {self._readable_rows} GROUP BY Year
            """
            year_to_companies = {
                get_row_attr(row, "Year"): get_row_attr(row, "companies")
                for row in self.bq_client.query(y2c_query).result()
            }
            # item_to_companies
            i2c_query = f"""
                SELECT standard_item, ARRAY_AGG(DISTINCT Company IGNORE NULLS) as companies FROM {self._readable_rows} GROUP BY standard_item
            """
            item_to_companies = {
                get_row_attr(row, "standard_item"): get_row_attr(row, "companies")
                for row in self.bq_client.query(i2c_query).result()
            }
            # company_year_to_items
            cy2i_query = f"""
                SELECT Company, CAST(Year AS STRING) as Year, ARRAY_AGG(DISTINCT standard_item IGNORE NULLS) as items FROM {self._readable_rows} GROUP BY Company, Year
            """
            company_year_to_items = {}
            for row in self.bq_client.query(cy2i_query).result():
                company = get_row_attr(row, "Company")
                year = get_row_attr(row, "Year")
                items = get_row_attr(row, "items")
                company_year_to_items.setdefault(company, {})[year] = items
            # symbol_year_to_items
            sy2i_query = f"""
                SELECT Symbol, CAST(Year AS STRING) as Year, ARRAY_AGG(DISTINCT standard_item IGNORE NULLS) as items FROM {self._readable_rows} GROUP BY Symbol, Year
            """
            symbol_year_to_items = {}
            for row in self.bq_client.query(sy2i_query).result():
                symbol = get_row_attr(row, "Symbol")
                year = get_row_attr(row, "Year")
                items = get_row_attr(row, "items")
                symbol_year_to_items.setdefault(symbol, {})[year] = items
            # year_to_items
            y2i_query = f"""
                SELECT CAST(Year AS STRING) as Year, ARRAY_AGG(DISTINCT standard_item IGNORE NULLS) as items FROM {self._readable_rows} GROUP BY Year
            """
            year_to_items = {
                get_row_attr(row, "Year"): get_row_attr(row, "items")
                for row in self.bq_client.query(y2i_query).result()
            }
            # Filter out None values and log some sample data
            companies_filtered = [c for c in companies if c is not None]
            symbols_filtered = [s for s in symbols if s is not None]
            years_filtered = [y for y in years if y is not None]
            standard_items_filtered = [i for i in standard_items if i is not None]

            logger.info(
                f"Filtered data - companies: {len(companies_filtered)}/{len(companies)}, symbols: {len(symbols_filtered)}/{len(symbols)}, years: {len(years_filtered)}/{len(years)}, items: {len(standard_items_filtered)}/{len(standard_items)}"
            )

            # Compose metadata
            self.metadata = {
                "companies": sorted(companies_filtered),
                "symbols": sorted(symbols_filtered),
                "years": sorted(years_filtered),
                "standard_items": sorted(standard_items_filtered),
                "associations": {
                    "company_to_symbol": company_to_symbol,
                    "symbol_to_company": symbol_to_company,
                    "company_to_years": company_to_years,
                    "company_to_items": company_to_items,
                    "year_to_companies": year_to_companies,
                    "item_to_companies": item_to_companies,
                    "company_year_to_items": company_year_to_items,
                    "symbol_year_to_items": symbol_year_to_items,
                    "year_to_items": year_to_items,
                },
                "total_records": None,  # Optionally count(*)
                "last_updated": None,
            }
            logger.info("Loaded metadata from BigQuery.")
        except Exception as e:
            logger.error(f"Error loading metadata from BigQuery: {e}")
            self.metadata = None

    def get_conversation_context(self, conversation_history: Optional[List[Dict[str, str]]]) -> str:
        """Get recent conversation context for better understanding of follow-up questions"""
        if not conversation_history:
            return ""

        context_items = []
        # Include last 3 exchanges from conversation
        recent_messages = (
            conversation_history[-6:] if len(conversation_history) > 6 else conversation_history
        )
        for msg in recent_messages:
            context_items.append(f"{msg.get('role', 'unknown')}: {msg.get('content', '')}")

        return "\n".join(context_items)

    def _build_metadata_context(self) -> str:
        """Build metadata context string for DSPy modules."""
        if not self.metadata:
            return ""

        parts = []
        if self.metadata.get("companies"):
            companies_preview = self.metadata["companies"][:15]
            parts.append(f"Companies: {', '.join(companies_preview)}...")
        if self.metadata.get("symbols"):
            parts.append(f"Symbols: {', '.join(self.metadata['symbols'])}")
        if self.metadata.get("years"):
            parts.append(f"Years: {', '.join(self.metadata['years'])}")
        if self.metadata.get("standard_items"):
            parts.append(f"Metrics: {', '.join(self.metadata['standard_items'])}")

        # Add symbol-company mappings
        if self.metadata.get("associations", {}).get("symbol_to_company"):
            mappings = []
            for symbol, companies in self.metadata["associations"]["symbol_to_company"].items():
                mappings.append(f"{symbol}: {', '.join(companies)}")
            parts.append(f"Symbol-Company Mappings:\n{chr(10).join(mappings)}")

        return "\n".join(parts)

    def _build_parse_query_system_instruction(self) -> str:
        """Build the stable system instruction for parse_user_query.

        Contains metadata lists and symbol-company mappings (the ~5-20KB stable
        block). Conversation history and the current query are passed separately
        as user content so this part can be cached by Gemini.
        """
        companies = self.metadata.get("companies", []) if self.metadata else []
        symbols = self.metadata.get("symbols", []) if self.metadata else []
        years = self.metadata.get("years", []) if self.metadata else []
        standard_items = self.metadata.get("standard_items", []) if self.metadata else []

        associations_context = ""
        if self.metadata and "associations" in self.metadata:
            symbol_to_company = self.metadata["associations"].get("symbol_to_company", {})
            symbol_mappings = [
                f"{symbol}: {', '.join(companies_)}"
                for symbol, companies_ in symbol_to_company.items()
            ]
            if symbol_mappings:
                associations_context = "Symbol-Company Mappings:\n" + "\n".join(symbol_mappings)

        extra_count = max(0, len(companies) - 10)
        companies_preview = ", ".join(companies[:10])
        companies_str = (
            f"{companies_preview}... (and {extra_count} more)" if extra_count else companies_preview
        )

        return f"""You are a financial data query parser. Given a user query and metadata about available financial data,
extract the relevant filter parameters. Consider the conversation history for context.

Available metadata:
- Companies: {companies_str}
- Symbols: {', '.join(symbols)}
- Years currently in the database (for reference only, NOT a whitelist): {', '.join(years)}
- Standard Items: {', '.join(standard_items)}

{associations_context}

CRITICAL PARSING RULES:
1. If user mentions a trading symbol (like MDS, SOS, JBG, etc.), put it in the "symbols" array
2. If user mentions a full company name, put it in the "companies" array
3. Symbols are typically 2-5 uppercase letters
4. Empty list [] means "ALL" - return data for all items in that category
5. Match symbols case-insensitively (sos = SOS, mds = MDS)
6. CONTEXT AWARENESS: If the user asks follow-up questions like "what about 2022?" or "show me their revenue",
refer to the conversation history to understand which companies/symbols/items they're referring to
7. For pronouns like "it", "them", "their", "this company" - refer to the most recent companies/symbols discussed
8. YEARS ARE LITERAL: Extract every year the user states exactly as written, even if it does not appear in
the "Years currently in the database" list above (e.g. a future year like 2025 when the database only goes
up to 2024). Never omit, substitute, or "correct" a year because it looks unavailable — an out-of-range year
should still be returned in "years" so the database query can correctly report that no data exists for it.

Return a JSON object with this EXACT structure:
{{
    "companies": [],
    "symbols": [],
    "years": [],
    "standard_items": [],
    "interpretation": "",
    "data_availability_note": "",
    "is_follow_up": true/false,
    "context_used": ""
}}

Return ONLY the JSON object, no markdown formatting, no code blocks, no additional text."""

    def _parse_with_dspy(
        self,
        query: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        last_query_data: Optional[Dict] = None,
    ) -> Optional[FinancialDataFilters]:
        """Parse query using DSPy module with post-processing."""
        start_time = time.time()

        try:
            conversation_context = self.get_conversation_context(conversation_history)
            metadata_context = self._build_metadata_context()

            result = self.dspy_query_parser.parse(
                query=query,
                conversation_context=conversation_context,
                available_metadata=metadata_context,
            )

            if result is None:
                return None

            # Apply same post-processing as Gemini path
            # Normalize standard_items synonyms
            if result.get("standard_items"):
                metric_synonyms = {
                    "net profit": "net_profit",
                    "gross profit": "gross_profit",
                    "revenue": "revenue",
                    "eps": "eps",
                    "profit": "net_profit",
                    "net profit margin": "net_profit_margin",
                    "gross profit margin": "gross_profit_margin",
                    "operating profit": "operating_profit",
                    "operating income": "operating_profit",
                    "return on equity": "roe",
                    "return on asset": "roa",
                    "return on assets": "roa",
                    "current ratio": "current_ratio",
                    "debt to equity ratio": "debt_to_equity_ratio",
                    "efficiency ratio": "efficiency_ratio",
                }
                result["standard_items"] = [
                    metric_synonyms.get(item.lower(), item.replace(" ", "_"))
                    for item in result["standard_items"]
                ]

            # Handle follow-up context from last query
            if result.get("is_follow_up") and last_query_data:
                last_filters = last_query_data.get("filters", {})
                if not result.get("companies") and not result.get("symbols"):
                    result["companies"] = last_filters.get("companies", [])
                    result["symbols"] = last_filters.get("symbols", [])
                if not result.get("years") and last_filters.get("years"):
                    result["years"] = last_filters.get("years", [])
                if not result.get("standard_items") and last_filters.get("standard_items"):
                    result["standard_items"] = last_filters.get("standard_items", [])

            # Post-process using associations
            if self.metadata and "associations" in self.metadata:
                result = self._post_process_filters(result)

            duration = time.time() - start_time
            logger.info(f"DSPy query parsing completed in {duration:.2f}s")

            return FinancialDataFilters(**result)

        except Exception as e:
            logger.error(f"DSPy query parsing error: {e}")
            return None

    async def parse_user_query(
        self,
        query: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        last_query_data: Optional[Dict] = None,
        cost_sink: Optional[List[CostResult]] = None,
    ) -> FinancialDataFilters:
        """Use DSPy or Gemini to parse user query and extract filter parameters with conversation context

        Async because the Gemini calls below are issued through native async
        clients, so they yield the event loop rather than occupying a
        thread-pool worker (see docs/adr/0003-native-async-gemini-client.md).
        """

        # Try DSPy first if enabled
        if self.use_dspy and self.dspy_query_parser:
            dspy_result = self._parse_with_dspy(query, conversation_history, last_query_data)
            if dspy_result is not None:
                return dspy_result
            logger.warning("DSPy parsing failed, falling back to Gemini")

        if not self.model:
            # Fallback to basic parsing if AI model is not available
            return self._fallback_parse_query(query, last_query_data)

        start_time = time.time()
        model_name = os.getenv("GEMINI_MODEL_NAME", "gemini-3.7-flash")

        # Get conversation context
        conversation_context = self.get_conversation_context(conversation_history)

        system_instruction = self._build_parse_query_system_instruction()
        dynamic_content = (
            f"CONVERSATION HISTORY:\n{conversation_context}\n\n" f'Current User Query: "{query}"'
        )

        try:
            response = None
            cache_name = _PARSE_QUERY_CACHE.get_cache_name(system_instruction)
            with traced_observation(
                "parse_user_query", as_type="generation", model=model_name, input=dynamic_content
            ) as gen:
                if cache_name:
                    try:
                        client = get_genai_client()
                        response = await client.aio.models.generate_content(
                            model=model_name,
                            contents=[
                                genai_types.Content(
                                    role="user",
                                    parts=[genai_types.Part.from_text(text=dynamic_content)],
                                )
                            ],
                            config=genai_types.GenerateContentConfig(cached_content=cache_name),
                        )
                    except Exception as cache_exc:
                        logger.warning(
                            "cached_query_parsing_failed_falling_back",
                            extra={"error": str(cache_exc)},
                        )
                if not response:
                    # Fallback: combine into one prompt and use the legacy model.
                    # generate_content_async is the deprecated google.generativeai
                    # package's async entry point — still the right call here
                    # until this path migrates onto google.genai (see ADR 0003).
                    prompt = f"{system_instruction}\n\n{dynamic_content}"
                    response = await self.model.generate_content_async(prompt)
                response_text = response.text.strip()
                duration = time.time() - start_time

                cost_result = calculate_cost_from_response(
                    model_name, response, phase="parse_user_query"
                )
                if cost_sink is not None:
                    cost_sink.append(cost_result)
                if gen is not None:
                    gen.update(
                        output=response_text,
                        usage_details={
                            "input": cost_result.token_usage.input_tokens,
                            "output": cost_result.token_usage.output_tokens,
                        },
                    )

            # Clean up the response - remove markdown code blocks if present
            if response_text.startswith("```json"):
                response_text = response_text[7:]  # Remove ```json
            elif response_text.startswith("```"):
                response_text = response_text[3:]  # Remove ```

            if response_text.endswith("```"):
                response_text = response_text[:-3]  # Remove ending ```

            # Remove any remaining whitespace
            response_text = response_text.strip()

            # Parse the cleaned JSON
            result = json.loads(response_text)

            # Convert symbols to uppercase for consistency
            if result.get("symbols"):
                result["symbols"] = [s.upper() for s in result["symbols"]]

            # Ensure years are all strings
            if result.get("years"):
                result["years"] = [str(y) for y in result["years"]]

            # Normalize standard_items synonyms to canonical names
            if result.get("standard_items"):
                metric_synonyms = {
                    "net profit": "net_profit",
                    "gross profit": "gross_profit",
                    "revenue": "revenue",
                    "eps": "eps",
                    "profit": "net_profit",
                    "net profit margin": "net_profit_margin",
                    "gross profit margin": "gross_profit_margin",
                    "operating profit": "operating_profit",
                    "operating income": "operating_profit",
                    "return on equity": "roe",
                    "return on asset": "roa",
                    "return on assets": "roa",
                    "current ratio": "current_ratio",
                    "debt to equity ratio": "debt_to_equity_ratio",
                    "efficiency ratio": "efficiency_ratio",
                }
                result["standard_items"] = [
                    metric_synonyms.get(item.lower(), item.replace(" ", "_"))
                    for item in result["standard_items"]
                ]

            # If this is a follow-up and some filters are empty, try to fill from last query
            if result.get("is_follow_up") and last_query_data:
                last_filters = last_query_data.get("filters", {})

                # Carry forward companies/symbols if not specified
                if not result.get("companies") and not result.get("symbols"):
                    result["companies"] = last_filters.get("companies", [])
                    result["symbols"] = last_filters.get("symbols", [])

                # Carry forward years if not specified
                if not result.get("years") and last_filters.get("years"):
                    result["years"] = last_filters.get("years", [])

                # Carry forward standard_items if not specified
                if not result.get("standard_items") and last_filters.get("standard_items"):
                    result["standard_items"] = last_filters.get("standard_items", [])

                # If asking about different metrics, keep the same companies/years
                if (
                    result.get("standard_items")
                    and not result.get("companies")
                    and not result.get("symbols")
                ):
                    result["companies"] = last_filters.get("companies", [])
                    result["symbols"] = last_filters.get("symbols", [])
                    if not result.get("years"):
                        result["years"] = last_filters.get("years", [])

            # Post-process to ensure consistency using associations
            if self.metadata and "associations" in self.metadata:
                result = self._post_process_filters(result)

            # Record successful AI query parsing
            record_ai_request(
                model=model_name,
                duration=duration,
                success=True,
                input_tokens=cost_result.token_usage.input_tokens,
                output_tokens=cost_result.token_usage.output_tokens,
            )

            return FinancialDataFilters(**result)

        except json.JSONDecodeError as e:
            duration = time.time() - start_time
            logger.error(f"JSON parsing error: {str(e)}")
            logger.error(
                f"Raw response: {response_text if 'response_text' in locals() else 'No response'}"
            )

            # Record failed AI query parsing
            record_ai_request(
                model=model_name,
                duration=duration,
                success=False,
            )

            return self._fallback_parse_query(query, last_query_data)

        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"Error parsing query with AI: {str(e)}")

            # Record failed AI query parsing
            record_ai_request(
                model=model_name,
                duration=duration,
                success=False,
            )

            return self._fallback_parse_query(query, last_query_data)

    def _post_process_filters(self, result: Dict) -> Dict:
        """Post-process filters to ensure consistency using associations and metadata"""
        if not self.metadata or "associations" not in self.metadata:
            return result
        associations = self.metadata["associations"]
        # Normalize for case-insensitive matching
        all_companies = set(self.metadata.get("companies", []))
        all_symbols = set(self.metadata.get("symbols", []))
        all_standard_items = set(self.metadata.get("standard_items", []))
        company_to_symbol = associations.get("company_to_symbol", {})
        symbol_to_company = associations.get("symbol_to_company", {})

        # --- Filter symbols: only keep valid ones ---
        if "symbols" in result and result["symbols"]:
            valid_symbols = []
            for symbol in result["symbols"]:
                # Accept if exact match (case-insensitive)
                for s in all_symbols:
                    if symbol.upper() == s.upper():
                        valid_symbols.append(s)
                        break
            result["symbols"] = valid_symbols
        # --- Filter companies: only keep valid ones (with partial match fallback) ---
        if "companies" in result and result["companies"]:
            valid_companies = []
            for company in result["companies"]:
                found = False
                for c in all_companies:
                    if company.lower() == c.lower():
                        valid_companies.append(c)
                        found = True
                        break
                if not found:
                    # Try partial match
                    for c in all_companies:
                        if company.lower() in c.lower() or c.lower() in company.lower():
                            valid_companies.append(c)
                            found = True
                            break
                if not found:
                    logger.warning(f"Company '{company}' not found")
            result["companies"] = valid_companies

        # --- If symbols are specified, add ALL associated companies (and filter again) ---
        if result.get("symbols"):
            companies = set()
            for symbol in result["symbols"]:
                if symbol in symbol_to_company:
                    companies.update(symbol_to_company[symbol])
            if companies:
                # Only keep valid companies
                result["companies"] = [c for c in companies if c in all_companies]
                logger.info(
                    f"Found companies for symbols {result['symbols']}: {', '.join(result['companies'])}"
                )
            elif result["symbols"]:
                result["companies"] = []
                logger.error(f"No companies found for symbols: {result['symbols']}")
        # --- If companies are specified, add their symbols (and filter again) ---
        if result.get("companies"):
            symbols = set()
            for company in result["companies"]:
                if company in company_to_symbol:
                    symbols.update(company_to_symbol[company])
            if symbols:
                # Only keep valid symbols
                result["symbols"] = [s for s in symbols if s in all_symbols]
                logger.info(f"Found symbols for companies: {result['symbols']}")
            elif result["companies"]:
                result["symbols"] = []
                logger.error(f"No symbols found for companies: {result['companies']}")

        # --- Filter standard_items: only keep valid ones (case-insensitive) ---
        if "standard_items" in result and result["standard_items"]:
            original_items = list(result["standard_items"])
            dropped: list = []
            valid_items = []
            if original_items:
                standard_items_map = {s.lower(): s for s in all_standard_items}
                seen_dropped: set = set()
                for item in original_items:
                    lowered = item.lower()
                    if lowered in standard_items_map:
                        valid_items.append(standard_items_map[lowered])
                    elif lowered not in seen_dropped:
                        dropped.append(item)
                        seen_dropped.add(lowered)
            result["standard_items"] = valid_items
            if dropped:
                result.setdefault("unrecognized_items", []).extend(dropped)
                logger.warning(f"Metrics not in dataset: {dropped}")

        return result

    def _fallback_parse_query(
        self, query: str, last_query_data: Optional[Dict] = None
    ) -> FinancialDataFilters:
        """Fallback manual parsing when AI is not available"""
        logger.info("Using fallback manual parsing...")

        result = {
            "companies": [],
            "symbols": [],
            "years": [],
            "standard_items": [],
            "interpretation": f"Manual parse of: {query}",
            "data_availability_note": "",
            "is_follow_up": False,
            "context_used": "",
        }

        # Check for follow-up indicators
        follow_up_indicators = [
            "what about",
            "how about",
            "and",
            "also",
            "their",
            "its",
            "show me more",
            "now show",
        ]
        query_lower = query.lower()
        for indicator in follow_up_indicators:
            if indicator in query_lower:
                result["is_follow_up"] = True
                break

        # If it's a follow-up, try to use last query data
        if result["is_follow_up"] and last_query_data:
            last_filters = last_query_data.get("filters", {})
            result["companies"] = last_filters.get("companies", [])
            result["symbols"] = last_filters.get("symbols", [])
            result["context_used"] = "Using previous query context"

        # Check for symbols in the query
        if self.metadata:
            query_upper = query.upper()
            for symbol in self.metadata["symbols"]:
                if symbol in query_upper:
                    result["symbols"].append(symbol)
                    logger.info(f"Found symbol {symbol} in query")

        # Check for years
        year_pattern = r"\b(20\d{2})\b"
        years_found = re.findall(year_pattern, query)
        if years_found:
            result["years"] = years_found
            logger.info(f"Found years: {years_found}")

        # Check for common metrics
        metrics_map = {
            "revenue": "revenue",
            "profit": "net_profit",
            "net profit": "net_profit",
            "gross profit": "gross_profit",
            "assets": "total_assets",
            "eps": "EPS",
        }

        for keyword, metric in metrics_map.items():
            if keyword in query_lower:
                result["standard_items"].append(metric)
                logger.info(f"Found metric: {metric}")

        # If we found symbols, get associated companies
        if result["symbols"] and self.metadata and "associations" in self.metadata:
            companies = set()
            symbol_to_company = self.metadata["associations"].get("symbol_to_company", {})
            for symbol in result["symbols"]:
                if symbol in symbol_to_company:
                    companies.update(symbol_to_company[symbol])
            if companies:
                result["companies"] = list(companies)
                logger.info(f"Found companies for symbols: {', '.join(result['companies'])}")

        return FinancialDataFilters(**result)

    def query_data(self, filters: FinancialDataFilters) -> List[FinancialDataRecord]:
        """Query BigQuery for financial data based on filters."""
        if not self.bq_client:
            raise RuntimeError("BigQuery client not initialized")

        if not (filters.companies or filters.symbols or filters.years or filters.standard_items):
            logger.info(
                "query_data: all filters empty, skipping BigQuery call to avoid a full-table scan"
            )
            return []

        start_time = time.time()
        query = f"SELECT Company, Symbol, CAST(Year AS STRING) as Year, standard_item, item, unit_multiplier, item_type, item_name FROM {self._readable_rows} WHERE 1=1"
        params = []
        if filters.companies:
            query += " AND Company IN UNNEST(@companies)"
            params.append(bigquery.ArrayQueryParameter("companies", "STRING", filters.companies))
        if filters.symbols:
            query += " AND Symbol IN UNNEST(@symbols)"
            params.append(bigquery.ArrayQueryParameter("symbols", "STRING", filters.symbols))
        if filters.years:
            query += " AND CAST(Year AS STRING) IN UNNEST(@years)"
            params.append(bigquery.ArrayQueryParameter("years", "STRING", filters.years))
        if filters.standard_items:
            # Use case-insensitive matching for standard_items
            query += " AND LOWER(standard_item) IN UNNEST(@items)"
            # Convert all standard_items to lowercase for case-insensitive matching
            lowercase_items = [item.lower() for item in filters.standard_items]
            params.append(bigquery.ArrayQueryParameter("items", "STRING", lowercase_items))
        job_config = bigquery.QueryJobConfig()
        if params:
            job_config.query_parameters = params
        logger.info(f"Executing BigQuery: {query} | Params: {params}")
        try:
            results = self.bq_client.query(query, job_config=job_config).result()
            records = []
            for row in results:
                unit_multiplier = safe_float(get_row_attr(row, "unit_multiplier"))
                if unit_multiplier is None:
                    unit_multiplier = 1
                item = safe_float(get_row_attr(row, "item"))
                calculated_value = (
                    safe_float(get_row_attr(row, "calculated_value"))
                    if (hasattr(row, "calculated_value") or "calculated_value" in dir(row))
                    and get_row_attr(row, "calculated_value") is not None
                    else None
                )
                # Format value
                if calculated_value is not None:
                    actual_value = calculated_value
                elif item is not None:
                    actual_value = item * unit_multiplier
                else:
                    actual_value = None
                if actual_value is None:
                    formatted_value = "N/A"
                elif unit_multiplier == 1000000000.0 or abs(actual_value) >= 1e9:
                    formatted_value = f"{actual_value/1e9:,.2f}B"
                elif unit_multiplier == 1000000.0 or abs(actual_value) >= 1e6:
                    formatted_value = f"{actual_value/1e6:,.2f}M"
                elif abs(actual_value) >= 1000:
                    formatted_value = f"{actual_value:,.0f}"
                else:
                    formatted_value = f"{actual_value:,.2f}"
                item_type = (
                    get_row_attr(row, "item_type")
                    if hasattr(row, "item_type") or "item_type" in dir(row)
                    else ""
                )
                if item_type == "ratio" and unit_multiplier == 1.0 and item is not None:
                    standard_item_key = str(get_row_attr(row, "standard_item") or "").lower()
                    if standard_item_key in _CURRENCY_RATIO_ITEMS:
                        formatted_value = f"J${item:,.2f}"
                    elif standard_item_key in _FRACTIONAL_PERCENT_ITEMS:
                        pct = item * 100 if abs(item) <= 2.0 else item
                        formatted_value = f"{pct:.2f}%"
                    elif standard_item_key in _PURE_RATIO_ITEMS:
                        formatted_value = f"{item:.2f}"
                    else:
                        formatted_value = f"{item:.2f}%"
                record = FinancialDataRecord(
                    company=str(
                        get_row_attr(row, "company")
                        if hasattr(row, "company") or "company" in dir(row)
                        else get_row_attr(row, "Company")
                    ),
                    symbol=str(
                        get_row_attr(row, "symbol")
                        if hasattr(row, "symbol") or "symbol" in dir(row)
                        else get_row_attr(row, "Symbol")
                    ),
                    year=str(
                        get_row_attr(row, "year")
                        if hasattr(row, "year") or "year" in dir(row)
                        else get_row_attr(row, "Year")
                    ),
                    standard_item=str(get_row_attr(row, "standard_item")),
                    item=item,
                    unit_multiplier=unit_multiplier,
                    formatted_value=formatted_value,
                )
                records.append(record)

            duration = time.time() - start_time
            logger.info(f"BigQuery returned {len(records)} records.")

            # Record successful BigQuery query metrics
            record_bigquery_query(duration=duration, rows_returned=len(records), success=True)

            return records
        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"Error querying BigQuery: {e}")

            # Record failed BigQuery query metrics
            record_bigquery_query(duration=duration, rows_returned=0, success=False)

            return []

    def describe_source(self, results: List[FinancialDataRecord]) -> Source:
        """Describe the dataset read for this answer.

        `filters` describes the rows actually returned, not the filters the
        parser produced. Those two diverge badly: `_post_process_filters`
        expands a company into its symbols, and because the source table holds
        thousands of rows with a blank Company, a blank value matches every
        symbol in the dataset. A single-company query therefore reports ~100
        symbols in `filters_used` — accurate as a record of the SQL, useless
        and actively misleading as a citation.

        Describing what came back is both truthful and naturally bounded. The
        parser's raw output is still available to callers as `filters_used`.

        The table carries no reference to the statement PDF a figure was
        extracted from, so this stops at the query rather than implying a
        document-level citation it cannot support.
        """

        def distinct(attr: str) -> List[str]:
            values = {
                str(getattr(record, attr)).strip()
                for record in results
                if getattr(record, attr, None) is not None and str(getattr(record, attr)).strip()
            }
            return sorted(values)

        return Source(
            type=SourceType.DATASET,
            title="JSE financial statements dataset",
            detail="Figures read directly from the JSE financial statements table",
            table=f"{self.project_id}.{self.dataset}.{self.table}",
            filters={
                "companies": distinct("company"),
                "symbols": distinct("symbol"),
                "years": distinct("year"),
                "standard_items": distinct("standard_item"),
            },
            record_count=len(results),
            retrieved_at=datetime.now(timezone.utc).isoformat(),
        )

    def validate_data_availability(self, filters: FinancialDataFilters) -> Dict[str, Any]:
        """Flag likely-missing data ahead of the actual query.

        This reads self.metadata's associations, a snapshot built once from
        BigQuery at process startup (load_metadata_from_bigquery) with no
        refresh path -- it can drift out of sync with BigQuery's live
        contents for the life of the running container. The query at
        query_data() always hits BigQuery fresh, so it can return a value for
        exactly the (company, year, standard_item) this method just flagged
        as missing, producing a response whose warnings contradict its own
        data_preview (#101). `missing_keys` carries the same information as
        `warnings` in structured form, in the same order, so the caller can
        drop any warning the live query result actually contradicts --
        see reconcile_warnings_with_results.
        """
        logger.info(
            f"IN validate_data_availability: filters type: {type(filters)}, filters: {filters}"
        )
        availability_info = {
            "has_data": True,
            "warnings": [],
            "suggestions": [],
            "missing_keys": [],
        }

        if not self.metadata or not self.metadata.get("associations"):
            logger.info("No metadata or associations available.")
            return availability_info

        # Check if specific company-year-item combinations exist
        if filters.companies and filters.years and filters.standard_items:
            logger.info("Checking company-year-item combinations.")
            missing_data = []
            missing_keys: List[Tuple[Optional[str], Optional[str], Optional[str]]] = []
            available_alternatives = {}

            if "company_year_to_items" in self.metadata["associations"]:
                for company in filters.companies:
                    logger.info(f"Checking company: {company}")
                    company_year_items = (
                        self.metadata["associations"]
                        .get("company_year_to_items", {})
                        .get(company, {})
                    )

                    for year in filters.years:
                        logger.info(f"Checking year: {year}")
                        if year not in company_year_items:
                            available_years = (
                                self.metadata["associations"]
                                .get("company_to_years", {})
                                .get(company, [])
                            )
                            if available_years:
                                available_alternatives[company] = available_years[
                                    -3:
                                ]  # Last 3 years
                            missing_data.append(f"{company} has no data for {year}")
                            missing_keys.append((company, year, None))
                        else:
                            available_items = company_year_items[year]
                            # Robust fix for BigQuery Row 'items' field
                            if hasattr(available_items, "get"):
                                available_items = available_items.get("items", [])
                                logger.info("Extracted available_items using .get('items', [])")
                            elif hasattr(available_items, "items") and not callable(
                                available_items.items
                            ):
                                available_items = available_items.items
                                logger.info(
                                    "Extracted available_items using attribute access (not callable)"
                                )
                            elif hasattr(available_items, "items") and callable(
                                available_items.items
                            ):
                                logger.warning(
                                    "available_items is still a method after attempted extraction; falling back to empty list."
                                )
                                available_items = []
                            else:
                                logger.warning(
                                    "Could not extract 'items' from available_items; falling back to empty list."
                                )
                                available_items = []
                            logger.info(
                                f"available_items type: {type(available_items)}, available_items: {available_items}"
                            )
                            for item in filters.standard_items:
                                logger.info(f"Checking item: {item}")
                                if item not in available_items:
                                    missing_data.append(f"{company} ({year}) missing: {item}")
                                    missing_keys.append((company, year, item))

            if missing_data:
                availability_info["warnings"] = missing_data[:5]  # Limit warnings
                availability_info["missing_keys"] = missing_keys[:5]  # Kept aligned with warnings
                if available_alternatives:
                    for company, years in available_alternatives.items():
                        availability_info["suggestions"].append(
                            f"Try {company} for years: {', '.join(years)}"
                        )

        # Check if items are available for ANY of the requested companies
        elif filters.companies and filters.standard_items:
            logger.info("Checking item availability for companies.")
            for item in filters.standard_items:
                logger.info(f"Checking item: {item}")
                item_companies = set(
                    self.metadata["associations"].get("item_to_companies", {}).get(item, [])
                )
                requested_companies = set(filters.companies)

                if not item_companies.intersection(requested_companies):
                    availability_info["warnings"].append(
                        f"'{item}' not available for any selected companies"
                    )
                    availability_info["missing_keys"].append((None, None, item))
                    # Suggest companies that have this item
                    available_for = list(item_companies)[:3]
                    if available_for:
                        availability_info["suggestions"].append(
                            f"'{item}' is available for: {', '.join(available_for)}"
                        )

        # Note: We don't call query_data here to avoid duplicate processing
        # The main endpoint will call query_data and check if results are empty

        logger.info(f"Returning availability_info: {availability_info}")
        return availability_info

    def _should_recommend_deep_research(
        self, records: List[FinancialDataRecord], query: str, interpretation: str
    ) -> bool:
        """Determine if we should recommend Deep Research based on query and results"""

        # Keywords that indicate detailed/granular financial data requests
        detailed_query_keywords = [
            "balance sheet",
            "income statement",
            "cash flow",
            "statement",
            "detailed",
            "granular",
            "comprehensive",
            "full financial",
            "complete financials",
            "all financial data",
            "entire",
            "breakdown",
            "line item",
            "specific items",
            "detailed analysis",
            "in-depth",
            "thorough",
            "extensive",
            "complete breakdown",
        ]

        query_lower = query.lower()
        interpretation_lower = interpretation.lower()

        # Case 1: No data found at all
        if not records:
            return True

        # Case 2: Very limited data found (less than 3 records)
        if len(records) < 3:
            return True

        # Case 3: Query contains keywords suggesting need for detailed/granular data
        if any(
            keyword in query_lower or keyword in interpretation_lower
            for keyword in detailed_query_keywords
        ):
            return True

        return False

    def _format_with_dspy(
        self,
        records: List[FinancialDataRecord],
        query: str,
        interpretation: str,
        is_follow_up: bool = False,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        recommend_deep_research: bool = False,
    ) -> Optional[str]:
        """Format response using DSPy module."""
        try:
            # Prepare data summary
            data_summary = json.dumps([r.dict() for r in records[:20]], indent=2)

            # Get conversation context
            conversation_context = ""
            if is_follow_up and conversation_history:
                recent_messages = conversation_history[-4:]
                conversation_context = "\n".join(
                    [
                        f"{msg.get('role', 'unknown')}: {msg.get('content', '')}"
                        for msg in recent_messages
                    ]
                )

            result = self.dspy_response_formatter.format(
                query=query,
                interpretation=interpretation,
                data_summary=data_summary,
                record_count=len(records),
                is_follow_up=is_follow_up,
                conversation_context=conversation_context,
                recommend_deep_research=recommend_deep_research,
            )

            if result is None:
                return None

            response = result.get("response", "")

            # Append Deep Research recommendation if needed and not already included
            if recommend_deep_research and "deep research" not in response.lower():
                response += "\n\nFor more comprehensive financial information and detailed analysis, you might want to try Deep Research, our comprehensive research tool."

            return response

        except Exception as e:
            logger.error(f"DSPy response formatting error: {e}")
            return None

    async def format_response(
        self,
        records: List[FinancialDataRecord],
        query: str,
        interpretation: str,
        is_follow_up: bool = False,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        unrecognized_items: Optional[List[str]] = None,
        cost_sink: Optional[List[CostResult]] = None,
    ) -> str:
        """Format the query results into a readable response with conversation awareness

        Async for the same reason as parse_user_query — the Gemini call is
        issued through a native async client rather than a thread
        (see docs/adr/0003-native-async-gemini-client.md).
        """

        # Detect if we should recommend Deep Research
        should_recommend_deep_research = self._should_recommend_deep_research(
            records, query, interpretation
        )

        # Try DSPy first if enabled and we have records
        if self.use_dspy and self.dspy_response_formatter and records:
            dspy_result = self._format_with_dspy(
                records=records,
                query=query,
                interpretation=interpretation,
                is_follow_up=is_follow_up,
                conversation_history=conversation_history,
                recommend_deep_research=should_recommend_deep_research,
            )
            if dspy_result is not None:
                return dspy_result
            logger.warning("DSPy formatting failed, falling back to Gemini")

        if not records:
            if unrecognized_items:
                items_str = ", ".join(f"'{i}'" for i in sorted(set(unrecognized_items)))
                msg = f"The metric(s) {items_str} are not available in our dataset."
                if self.metadata and self.metadata.get("standard_items"):
                    sample = ", ".join(self.metadata["standard_items"][:20])
                    msg += f" Available metrics include: {sample}."
                if should_recommend_deep_research:
                    msg += " For more comprehensive data you might want to try Deep Research."
                return msg
            if should_recommend_deep_research:
                return "Our database has no data that matches your query. This does not mean that the company has not reported it. For more comprehensive financial information and detailed analysis, you might want to try Deep Research, our comprehensive research tool, which may have access to more granular financial data."
            else:
                return "Our database has no data that matches your query. This does not mean that the company has not reported it."

        if not self.model:
            # Fallback to basic formatting
            if should_recommend_deep_research:
                return f"Found {len(records)} records matching your query. Here's a summary of the data. For more detailed analysis, consider trying Deep Research, our comprehensive research tool."
            else:
                return f"Found {len(records)} records matching your query. Here's a summary of the data."
        # Use Gemini to create a natural language response
        data_summary = [r.dict() for r in records[:20]]  # Limit to first 20 records for prompt
        # Get conversation context for more natural responses
        conversation_context = ""
        if is_follow_up and conversation_history:
            recent_messages = conversation_history[-4:]
            conversation_context = "\n".join(
                [
                    f"{msg.get('role', 'unknown')}: {msg.get('content', '')}"
                    for msg in recent_messages
                ]
            )
        if self.metadata:
            available_years = ", ".join(self.metadata.get("years", []))
            available_metrics = ", ".join(self.metadata.get("standard_items", []))
            followup_constraint = f"""IMPORTANT: Only suggest follow-up questions about data the database actually contains.
Available years: {available_years}
Available metrics: {available_metrics}
Valid follow-ups: a different year from the list above, a different metric from the list above, or comparing a different company/symbol.
Do NOT provide any analysis, data, or commentary regarding share prices, dividends per share, analyst ratings, or any metric not in the available metrics list."""
        else:
            followup_constraint = """IMPORTANT: Only suggest follow-up questions about data you have seen returned above.
Do NOT provide any analysis, data, or commentary regarding share prices, dividends per share, or any metric not already shown in the results."""
        prompt = f"""
            Create a concise, informative response to the user's financial data query.
            {'This is a follow-up question in an ongoing conversation.' if is_follow_up else ''}
            {"Recent conversation:" if conversation_context else ""}
            {conversation_context}
            User Query: "{query}"
            Query Interpretation: "{interpretation}"
            Data Found ({len(records)} total records, showing first {min(20, len(records))}):
            {json.dumps(data_summary, indent=2)}
            {"DEEP_RESEARCH_RECOMMENDATION: The system has detected this query may benefit from more comprehensive data. Include a recommendation to try Deep Research." if should_recommend_deep_research else ""}

            Create a natural language response that:
            1. {"Acknowledges this is a follow-up and references previous context" if is_follow_up else "Confirms what data was found"}
            2. Highlights key insights or patterns
            3. Formats numbers appropriately (e.g., millions, billions)
            4. Suggests relevant follow-up questions that involve querying more financial data
            5. {"Maintains conversational continuity" if is_follow_up else "Sets up potential follow-up questions"}
            {"6. IMPORTANT: Include a recommendation to try 'Deep Research, our comprehensive research tool' for more detailed financial information, as the current data may be limited for this type of query." if should_recommend_deep_research else ""}

            {followup_constraint}
            If a requested figure is missing or "N/A", say only that our database does not have it. Do NOT say or imply that the company has not reported or published it.
            All figures are for the full financial year, not for a quarter. If the user asked for a quarter, say so.
            Do NOT suggest creating charts, performing calculations, generating reports, or any other actions.

            Keep the response concise but informative. Be conversational and natural.
        """
        model_name = os.getenv("GEMINI_MODEL_NAME", "gemini-3.7-flash")
        start_time = time.time()
        try:
            with traced_observation(
                "format_response", as_type="generation", model=model_name, input=prompt
            ) as gen:
                # Deprecated google.generativeai async entry point; see the note
                # in parse_user_query and ADR 0003's follow-up.
                response = await self.model.generate_content_async(prompt)
                duration = time.time() - start_time
                cost_result = calculate_cost_from_response(
                    model_name, response, phase="format_response"
                )
                if cost_sink is not None:
                    cost_sink.append(cost_result)
                if gen is not None:
                    gen.update(
                        output=response.text,
                        usage_details={
                            "input": cost_result.token_usage.input_tokens,
                            "output": cost_result.token_usage.output_tokens,
                        },
                    )
            record_ai_request(
                model=model_name,
                duration=duration,
                success=True,
                input_tokens=cost_result.token_usage.input_tokens,
                output_tokens=cost_result.token_usage.output_tokens,
            )
            return response.text
        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"Error generating AI response: {e}")
            record_ai_request(model=model_name, duration=duration, success=False)
            # Fallback to basic formatting
            return (
                f"Found {len(records)} records matching your query. Here's a summary of the data."
            )
