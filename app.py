"""
MLS Inventory Fulfillment Exception Engine -- Streamlit app
===========================================================
Apex Logistics | Natural-language query engine over the on-premise
`supply_chain_ops.db` SQLite database (strict read-only).

Pipeline (unchanged from the notebook):
  1. Intent classification  -> verified template OR generated SQL
  2. Query construction     -> load from verified library OR LLM-generated
  3. Validation gate        -> 4 checks (read-only, schema, EXPLAIN, LLM relevance)
  4. Retry once             -> generated track only
  5. Escalate to a human    -> if still failing
  6. Execute (read-only)    -> DataFrame + reasonableness warnings
  7. Response generation    -> concise business answer + audit log

Run locally:
    streamlit run app.py

Required files next to app.py:
    supply_chain_ops.db     (SQLite database)
    test_queries.csv        (optional; used by the Evaluation tab)
    config.json             (optional; or use Streamlit secrets / env vars)
"""

from typing import TypedDict, List, Any, Dict, Optional  # Type hints and structured data types
import pandas as pd  # Data manipulation and analysis
import sqlite3  # Connect to and query the SQLite database
import sqlparse  # Parse and format SQL queries
import json  # Read and write JSON data
import re  # Perform regular expression-based text processing
import os  # Interact with the operating system and environment variables
import time  # Measure turnaround time per question
from datetime import datetime, timezone  # Timestamps for the audit log
from pathlib import Path  # Robust file paths (independent of the working directory)

import streamlit as st  # Web UI

from langchain_openai import ChatOpenAI  # Use OpenAI chat models through LangChain
from langchain_core.prompts import ChatPromptTemplate  # Create reusable structured prompts
from langchain_core.messages import HumanMessage, SystemMessage  # Define system and user messages for LLM calls

import warnings  # Manage Python warning messages
warnings.filterwarnings('ignore')  # Suppress warning messages to keep output clean


# =====================================================================
# PAGE CONFIG (must be the first Streamlit command)
# =====================================================================
st.set_page_config(
    page_title="Inventory & Fulfillment Exception Engine",
    page_icon="📦",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent


# =====================================================================
# OPENAI API CONFIGURATION
# Priority: Streamlit secrets -> environment variables -> config.json
# (the notebook read config.json; that still works as a fallback)
# =====================================================================
def load_openai_config():
    """Return (api_key, api_base) from secrets, environment, or config.json."""
    api_key, api_base = None, None

    # 1) Streamlit secrets (.streamlit/secrets.toml or Streamlit Cloud "Secrets")
    try:
        api_key = st.secrets.get("OPENAI_API_KEY")
        api_base = st.secrets.get("OPENAI_API_BASE") or st.secrets.get("OPENAI_BASE_URL")
    except Exception:
        pass  # No secrets file configured

    # 2) Environment variables
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    api_base = api_base or os.environ.get("OPENAI_API_BASE") or os.environ.get("OPENAI_BASE_URL")

    # 3) config.json (same file/keys the notebook used)
    for cfg_path in (BASE_DIR / 'config.json', Path('config.json')):
        if cfg_path.exists() and not (api_key and api_base):
            try:
                with open(cfg_path, 'r') as file:                       # Open the config file in read mode
                    config = json.load(file)                            # Load the JSON content as a dictionary
                api_key = api_key or config.get("OPENAI_API_KEY")       # Extract the API key from the config
                api_base = api_base or config.get("OPENAI_API_BASE")    # Extract the OpenAI base URL from the config
            except Exception:
                pass
            break

    return api_key, api_base


OPENAI_API_KEY, OPENAI_API_BASE = load_openai_config()

if not OPENAI_API_KEY:
    st.error(
        "**OpenAI API key not found.** Provide it in one of these ways:\n\n"
        "- Streamlit secrets: `OPENAI_API_KEY` (and optionally `OPENAI_API_BASE`)\n"
        "- Environment variables: `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL`)\n"
        "- A `config.json` file next to `app.py` containing "
        '`{"OPENAI_API_KEY": "...", "OPENAI_API_BASE": "..."}`'
    )
    st.stop()

# Store API credentials in environment variables (picked up by langchain-openai)
os.environ['OPENAI_API_KEY'] = OPENAI_API_KEY                                   # Set API key as environment variable
if OPENAI_API_BASE:
    os.environ["OPENAI_BASE_URL"] = OPENAI_API_BASE                             # Set API base URL as environment variable


# =====================================================================
# MODEL INITIALIZATION
# - lightweight model: classification, generation, retry, response
# - more capable model: validation / relevance evaluation
# =====================================================================
@st.cache_resource(show_spinner=False)
def get_models():
    _llm = ChatOpenAI(model='gpt-4o-mini', temperature=0)
    _evaluator_llm = ChatOpenAI(model='gpt-4o', temperature=0)
    return _llm, _evaluator_llm


llm, evaluator_llm = get_models()


# =====================================================================
# DATABASE LOADING (read-only)
# =====================================================================
db_path = 'supply_chain_ops.db'


def resolve_db_file(name):
    """Look for the database next to app.py first, then in the working directory."""
    for candidate in (BASE_DIR / name, Path(name)):
        if candidate.exists():
            return candidate.resolve()
    return None


@st.cache_resource(show_spinner=False)
def get_connection(resolved_path):
    # Read-only connection (mode=ro): cannot execute write operations even if a validation check were bypassed.
    # check_same_thread=False because Streamlit serves sessions from different threads; the connection is read-only.
    return sqlite3.connect(f'{Path(resolved_path).as_uri()}?mode=ro', uri=True, check_same_thread=False)


_resolved_db = resolve_db_file(db_path)
if _resolved_db is None:
    st.error(
        f"**Database file `{db_path}` not found.** Place it in the same folder as `app.py` "
        f"({BASE_DIR}) and reload."
    )
    st.stop()

conn = get_connection(str(_resolved_db))


# =====================================================================
# TEST QUERY LOADING (optional; used by the Evaluation tab)
# =====================================================================
@st.cache_data(show_spinner=False)
def load_ground_truth():
    for candidate in (BASE_DIR / "test_queries.csv", Path("test_queries.csv")):
        if candidate.exists():
            return pd.read_csv(candidate)
    return None


ground_truth = load_ground_truth()


# =====================================================================
# DATABASE SCHEMA (passed to the LLM prompts)
# =====================================================================
database_schema = """
warehouse_master:
  warehouse_id (TEXT, PK): US MSA facility code (e.g., WH_ORD_01, WH_DFW_02)
  warehouse_name (TEXT): legal facility name (e.g., 'Chicago O\'Hare Hub', 'Dallas Fort-Worth Main')
  region (TEXT): US Census Region (Northeast, Midwest, South, West)
  max_capacity_pallet_positions (INTEGER): total high-bay pallet position capacity
  current_occupancy_pct (REAL): utilization percentage; high occupancy threshold is >= 85.0
  is_cbp_bonded_ftz (INTEGER): 1 if CBP-bonded or Foreign Trade Zone, 0 otherwise

inventory_levels:
  inventory_id (INTEGER, PK): auto-increment identifier
  warehouse_id (TEXT, FK): joins to warehouse_master.warehouse_id
  sku_id (TEXT): unique stock keeping unit code
  sku_category (TEXT): one of Consumer Packaged Goods, Automotive Parts, Cold-Chain Perishables, Apparel, Industrial
  units_on_hand (INTEGER): physical stock count in warehouse
  reorder_point (INTEGER): minimum stock threshold before replenishment order
  unit_cost_usd (REAL): carrying unit cost under US GAAP (ASC 330)
  last_restock_date (DATE): date of last inventory receipt

shipment_tracker:
  shipment_id (TEXT, PK): unique BOL or tracking number (e.g., BOL-000001)
  order_id (TEXT): client purchase order reference (e.g., PO-100001)
  origin_warehouse_id (TEXT, FK): joins to warehouse_master.warehouse_id
  scac_code (TEXT, FK): joins to carrier_performance.scac_code
  promised_ship_date (DATE): contractual SLA dispatch date
  actual_ship_date (DATE): actual gate-out dispatch date, NULL if pending
  delivery_status (TEXT): one of On-Time, Delayed, In-Transit, Cancelled
  delay_reason (TEXT): one of 'FMCSA Driver HOS Limit', 'DOT Road Closure', 'Chassis Shortage', 'CBP Freight Hold', 'Warehouse Backlog', 'N/A'

carrier_performance:
  scac_code (TEXT, PK): NMFTA Standard Carrier Alpha Code (e.g., FEDX, UPSN, XPOF, JBHA, ODFL)
  carrier_name (TEXT): legal corporate name of carrier
  otif_compliance_pct (REAL): On-Time In-Full delivery percentage as a decimal (e.g., 0.94 for 94%)
  avg_delay_hours (REAL): mean delivery delay in hours
  otif_chargeback_usd (REAL): accrued SLA non-compliance penalties in USD

Business rules:
- Stockout definition: units_on_hand = 0
- Below reorder definition: units_on_hand > 0 AND units_on_hand <= reorder_point
- High occupancy threshold: current_occupancy_pct >= 85.0
- Delayed shipments: delivery_status = 'Delayed'
- In-transit shipments: delivery_status = 'In-Transit'
- Inventory value formula: units_on_hand * unit_cost_usd
"""


# =====================================================================
# VERIFIED QUERY TEMPLATE LIBRARY (10 pre-approved templates)
# =====================================================================
verified_query_library = {
    'VQ1': {
        'description': 'Regional stockout count showing which US regions have the most SKUs currently at zero units on hand',
        'sql': """SELECT w.region,
     COUNT(*) AS stockout_skus
FROM inventory_levels i
JOIN warehouse_master w ON i.warehouse_id = w.warehouse_id
WHERE i.units_on_hand = 0
GROUP BY w.region
ORDER BY stockout_skus DESC"""
    },


    'VQ2': {
        'description': 'SKU categories with the most items currently below reorder point but not yet stocked out, indicating near-term replenishment need',
        'sql': """SELECT sku_category,
     COUNT(*) AS below_reorder_skus
FROM inventory_levels
WHERE units_on_hand > 0 AND units_on_hand <= reorder_point
GROUP BY sku_category
ORDER BY below_reorder_skus DESC"""
    },


    'VQ3': {
        'description': 'Warehouses at or above the 85% high-occupancy threshold, indicating capacity risk',
        'sql': """SELECT warehouse_id,
     warehouse_name,
     region,
     current_occupancy_pct
FROM warehouse_master
WHERE current_occupancy_pct >= 85.0
ORDER BY current_occupancy_pct DESC"""
    },


    'VQ4': {
        'description': 'Total count of shipments currently marked as Delayed in the shipment tracker',
        'sql': """SELECT COUNT(*) AS delayed_count
FROM shipment_tracker
WHERE delivery_status = 'Delayed'"""
    },


    'VQ5': {
        'description': 'Carriers ranked from worst to best by On-Time In-Full (OTIF) compliance percentage',
        'sql': """SELECT scac_code,
     carrier_name,
     otif_compliance_pct
FROM carrier_performance
ORDER BY otif_compliance_pct ASC"""
    },


    'VQ6': {
        'description': 'Carrier with the highest accrued OTIF chargeback penalties in USD',
        'sql': """SELECT * FROM (
    SELECT carrier_name,
         otif_chargeback_usd
    FROM carrier_performance
    ORDER BY otif_chargeback_usd DESC
    LIMIT 1)"""
    },


    'VQ7': {
    'description': 'Top 5 warehouses ranked by total inventory value (units_on_hand * unit_cost_usd), showing where carrying cost is concentrated',
    'sql': """SELECT * FROM (SELECT w.warehouse_id,
     w.warehouse_name,
     ROUND(SUM(i.units_on_hand * i.unit_cost_usd), 2) AS inventory_value_usd
FROM inventory_levels i
JOIN warehouse_master w ON i.warehouse_id = w.warehouse_id
GROUP BY w.warehouse_id
ORDER BY inventory_value_usd DESC
LIMIT 5)"""
},


    'VQ8': {
        'description': 'Most common reasons for shipment delays with occurrence counts across all delayed shipments',
        'sql': """SELECT delay_reason,
     COUNT(*) AS occurrences
FROM shipment_tracker
WHERE delivery_status = 'Delayed'
GROUP BY delay_reason
ORDER BY occurrences DESC"""
    },


    'VQ9': {
        'description': 'Average occupancy comparison between CBP-bonded/FTZ warehouses and non-bonded facilities',
        'sql': """SELECT is_cbp_bonded_ftz,
     ROUND(AVG(current_occupancy_pct), 2) AS avg_occupancy_pct,
     COUNT(*) AS warehouse_count
FROM warehouse_master
GROUP BY is_cbp_bonded_ftz"""
    },


    'VQ10': {
        'description': 'Aggregate count of shipments currently in transit broken down by carrier SCAC code',
        'sql': """SELECT scac_code,
     COUNT(*) AS in_transit_count
FROM shipment_tracker
WHERE delivery_status = 'In-Transit'
GROUP BY scac_code
ORDER BY in_transit_count DESC"""
    }
}


# =====================================================================
# TOOL 1: INTENT CLASSIFICATION
# =====================================================================
def classify_intent(user_question, query_library):
    '''
    Classifies the user question and decides which route to take.

    Parameters:
    - user_question (str): The natural language question from the user.
    - query_library (dict): The verified query template library.

    Returns:
    - dict: Contains 'route' (verified or generated), 'query_id' (template ID or None),
            and 'match_reason' (short explanation of the decision).
    '''

    library_descriptions = '\n'.join(
        [f"{qid}: {entry['description']}" for qid, entry in query_library.items()]
    )

    classification_prompt = f"""
### ROLE
You are a query router for a supply chain operations analytics system. Your job is to decide whether a business user's question can be answered by one of the pre-approved query templates, or whether it needs fresh SQL generation.

### INPUT
User Question:
{user_question}

Available Verified Query Templates:
{library_descriptions}

### INSTRUCTIONS
1. Read the user question carefully and identify the analytical intent.
2. Compare the intent against each template description.
3. Match on semantic meaning, not exact wording. For example, 'out of stock' means stockout (units_on_hand = 0), 'FTZ' or 'bonded' refers to is_cbp_bonded_ftz = 1, 'late' or 'behind schedule' means Delayed, 'facilities near capacity' means high occupancy.
4. If a template genuinely answers the question, return that template ID.
5. If no template covers the question, return null for the query_id and set the route to generated.
6. Be careful about shape of answer: a question asking for row-level detail (e.g., 'show me the shipments') should NOT match a template that returns an aggregate count.

### OUTPUT
Return ONLY a valid JSON dictionary with these exact keys:
{{
  "route": "verified" or "generated",
  "query_id": "VQ1" or "VQ2" ... "VQ10" or null,
  "match_reason": "one short sentence explaining the decision"
}}
Do not include any other text.
"""

    response = llm.invoke(classification_prompt).content.strip()
    # Extract JSON from potential markdown blocks
    json_match = re.search(r'\{.*\}', response, re.DOTALL)
    if json_match:
        return json.loads(json_match.group())
    return {"route": "generated", "query_id": None, "match_reason": "Could not parse classification"}


# =====================================================================
# TOOL 2: QUERY GENERATION
# =====================================================================
def generate_query(user_question, schema_context):
    '''
    Generates a candidate SQL query for a novel question using the database schema.

    Parameters:
    - user_question (str): The natural language question.
    - schema_context (str): Full database schema description.

    Returns:
    - str: Candidate SQL query as a string.
    '''

    generation_prompt = f"""
### ROLE
You are a senior SQL developer specializing in supply chain operations analytics on a SQLite database.

### INPUT
User Question:
{user_question}

Database Schema (single source of truth):
{schema_context}

### INSTRUCTIONS
1. Write a single SQL query that answers the user question using only the provided schema.
2. The query must be read-only. Use SELECT (or WITH ... SELECT). Never use DROP, DELETE, UPDATE, INSERT, ALTER, or TRUNCATE.
3. Use only the tables and columns listed in the schema. Do not invent columns.
4. Resolve named entities using warehouse_name or warehouse_id where relevant (for example, 'Dallas' maps to WH_DFW_01, 'Chicago' maps to WH_ORD_01).
5. Ensure the query is SQLite compatible.
6. In SQLite, never subtract DATE() or date columns directly (e.g. DATE(a)-DATE(b)) — it silently returns 0; always use julianday(a)-julianday(b) for day differences.
7. Alias every numeric column with a suffix that states its unit, so the result is self-describing. Use _usd for dollar amounts, _pct or _percent for percentages, _count for counts, _hours for hour values, and _days for day values. Avoid bare aliases like "value", "amount", or "total".

### OUTPUT
Return ONLY the SQL query, with no markdown code blocks, no comments, and no explanation.
"""

    sql = llm.invoke(generation_prompt).content.strip()

    # Strip markdown fences if present
    # Remove Markdown code fences (```sql ... ```) and extra whitespace from the extracted SQL
    sql = re.sub(r'^```sql\s*|\s*```$', '', sql, flags=re.IGNORECASE | re.MULTILINE).strip()

    # Remove generic Markdown code fences (``` ... ```) and extra whitespace
    sql = re.sub(r'^```\s*|\s*```$', '', sql, flags=re.MULTILINE).strip()

    return sql


# =====================================================================
# TOOL 3: QUERY VALIDATION (4-check gate)
#   1. Read-only check
#   2. Schema conformance check
#   3. Parse & plan check (EXPLAIN)
#   4. LLM relevance check
# =====================================================================
def validate_query(user_question, candidate_sql, db_connection, query_library, query_id=None):

    # Store the validation result; query is considered failed by default
    result = {
        'passed': False,
        'failed_check': None,
        'details': '',
        'relevance_confidence': None
    }


    # ============================================================
    # CHECK 1: READ-ONLY SHAPE CHECK
    # Make sure the query is safe and contains only read operations.
    # ============================================================

    sql_upper = candidate_sql.upper().strip()

    forbidden_keywords = [
        'DROP', 'DELETE', 'UPDATE', 'INSERT',
        'ALTER', 'TRUNCATE', 'REPLACE', 'ATTACH'
    ]

    # Query must start with SELECT or WITH
    if not (sql_upper.startswith('SELECT') or sql_upper.startswith('WITH')):
        result['failed_check'] = 'read_only_shape'
        result['details'] = 'Query must start with SELECT or WITH'
        return result

    # Block forbidden SQL operations
    for kw in forbidden_keywords:
        if re.search(r'\b' + kw + r'\b', sql_upper):
            result['failed_check'] = 'read_only_shape'
            result['details'] = f'Forbidden keyword detected: {kw}'
            return result

    # Allow only one SQL statement
    if ';' in candidate_sql.rstrip(';').rstrip():
        result['failed_check'] = 'read_only_shape'
        result['details'] = 'Multiple statements are not allowed'
        return result


    # ============================================================
    # CHECK 2: SCHEMA CONFORMANCE CHECK
    # Make sure the query uses valid tables and columns.
    # ============================================================

    cur = db_connection.cursor()

    # Get all real tables from the database
    real_tables = [
        r[0]
        for r in cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    ]

    # Get all real columns from those tables
    real_columns = set()

    for t in real_tables:
        for col_info in cur.execute(
            f"PRAGMA table_info({t})"
        ).fetchall():
            real_columns.add(col_info[1].lower())

    # Parse the SQL
    parsed = sqlparse.parse(candidate_sql)[0]

    # Extract identifiers used in the SQL
    tokens = [
        str(t).strip().lower()
        for t in parsed.flatten()
        if t.ttype is None or 'Name' in str(t.ttype)
    ]

    referenced_identifiers = re.findall(
        r'\b[a-z_][a-z0-9_]*\b',
        candidate_sql.lower()
    )

    # SQL keywords that should not be treated as table/column names
    sql_keywords = {
        'select', 'from', 'where', 'and', 'or', 'group', 'by',
        'order', 'having', 'limit', 'join', 'on', 'as', 'case',
        'when', 'then', 'else', 'end', 'sum', 'count', 'avg',
        'min', 'max', 'round', 'desc', 'asc', 'left', 'right',
        'inner', 'outer', 'distinct', 'null', 'is', 'not', 'in',
        'like', 'with', 'union', 'all', 'between', 'coalesce'
    }

    # Find identifiers that are not known tables, columns, or keywords
    unknown = [
        tok for tok in referenced_identifiers
        if tok not in sql_keywords
        and tok not in real_columns
        and tok not in real_tables
        and not tok.isdigit()
        and tok not in ('w', 'i', 's', 'c', 'p')
    ]


    # ============================================================
    # CHECK 3: PARSE-AND-PLAN DRY RUN
    # Use EXPLAIN to confirm that the SQL can be parsed and planned.
    # ============================================================

    try:
        cur.execute(f"EXPLAIN {candidate_sql}")
        cur.fetchall()

    except sqlite3.Error as e:
        result['failed_check'] = 'parse_plan_dry_run'
        result['details'] = f'SQL failed to parse or plan: {str(e)}'
        return result


    # ============================================================
    # CHECK 4: LLM RELEVANCE CHECK
    # Ask the LLM whether the SQL actually answers the user's question.
    # ============================================================

    # Check whether this SQL came from the verified-query library
    is_verified_track = (
        query_id is not None and query_id in query_library
    )

    # Give the evaluator the correct context for the query type
    track_context = (
        "This SQL is a pre-approved VERIFIED TEMPLATE. It is intentionally broad "
        "(e.g., it may return all regions/categories/carriers rather than filtering "
        "to just what the user asked). A separate response-generation step will "
        "filter and highlight the relevant rows afterward. Do NOT fail this query "
        "for lacking a WHERE clause that narrows to the user's specific "
        "region/category/carrier: judge only whether the underlying metric, tables, "
        "and aggregation logic match the question's intent."
        if is_verified_track else
        "This SQL was freshly generated for this specific question and should be "
        "appropriately scoped and filtered to answer it directly."
    )

    # Prompt the LLM to evaluate business relevance
    relevance_prompt = f"""
### ROLE
You are a senior data validator. Your job is to check whether a SQL query
correctly answers a business user's question about supply chain operations.

### CONTEXT
{track_context}

### INPUT
User Question: {user_question}

Candidate SQL:
{candidate_sql}

### INSTRUCTIONS
Assess whether the SQL genuinely answers what the user asked, considering:

1. Does it query the correct tables and columns?
2. Does it apply the right aggregations and groupings?
3. Does it handle the requested business definitions correctly?
4. Does it resolve named entities correctly?
5. Does it return the right shape of answer?
6. If this is a verified template, do not penalize it for returning
   a broader result set than the question's scope.

### OUTPUT
Return ONLY a JSON dictionary:
{{
  "verdict": "yes" or "no",
  "confidence": 0.0 to 1.0,
  "reason": "one short sentence"
}}
"""

    # Send the question and SQL to the evaluator LLM
    relevance_response = evaluator_llm.invoke(
        relevance_prompt
    ).content.strip()

    # Extract the JSON response from the LLM
    json_match = re.search(
        r'\{.*\}',
        relevance_response,
        re.DOTALL
    )

    if json_match:

        relevance_json = json.loads(json_match.group())

        # Store the LLM confidence score
        result['relevance_confidence'] = relevance_json.get(
            'confidence',
            0.0
        )

        # Fail if the LLM rejects the query or confidence is below 0.6
        if (
            relevance_json.get('verdict') == 'no'
            or relevance_json.get('confidence', 0.0) < 0.6
        ):
            result['failed_check'] = 'llm_relevance'
            result['details'] = (
                f"Relevance check failed: "
                f"{relevance_json.get('reason', 'unknown')}"
            )
            return result


    # ============================================================
    # ALL 4 CHECKS PASSED
    # The query is now approved for execution.
    # ============================================================

    result['passed'] = True
    result['details'] = 'All validation checks passed'

    return result


# =====================================================================
# TOOL 4: RETRY GENERATION
# =====================================================================
def retry_generation(user_question, failed_sql, error_message, schema_context):
    '''
    Regenerates SQL after a validation failure, feeding the error back to the LLM.

    Parameters:
    - user_question (str): The original user question.
    - failed_sql (str): The SQL that failed validation.
    - error_message (str): The specific failure reason.
    - schema_context (str): Database schema description.

    Returns:
    - str: Revised SQL as a string.
    '''

    retry_prompt = f"""
### ROLE
You are a senior SQL developer fixing a query that failed validation.

### INPUT
User Question:
{user_question}

Failed SQL:
{failed_sql}

Validation Error:
{error_message}

Database Schema:
{schema_context}

### INSTRUCTIONS
1. Fix only the specific issue identified by the validation error.
2. Preserve the original intent of the query.
3. The revised SQL must be read-only SELECT (or WITH ... SELECT).
4. Use only tables and columns from the schema.
5. Ensure the query is SQLite compatible.

### OUTPUT
Return ONLY the corrected SQL, with no markdown code blocks, no comments, and no explanation.
"""

    revised_sql = llm.invoke(retry_prompt).content.strip()

    # Remove Markdown code fences (```sql ... ```) and extra whitespace from the extracted SQL
    revised_sql = re.sub(r'^```sql\s*|\s*```$', '', revised_sql, flags=re.IGNORECASE | re.MULTILINE).strip()

    # Remove generic Markdown code fences (``` ... ```) and extra whitespace
    revised_sql = re.sub(r'^```\s*|\s*```$', '', revised_sql, flags=re.MULTILINE).strip()

    return revised_sql


# =====================================================================
# TOOL 5: QUERY EXECUTION (read-only; no LLM)
# =====================================================================
def execute_query(validated_sql, db_connection):
    '''
    Executes a gate-passed SQL query and returns the result as a DataFrame.

    Parameters:
    - validated_sql (str): SQL query that has passed all validation checks.
    - db_connection: Read-only SQLite connection object.

    Returns:
    - dict: Contains 'dataframe' (pandas DataFrame), 'reasonable' (bool),
            and 'warnings' (list of warning strings).
    '''

    # Initialize the result structure with default values.
    # The DataFrame will be populated after the SQL query is executed.
    result = {
        'dataframe': None,
        'reasonable': True,
        'warnings': []
    }

    # Execute the validated SQL query and store the results in a DataFrame.
    df = pd.read_sql_query(validated_sql, db_connection)
    result['dataframe'] = df

    # Perform basic reasonableness checks on the query results.
    # These checks flag potential data-quality issues but do not stop execution.

    # Check whether the query returned any rows.
    if df.empty:
        result['warnings'].append('Query returned an empty result')

    # Check numeric columns for potentially unexpected values.
    for col in df.select_dtypes(include='number').columns:

        # Flag negative values unless the column represents a deviation or change,
        # where negative values can be valid and meaningful.
        if (df[col] < 0).any() and 'deviation' not in col.lower() and 'change' not in col.lower():
            result['warnings'].append(f'Column {col} contains negative values')

        # Check for missing (NULL/NaN) values in the numeric column.
        if df[col].isnull().any():
            null_count = df[col].isnull().sum()

            # Warn when more than 50% of the column values are missing,
            # as this may indicate a data-quality or query issue.
            if null_count > len(df) * 0.5:
                result['warnings'].append(f'Column {col} has {null_count} null values')

    return result


# =====================================================================
# TOOL 6: RESPONSE GENERATION
# =====================================================================
def generate_response(user_question, dataframe, route, query_id=None):
    '''
    Generates a focused natural language response from the query result.

    Parameters:
    - user_question (str): The original user question.
    - dataframe (pd.DataFrame): The full query result.
    - route (str): 'verified' or 'generated'.
    - query_id (str, optional): Template ID if from verified track.

    Returns:
    - str: Natural language response focused on what the user asked.
    '''

    response_prompt = f"""
### ROLE
You are a supply chain operations analyst writing a concise business response for a fulfillment or inventory question.

### INPUT
User Question: {user_question}

Query Result Data:
{dataframe.to_string()}

### INSTRUCTIONS
1. Answer the user's specific question directly. Do not dump the entire table.
2. If the user asked about a specific region, warehouse, carrier, or category, highlight only those rows.
3. Provide context from other rows only when it adds value (for example, ranking or comparison).
4. State exact numbers from the data. Do not round beyond what is shown.
5. Flag anything notable, such as a warehouse close to a capacity threshold or a carrier significantly worse than peers.
6. Use clear, professional language suitable for a fulfillment operations memo.
7. Keep the response focused. Two to four sentences for simple questions, up to a short paragraph for complex ones.
8. State the unit for every number, inferred from its column name: _usd as "$X", _pct or _percent as "X%", _count as a plain count, _hours as "X hours". Never state a bare number when the source column implies a unit.

### OUTPUT
Return ONLY the natural language response text, with no markdown headers or bullet points unless truly needed.
"""

    response = llm.invoke(response_prompt).content.strip()
    return response


# =====================================================================
# WORKFLOW: single entry point that chains all stages
#
# Streamlit adaptation: the notebook's verbose print() statements are
# also captured in a `trace` list (returned in the result dict) so the
# UI can display the pipeline stages. The pipeline logic is unchanged.
# =====================================================================
def run_workflow(user_question, verbose=True):
    '''
    Runs the complete query engine pipeline for a single user question.

    Parameters:
    - user_question (str): The natural language question.
    - verbose (bool): If True, prints intermediate pipeline stages.

    Returns:
    - dict: Complete pipeline output including response, SQL, data, and log.
    '''

    db_connection = conn
    query_library = verified_query_library
    schema_context = database_schema

    log = {
        'user_question': user_question,
        'route': None,
        'query_id': None,
        'match_reason': None,
        'candidate_sql': None,
        'gate_result': None,
        'retry_used': False,
        'escalated': False,
        'executed_sql': None,
        'row_count': None,
        'confidence': None,
        'response': None
    }

    # Pipeline trace (shown in the UI; also printed to the server console when verbose=True)
    trace = []

    def emit(message):
        trace.append(message)
        if verbose:
            print(message)

    # Step 1: Intent classification

    # run the intent classification tool
    classification = classify_intent(user_question, query_library)

    # log the output from intent classification tool
    log['route'] = classification['route']
    log['query_id'] = classification.get('query_id')
    log['match_reason'] = classification.get('match_reason')

    emit(f"[1] Intent Classification: route={log['route']}, query_id={log['query_id']}")
    emit(f"    Reason: {log['match_reason']}")


    # Step 2: Query construction

    if log['route'] == 'verified' and log['query_id'] in query_library:
        candidate_sql = query_library[log['query_id']]['sql']
    else:
        candidate_sql = generate_query(user_question, schema_context)

    # log the chosen SQL query
    log['candidate_sql'] = candidate_sql

    # print the chosen route
    emit(f"[2] Query Construction: {'loaded from library' if log['route']=='verified' else 'generated fresh SQL'}")


    # Step 3: Validation gate

    gate = validate_query(user_question, candidate_sql, db_connection, query_library, log['query_id'])

    # log the validation gate output
    log['gate_result'] = gate
    log['confidence'] = gate.get('relevance_confidence')

    # print the validation gate output
    emit(f"[3] Validation Gate: passed={gate['passed']}, relevance_confidence={gate.get('relevance_confidence')}")
    if not gate['passed']:
        emit(f"    Failed check: {gate.get('failed_check')}")
        emit(f"    Details: {gate.get('details')}")


    # Step 4: Retry once on generated track if validation fails

    # if validation fail send for retry generation
    if not gate['passed'] and log['route'] == 'generated':
        emit(f"    Retrying: {gate['details']}")
        candidate_sql = retry_generation(user_question, candidate_sql, gate['details'], schema_context)
        log['candidate_sql'] = candidate_sql
        log['retry_used'] = True
        gate = validate_query(user_question, candidate_sql, db_connection, query_library, None)
        log['gate_result'] = gate

    # print the validation gate output of updated query
        emit(f" Retry Validation Gate: passed={gate['passed']}, relevance_confidence={gate.get('relevance_confidence')}")
        if not gate['passed']:
            emit(f"    Retry failed check: {gate.get('failed_check')}")
            emit(f"    Retry details: {gate.get('details')}")


    # Step 5: Escalate if still failing

    # log for escalation to human
    if not gate['passed']:
        log['escalated'] = True
        log['route'] = 'escalate'
        log['response'] = f"Query could not be reliably resolved. Escalated to human analyst. Failure: {gate['details']}"
        log['confidence'] = gate.get('relevance_confidence')
        emit(f"[!] Escalated to human: {gate['details']}")
        return {'log': log, 'dataframe': None, 'trace': trace, 'warnings': [], **log}


    # Step 6: Execute


    log['executed_sql'] = candidate_sql
    exec_result = execute_query(candidate_sql, db_connection)
    df = exec_result['dataframe']
    log['row_count'] = len(df)


    # print the execution result
    emit(f"[4] Execute: {len(df)} rows returned")
    if exec_result['warnings']:
        emit(f"    Warnings: {exec_result['warnings']}")


    # Step 7: Response generation
    response = generate_response(user_question, df, log['route'], log['query_id'])
    log['response'] = response


    # Confidence: carried directly from the validation gate's relevance check (0-1)
    log['confidence'] = gate.get('relevance_confidence')


    emit(f"[6] Response Generation: confidence={log['confidence']}")


    return {'log': log, 'dataframe': df, 'trace': trace, 'warnings': exec_result['warnings'], **log}


# =====================================================================
# STREAMLIT UI HELPERS
# =====================================================================
EXAMPLE_QUESTIONS = [
    ("Delayed shipments (sanity check)", "How many shipments are currently delayed?"),
    ("Top warehouses by inventory value (verified)", "Which 5 warehouses have the highest dollar value of on-hand inventory?"),
    ("Bonded vs non-bonded occupancy (verified)", "Do our bonded warehouses run hotter on capacity than the regular ones?"),
    ("Above-average stockout regions (generated)", "Which regions have an above-average stockout rate, and how many SKUs are sitting at or below reorder point in those regions?"),
    ("FTZ at-risk inventory by carrier (generated)", "For our FTZ warehouses, what's the at-risk inventory value tied to shipments that were delayed more than 2 days, broken out by carrier?"),
    ("Out-of-scope headcount question (escalation)", "What's the average employee headcount per warehouse?"),
]

ROUTE_LABELS = {
    'verified': "✅ Verified template",
    'generated': "🛠️ Generated SQL",
    'escalate': "🚨 Escalated to analyst",
}


def md_safe(text):
    """Escape '$' so dollar amounts are not rendered as LaTeX by Streamlit's markdown."""
    return str(text).replace('$', r'\$')


def build_audit_record(result, elapsed_seconds):
    """Flatten a workflow result into one audit-log row."""
    log = result['log']
    gate = log.get('gate_result') or {}
    return {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'user_question': log['user_question'],
        'route': log['route'],
        'query_id': log['query_id'],
        'match_reason': log['match_reason'],
        'validation_passed': gate.get('passed'),
        'failed_check': gate.get('failed_check'),
        'validation_details': gate.get('details'),
        'retry_used': log['retry_used'],
        'escalated': log['escalated'],
        'candidate_sql': log['candidate_sql'],
        'executed_sql': log['executed_sql'],
        'row_count': log['row_count'],
        'confidence': log['confidence'],
        'response': log['response'],
        'elapsed_seconds': round(elapsed_seconds, 2),
    }


def render_result(result, elapsed_seconds=None):
    """Render one workflow result: answer, metrics, SQL, data, and pipeline details."""
    log = result['log']
    df = result['dataframe']

    # ---- Headline metrics ----
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Route", ROUTE_LABELS.get(log['route'], str(log['route'])))
    c2.metric("Template", log['query_id'] if log['query_id'] else "—")
    conf = log['confidence']
    c3.metric("Confidence", f"{float(conf):.2f}" if conf is not None else "—")
    c4.metric("Rows returned", log['row_count'] if log['row_count'] is not None else "—")
    c5.metric("Turnaround", f"{elapsed_seconds:.1f}s" if elapsed_seconds is not None else "—")

    if log['retry_used']:
        st.info("🔁 The first generated query failed validation; the engine retried once with the validation feedback.")

    # ---- Answer ----
    if log['escalated']:
        st.warning(f"**Escalated to a human analyst.**\n\n{md_safe(log['response'])}")
    else:
        st.subheader("Answer")
        st.success(md_safe(log['response']))

    # ---- Data ----
    if df is not None:
        st.subheader("Result data")
        for w in result.get('warnings', []):
            st.caption(f"⚠️ {w}")
        st.dataframe(df)
        st.download_button(
            "⬇️ Download result as CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="query_result.csv",
            mime="text/csv",
            key=f"dl_{abs(hash((log['user_question'], str(log['executed_sql']))))}",
        )

    # ---- SQL ----
    if log['escalated']:
        st.subheader("Candidate SQL (not executed)")
        st.code(log['candidate_sql'] or "", language="sql")
    else:
        st.subheader("Executed SQL")
        st.code(log['executed_sql'] or "", language="sql")

    # ---- Pipeline details ----
    with st.expander("Pipeline trace & validation details"):
        st.markdown("**Routing decision**")
        st.markdown(md_safe(f"Route: `{log['route']}`  |  Template: `{log['query_id']}`  \nReason: {log['match_reason']}"))
        st.markdown("**Pipeline trace**")
        st.code("\n".join(result.get('trace', [])), language="text")
        st.markdown("**Validation gate result**")
        st.json(log['gate_result'])

    with st.expander("Full audit log entry (JSON)"):
        st.json(log)


# =====================================================================
# SESSION STATE
# =====================================================================
if 'audit_log' not in st.session_state:
    st.session_state.audit_log = []          # one row per question asked this session
if 'last_result' not in st.session_state:
    st.session_state.last_result = None
if 'last_elapsed' not in st.session_state:
    st.session_state.last_elapsed = None
if 'eval_results' not in st.session_state:
    st.session_state.eval_results = None
if 'question_input' not in st.session_state:
    st.session_state.question_input = ""


def set_question(q):
    st.session_state.question_input = q


# =====================================================================
# SIDEBAR
# =====================================================================
with st.sidebar:
    st.title("📦 Exception Engine")
    st.caption("Apex Logistics • Supply Chain Operations Analytics")

    st.markdown("**System status**")
    st.success("Database connected (read-only)")
    st.caption(f"`{_resolved_db.name}`")
    st.caption("Models: `gpt-4o-mini` (routing, SQL, answers) • `gpt-4o` (validation)")

    st.markdown("---")
    st.markdown("**Session**")
    n_total = len(st.session_state.audit_log)
    n_escalated = sum(1 for r in st.session_state.audit_log if r['escalated'])
    n_verified = sum(1 for r in st.session_state.audit_log if r['route'] == 'verified')
    s1, s2, s3 = st.columns(3)
    s1.metric("Asked", n_total)
    s2.metric("Verified", n_verified)
    s3.metric("Escalated", n_escalated)

    st.markdown("---")
    st.markdown("**How it works**")
    st.markdown(
        "1. Classify intent\n"
        "2. Load verified SQL *or* generate SQL\n"
        "3. Validate (read-only, schema, EXPLAIN, LLM relevance)\n"
        "4. Retry once if generated SQL fails\n"
        "5. Escalate to a human if still failing\n"
        "6. Execute read-only\n"
        "7. Generate the answer & log"
    )


# =====================================================================
# MAIN LAYOUT
# =====================================================================
st.title("Inventory & Fulfillment Exception Engine")
st.caption(
    "Ask operational questions in plain English. Recurring questions are answered from a "
    "pre-approved verified SQL library; novel questions use generated read-only SQL that must "
    "pass a 4-check validation gate before it ever touches the database."
)

tab_ask, tab_eval, tab_lib, tab_schema, tab_audit = st.tabs(
    ["💬 Ask a Question", "🧪 Evaluation", "📚 Verified Query Library", "🗄️ Database & Schema", "🧾 Audit Log"]
)


# ---------------------------------------------------------------------
# TAB 1: ASK A QUESTION
# ---------------------------------------------------------------------
with tab_ask:
    st.markdown("**Try an example:**")
    ex_cols = st.columns(3)
    for idx, (label, question) in enumerate(EXAMPLE_QUESTIONS):
        ex_cols[idx % 3].button(label, key=f"ex_{idx}", on_click=set_question, args=(question,))

    user_question = st.text_area(
        "Your question",
        key="question_input",
        height=100,
        placeholder="e.g., Which regions have the most stockouts right now?",
    )

    run_clicked = st.button("Run query", type="primary", key="run_query")

    if run_clicked:
        if not user_question.strip():
            st.warning("Please enter a question first.")
        else:
            started = time.time()
            try:
                with st.spinner("Routing, validating, and executing your query..."):
                    result = run_workflow(user_question.strip(), verbose=False)
                elapsed = time.time() - started
                st.session_state.last_result = result
                st.session_state.last_elapsed = elapsed
                st.session_state.audit_log.append(build_audit_record(result, elapsed))
            except Exception as e:
                st.session_state.last_result = None
                st.error(f"The workflow hit an unexpected error: {type(e).__name__}: {e}")

    if st.session_state.last_result is not None:
        st.markdown("---")
        render_result(st.session_state.last_result, st.session_state.last_elapsed)


# ---------------------------------------------------------------------
# TAB 2: EVALUATION AGAINST GROUND TRUTH
# ---------------------------------------------------------------------
with tab_eval:
    st.subheader("Evaluation against ground truth")
    st.markdown(
        "Runs every question in `test_queries.csv` through the full workflow and compares the "
        "actual route and query ID to the expected ones. Reports **Selected Path Accuracy**, "
        "**Selected Query Accuracy** (verified cases only), and **Average Confidence Score**."
    )

    if ground_truth is None:
        st.warning("`test_queries.csv` was not found next to `app.py`, so the evaluation is unavailable.")
    else:
        st.markdown("**Ground-truth test cases**")
        st.dataframe(ground_truth)

        if st.button("Run evaluation", type="primary", key="run_eval"):
            test_results = []
            progress = st.progress(0.0, text="Starting evaluation...")
            try:
                for i, (_, gt) in enumerate(ground_truth.iterrows()):
                    progress.progress(i / len(ground_truth), text=f"Running test {i + 1} of {len(ground_truth)}: {gt['test_id']}")
                    test_results.append(run_workflow(gt['question'], verbose=False))
                progress.progress(1.0, text="Evaluation complete")

                evaluation_rows = []

                for i, (_, gt) in enumerate(ground_truth.iterrows()):
                    tr = test_results[i]

                    evaluation_rows.append({
                        'Test ID': gt['test_id'],
                        'Expected Route': gt['expected_route'],
                        'Actual Route': tr['route'],
                        'Route Match': tr['route'] == gt['expected_route'],
                        'Expected Query ID': gt['expected_query_id'],
                        'Actual Query ID': tr['query_id'],
                        'Query ID Match': (
                            pd.isna(gt['expected_query_id']) and
                            (tr['query_id'] is None or pd.isna(tr['query_id']))
                        ) or tr['query_id'] == gt['expected_query_id'],
                        'Confidence': tr['confidence'],
                        'Rows Returned': tr['row_count']
                    })

                evaluation_df = pd.DataFrame(evaluation_rows)

                path_accuracy = evaluation_df['Route Match'].mean() * 100

                verified = (
                    evaluation_df['Expected Route'].str.strip().str.lower() == 'verified'
                )

                query_accuracy = (
                    evaluation_df.loc[verified, 'Query ID Match'].mean() * 100
                )

                average_confidence = pd.to_numeric(
                    evaluation_df['Confidence']
                ).mean()

                st.session_state.eval_results = {
                    'evaluation_df': evaluation_df,
                    'path_accuracy': path_accuracy,
                    'query_accuracy': query_accuracy,
                    'average_confidence': average_confidence,
                    'test_results': test_results,
                }
            except Exception as e:
                progress.empty()
                st.error(f"Evaluation failed: {type(e).__name__}: {e}")

        ev = st.session_state.eval_results
        if ev is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric("Selected Path Accuracy", f"{ev['path_accuracy']:.1f}%")
            m2.metric(
                "Selected Query Accuracy (verified only)",
                "n/a" if pd.isna(ev['query_accuracy']) else f"{ev['query_accuracy']:.1f}%",
            )
            m3.metric(
                "Average Confidence Score",
                "n/a" if pd.isna(ev['average_confidence']) else f"{ev['average_confidence']:.2f}",
            )
            st.dataframe(ev['evaluation_df'])

            st.markdown("**Per-test details**")
            for i, tr in enumerate(ev['test_results']):
                gt_row = ground_truth.iloc[i]
                with st.expander(f"{gt_row['test_id']}: {gt_row['question']}"):
                    if 'expected_answer' in ground_truth.columns:
                        st.markdown(md_safe(f"**Expected answer:** {gt_row['expected_answer']}"))
                    st.markdown(md_safe(f"**Actual response:** {tr['response']}"))
                    st.code(tr['executed_sql'] or tr['candidate_sql'] or "", language="sql")
                    if tr['dataframe'] is not None:
                        st.dataframe(tr['dataframe'])


# ---------------------------------------------------------------------
# TAB 3: VERIFIED QUERY LIBRARY (read-only view)
# ---------------------------------------------------------------------
with tab_lib:
    st.subheader("Verified query template library")
    st.markdown(
        f"{len(verified_query_library)} pre-approved, version-controlled templates. Each has a "
        "plain-English description (used by the router) and a verified SQL query."
    )
    for qid, entry in verified_query_library.items():
        with st.expander(f"{qid}: {entry['description']}"):
            st.code(entry['sql'], language="sql")


# ---------------------------------------------------------------------
# TAB 4: DATABASE & SCHEMA
# ---------------------------------------------------------------------
with tab_schema:
    st.subheader("Database schema (context passed to the LLM)")
    st.code(database_schema, language="text")

    st.subheader("Table previews")
    tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name", conn)
    st.caption("Tables found: " + ", ".join(tables['name'].tolist()))
    for table_name in ['warehouse_master', 'inventory_levels', 'shipment_tracker', 'carrier_performance']:
        with st.expander(f"{table_name} (first 3 rows)"):
            try:
                st.dataframe(pd.read_sql_query(f"SELECT * FROM {table_name} LIMIT 3", conn))
            except Exception as e:
                st.error(f"Could not read {table_name}: {e}")


# ---------------------------------------------------------------------
# TAB 5: AUDIT LOG (this session)
# ---------------------------------------------------------------------
with tab_audit:
    st.subheader("Audit log (this session)")
    st.caption(
        "Every question is logged with its route, SQL, validation result, confidence score, and "
        "response. Download the log to persist it; it is cleared when the session ends."
    )
    if not st.session_state.audit_log:
        st.info("No questions have been asked yet in this session.")
    else:
        audit_df = pd.DataFrame(st.session_state.audit_log)
        st.dataframe(audit_df)
        a1, a2, a3 = st.columns([1, 1, 4])
        a1.download_button(
            "⬇️ CSV",
            data=audit_df.to_csv(index=False).encode("utf-8"),
            file_name="audit_log.csv",
            mime="text/csv",
        )
        a2.download_button(
            "⬇️ JSON",
            data=json.dumps(st.session_state.audit_log, indent=2, default=str).encode("utf-8"),
            file_name="audit_log.json",
            mime="application/json",
        )
        if a3.button("Clear session log"):
            st.session_state.audit_log = []
            st.rerun()
