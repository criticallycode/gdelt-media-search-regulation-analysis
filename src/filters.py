"""
Shared GDELT keyword filters for nuclear energy and AI.
Used by week1_keywords.py and week2_extract.py to ensure consistency.
"""

# --- NUCLEAR ENERGY FILTERS ---
# Theme-based (from GDELT GKG taxonomy)
NUCLEAR_THEMES_INCLUDE = """
    V2Themes LIKE '%ENV_NUCLEARPOWER%'
    OR V2Themes LIKE '%WB_778_NUCLEAR_ENERGY%'
    OR V2Themes LIKE '%ECON_PRICECHANGE_URANIUM%'
"""

NUCLEAR_THEMES_EXCLUDE = """
    AND V2Themes NOT LIKE '%WMD%'
    AND V2Themes NOT LIKE '%NUCLEAR_WEAPONS%'
    AND V2Themes NOT LIKE '%NUCLEAR_WARHEAD%'
"""

NUCLEAR_WHERE = f"""
    (
      ({NUCLEAR_THEMES_INCLUDE})
      {NUCLEAR_THEMES_EXCLUDE}
    )
"""

NUCLEAR_CASE = f"""
    ({NUCLEAR_THEMES_INCLUDE})
    {NUCLEAR_THEMES_EXCLUDE}
"""

# --- AI FILTERS ---
# Theme-based
AI_THEMES = """
    V2Themes LIKE '%TECH_AUTOMATION%'
    OR V2Themes LIKE '%TECH_BIGDATA%'
    OR V2Themes LIKE '%TECH_SUPERCOMPUTING%'
"""

# Entity/name-based — core concepts
AI_ALLNAMES_CONCEPTS = """
    OR AllNames LIKE '%artificial intelligence%'
    OR AllNames LIKE '%machine learning%'
    OR AllNames LIKE '%deep learning%'
    OR AllNames LIKE '%neural network%'
    OR AllNames LIKE '%neural networks%'
    OR AllNames LIKE '%generative ai%'
    OR AllNames LIKE '%generative artificial intelligence%'
    OR AllNames LIKE '%large language model%'
    OR AllNames LIKE '%large language models%'
    OR AllNames LIKE '%natural language processing%'
    OR AllNames LIKE '%computer vision%'
    OR AllNames LIKE '%autonomous vehicle%'
    OR AllNames LIKE '%autonomous vehicles%'
    OR AllNames LIKE '%self-driving%'
    OR AllNames LIKE '%facial recognition%'
    OR AllNames LIKE '%algorithmic bias%'
    OR AllNames LIKE '%ai regulation%'
    OR AllNames LIKE '%ai safety%'
    OR AllNames LIKE '%ai governance%'
    OR AllNames LIKE '%responsible ai%'
    OR AllNames LIKE '%ai alignment%'
    OR AllNames LIKE '%superintelligence%'
    OR AllNames LIKE '%artificial general intelligence%'
    OR AllNames LIKE '%ai agent%'
    OR AllNames LIKE '%ai agents%'
    OR AllNames LIKE '%ai model%'
    OR AllNames LIKE '%ai models%'
    OR AllNames LIKE '%foundation model%'
    OR AllNames LIKE '%foundation models%'
    OR AllNames LIKE '%ai chatbot%'
    OR AllNames LIKE '%ai chatbots%'
"""

# Entity/name-based — companies & labs
AI_ALLNAMES_COMPANIES = """
    OR AllNames LIKE '%OpenAI%'
    OR AllNames LIKE '%Anthropic%'
    OR AllNames LIKE '%DeepMind%'
    OR AllNames LIKE '%Google AI%'
    OR AllNames LIKE '%Meta AI%'
    OR AllNames LIKE '%Mistral AI%'
    OR AllNames LIKE '%Stability AI%'
    OR AllNames LIKE '%Midjourney%'
    OR AllNames LIKE '%Hugging Face%'
    OR AllNames LIKE '%Cohere%'
    OR AllNames LIKE '%xAI%'
"""

# Entity/name-based — products & models
AI_ALLNAMES_PRODUCTS = """
    OR AllNames LIKE '%ChatGPT%'
    OR AllNames LIKE '%GPT-4%'
    OR AllNames LIKE '%GPT-3%'
    OR AllNames LIKE '%Claude%'
    OR AllNames LIKE '%Gemini%'
    OR AllNames LIKE '%Copilot%'
    OR AllNames LIKE '%DALL-E%'
    OR AllNames LIKE '%Stable Diffusion%'
    OR AllNames LIKE '%LLaMA%'
    OR AllNames LIKE '%Sora%'
"""

AI_WHERE = f"""
    (
      {AI_THEMES}
      {AI_ALLNAMES_CONCEPTS}
      {AI_ALLNAMES_COMPANIES}
      {AI_ALLNAMES_PRODUCTS}
    )
"""

AI_CASE = f"""
    {AI_THEMES}
    {AI_ALLNAMES_CONCEPTS}
    {AI_ALLNAMES_COMPANIES}
    {AI_ALLNAMES_PRODUCTS}
"""

# --- COMBINED WHERE CLAUSE (for extraction) ---
COMBINED_WHERE = f"""
    (
      -- Nuclear energy
      {NUCLEAR_WHERE}
      OR
      -- AI / automation / ML
      {AI_WHERE}
    )
"""

# --- TECHNOLOGY CASE STATEMENT (for classification) ---
TECHNOLOGY_CASE = f"""
    CASE
      WHEN {NUCLEAR_CASE}
        THEN 'nuclear'
      WHEN {AI_CASE}
        THEN 'ai'
      ELSE 'other'
    END
"""
