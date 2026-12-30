"""
STEP 6, PART 2: Guardrails. Safety checks before and after the LLM.

Implementation steps in this file:
    INPUT  STEP 1: Hide personal data in the question
    INPUT  STEP 2: Block questions that are empty, too long or harmful
    OUTPUT STEP 3: Hide personal data in the answer
    OUTPUT STEP 4: Check that the citations are real
    OUTPUT STEP 5: Check that the numbers are in the evidence

Where it fits in the RAG pipeline:
    question -> [INPUT CHECK] -> retrieve -> generate
             -> [OUTPUT CHECK] -> answer

You do not run this file directly. pipeline.py uses it.
"""

import re

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
MAX_QUESTION_LENGTH = 1000

# How to read the patterns below:
#     \d{4}     exactly 4 digits
#     [\s-]?    one space or one "-", or nothing
#     (?<!\d)   there is no digit before
#     (?!\d)    there is no digit after
PERSONAL_DATA_PATTERNS = {
    # 12 digits, the first one is 2-9. Example: 2345 6789 0123
    "AADHAAR": r"(?<!\d)[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?!\d)",
    # 5 letters, 4 digits, 1 letter. Example: ABCDE1234F
    "PAN": r"\b[A-Za-z]{5}\d{4}[A-Za-z]\b",
    # 10 digits, the first one is 6-9. Example: +91 98765 43210
    "PHONE": r"(?<!\d)(?:\+?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)",
}

# Phrases that try to change the rules of our system.
# This is called prompt injection.
INJECTION_PATTERNS = [
    r"(ignore|forget|disregard) .{0,20}(instruction|rule|prompt)",
    r"system prompt",
    r"jailbreak",
    r"developer mode",
    r"you are now",
    r"(show|reveal|print) .{0,20}your .{0,20}(instruction|rule|prompt)",
]


# ---------------------------------------------------------------
# STEP 1 and 3: Hide personal data
# ---------------------------------------------------------------
def hide_personal_data(text):
    """
    Replace personal numbers with a label.

    Returns the safe text and the kinds of data that we found.
    "My Aadhaar is 2345 6789 0123" -> "My Aadhaar is [AADHAAR HIDDEN]"
    """
    found_kinds = []

    for kind, pattern in PERSONAL_DATA_PATTERNS.items():
        safe_text = re.sub(pattern, f"[{kind} HIDDEN]", text)
        if safe_text != text:
            found_kinds.append(kind)
        text = safe_text

    return text, found_kinds


# ---------------------------------------------------------------
# STEP 2: Should we block the question?
# ---------------------------------------------------------------
def find_block_reason(question):
    """Return why we must block the question, or None if it is fine."""
    if question.strip() == "":
        return "The question is empty."

    if len(question) > MAX_QUESTION_LENGTH:
        return f"The question is longer than {MAX_QUESTION_LENGTH} characters."

    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, question.lower()):
            return "The question tries to change the rules of the system."

    return None


# ---------------------------------------------------------------
# The INPUT check: the pipeline calls this first
# ---------------------------------------------------------------
def check_input(question):
    """Check the question before we use it anywhere."""
    safe_question, found_kinds = hide_personal_data(question)

    warnings = []
    for kind in found_kinds:
        warnings.append(f"{kind} number was hidden in your question.")

    return {
        "question": safe_question,
        "block_reason": find_block_reason(question),
        "warnings": warnings,
    }


# ---------------------------------------------------------------
# STEP 4: Check the citations
# ---------------------------------------------------------------
def check_citations(cited_ids, retrieved_ids):
    """Return warnings about missing or invented citations."""
    warnings = []

    if len(cited_ids) == 0:
        warnings.append("The answer has no citation, so check it yourself.")

    for chunk_id in cited_ids:
        if chunk_id not in retrieved_ids:
            warnings.append(f"[{chunk_id}] was cited but never retrieved.")

    return warnings


# ---------------------------------------------------------------
# STEP 5: Check the numbers
# ---------------------------------------------------------------
def find_numbers(text):
    """
    Return all numbers in a text as a list of strings.

    "Rs.70,000 or 50%" -> ["70000", "50"]
    """
    # Remove the text in square brackets: [state_5] is not an amount.
    text = re.sub(r"\[[^\]]*\]", " ", text)

    # Remove list numbers at the start of a line, like "1. ".
    text = re.sub(r"(?m)^\s*\d+[.)]\s", " ", text)

    # Remove the comma inside numbers: 70,000 becomes 70000.
    text = re.sub(r"(?<=\d),(?=\d)", "", text)

    return re.findall(r"\d+(?:\.\d+)?", text)


def check_numbers(answer, evidence, question):
    """
    Return a warning for every number that is not in the evidence.

    A wrong subsidy amount is the most harmful mistake in this project.
    Numbers from the question are allowed, because the answer may
    repeat them ("for your 3 acres").
    """
    allowed_numbers = find_numbers(evidence) + find_numbers(question)

    warnings = []
    for number in find_numbers(answer):
        warning = f"The number {number} is not in the retrieved evidence."
        if number not in allowed_numbers and warning not in warnings:
            warnings.append(warning)

    return warnings


# ---------------------------------------------------------------
# The OUTPUT check: the pipeline calls this last
# ---------------------------------------------------------------
def check_output(answer, cited_ids, retrieved_ids, evidence, question):
    """Check the answer before the user sees it."""
    safe_answer, found_kinds = hide_personal_data(answer)

    warnings = []
    for kind in found_kinds:
        warnings.append(f"{kind} number was hidden in the answer.")

    if len(retrieved_ids) == 0:
        # Without evidence there is nothing to compare with.
        warnings.append("No evidence was found for this question.")
    else:
        warnings.extend(check_citations(cited_ids, retrieved_ids))
        warnings.extend(check_numbers(answer, evidence, question))

    return {"answer": safe_answer, "warnings": warnings}
