#!/usr/bin/env python3
"""Generate, verify, and apply a bank-statement transaction regex."""

import argparse
import base64
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import openai


TRANSACTION_COLUMNS = [
    "source_page",
    "source_line",
    "transaction_value",
    "raw_match",
    "captured_groups_json",
]

class InvalidRegexRuleError(RuntimeError):
    """A generated regex or its independent validation data is invalid."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Use sample statement pages to generate a verified regex, apply it to "
            "pdftotext -layout output, and write transaction values to Excel."
        )
    )
    parser.add_argument("pdf", type=Path, help="Bank-statement PDF to analyze")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080/v1",
        help="llama.cpp OpenAI-compatible API base URL",
    )
    parser.add_argument(
        "--model",
        default="Qwen2.5-VL-3B-Instruct",
        help="Model name included in the API request",
    )
    parser.add_argument(
        "--sample-pages",
        default="1,2",
        help="Comma-separated transaction pages shown to the VLM (default: 1,2)",
    )
    parser.add_argument(
        "--prompt",
        default="",
        help="Optional statement-specific instructions added to regex generation",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=110,
        help="DPI used only for the sample-page images (default: 110)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=9600,
        help="Maximum tokens for each model response (default: 9600)",
    )
    parser.add_argument(
        "--rule-retries",
        type=int,
        default=3,
        help="Maximum correction attempts for an invalid regex rule",
    )
    parser.add_argument(
        "--regex-timeout",
        type=float,
        default=0.5,
        help="Maximum seconds for one regex operation",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output Excel path (default: <pdf-name>.transactions.xlsx)",
    )
    parser.add_argument(
        "--keep-pages",
        type=Path,
        help="Optional directory in which sample-page PNGs are retained",
    )
    return parser.parse_args()


def require_command(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"Required command not found: {name}")
    return path


def page_count(pdf: Path) -> int:
    pdfinfo = require_command("pdfinfo")
    result = subprocess.run(
        [pdfinfo, str(pdf)], capture_output=True, text=True, check=True
    )
    for line in result.stdout.splitlines():
        if line.startswith("Pages:"):
            return int(line.split(":", 1)[1].strip())
    raise RuntimeError("Could not determine PDF page count from pdfinfo")


def parse_sample_pages(value: str, total_pages: int) -> list[int]:
    pages = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            page = int(item)
        except ValueError as error:
            raise RuntimeError(f"Invalid page number in --sample-pages: {item!r}") from error
        if page < 1 or page > total_pages:
            raise RuntimeError(
                f"Sample page {page} is outside this PDF's 1-{total_pages} page range"
            )
        if page not in pages:
            pages.append(page)
    if not pages:
        raise RuntimeError("--sample-pages must contain at least one page number")
    return pages


def render_page(pdf: Path, page: int, output: Path, dpi: int) -> None:
    pdftoppm = require_command("pdftoppm")
    output_prefix = output.with_suffix("")
    subprocess.run(
        [
            pdftoppm,
            "-f",
            str(page),
            "-l",
            str(page),
            "-singlefile",
            "-png",
            "-r",
            str(dpi),
            str(pdf),
            str(output_prefix),
        ],
        check=True,
    )


def extract_page_text(pdf: Path, page: int) -> str:
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        result = subprocess.run(
            [
                pdftotext,
                "-f",
                str(page),
                "-l",
                str(page),
                "-layout",
                "-enc",
                "UTF-8",
                str(pdf),
                "-",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.rstrip("\r\n\f")

    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise RuntimeError(
            "Text extraction requires either the pdftotext command or the pypdf "
            "package (`python3 -m pip install pypdf`)."
        ) from error

    reader = PdfReader(str(pdf))
    text = reader.pages[page - 1].extract_text(extraction_mode="layout") or ""
    return text.rstrip("\r\n\f")


def extract_all_page_texts(pdf: Path, total_pages: int) -> list[str]:
    texts = []
    for page in range(1, total_pages + 1):
        print(f"Extracting layout text from page {page}/{total_pages}...", file=sys.stderr)
        texts.append(extract_page_text(pdf, page))
    return texts


def encode_image(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def regex_generation_prompt(extra_prompt: str) -> str:
    prompt = """Analyze the supplied bank-statement sample pages and their exact
pdftotext -layout output. Generate one extraction regex for this document format.

The regex will be applied to each complete page of the unmodified layout text using
Python's third-party `regex` module. Horizontal spaces are meaningful. The goal is to
capture every real transaction's transaction value, not its running balance. Debit
and credit may occupy separate columns, and either one may be blank.

Return only the regex pattern itself. Do not return JSON, a Markdown fence, an
explanation, flags, examples, or surrounding quotes. The pattern must use the named
group (?P<transaction_value>...). MULTILINE mode is applied automatically. If other
behavior is needed, express it with inline regex flags such as (?i:...) or (?s:...).

Requirements:
- Preserve the captured value exactly as printed.
- Match complete transaction records, including wrapped records when necessary.
- Anchor the rule strongly enough to avoid summaries and prose.
- Do not assume that the left edge of right-aligned amounts is constant.
- Prefer whitespace-column structure and stable labels visible in the samples.
- Do not use recursive patterns, backtracking control verbs, or nested unbounded
  quantifiers. Keep the expression auditable and reasonably short.
"""
    if extra_prompt:
        prompt += f"\nAdditional statement-specific instructions:\n{extra_prompt}\n"
    return prompt


def validation_examples_prompt() -> str:
    return """Independently identify 3 to 5 real transactions from the supplied bank-
statement sample pages. These examples will be used as ground truth to test a regex
created in a separate step.

Return only one JSON object with an `examples` array. Every item must contain exactly:
- page: the supplied PDF page number as an integer.
- text: an exact, verbatim transaction record copied from that page's pdftotext layout
  output, including enough row context to distinguish the transaction value from the
  running balance. Preserve spaces and newlines exactly.
- transaction_value: the exact debit or credit transaction value printed in that
  record, not the balance.

Choose representative examples rather than every transaction. Include both debit and
credit examples when both occur. Do not invent, shorten, reformat, or correct text.
"""


def build_sample_message(
    page_texts: list[str],
    sample_pages: list[int],
    image_paths: dict[int, Path],
    instruction: str,
) -> dict:
    content = [{"type": "text", "text": instruction}]
    for page in sample_pages:
        text = page_texts[page - 1]
        content.append(
            {
                "type": "text",
                "text": (
                    f"\nBEGIN EXACT PDFTOTEXT LAYOUT PAGE {page}\n"
                    f"{text}\nEND EXACT PDFTOTEXT LAYOUT PAGE {page}\n"
                ),
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": encode_image(image_paths[page])},
            }
        )
    return {"role": "user", "content": content}


def request_model(
    client: openai.OpenAI,
    model: str,
    messages: list[dict],
    max_tokens: int,
    json_response: bool = False,
) -> str:
    try:
        request = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "reasoning_effort": "none",
        }
        if json_response:
            request["response_format"] = {"type": "json_object"}
        response = client.chat.completions.create(**request)
    except openai.APIStatusError as error:
        raise RuntimeError(
            f"llama.cpp returned HTTP {error.status_code}: {error.response.text}"
        ) from error
    except openai.APIConnectionError as error:
        raise RuntimeError(
            f"Could not reach llama.cpp at {client.base_url}: {error}"
        ) from error
    except openai.OpenAIError as error:
        raise RuntimeError(f"llama.cpp request failed: {error}") from error

    if not response.choices:
        raise RuntimeError(
            f"Unexpected llama.cpp response: {response.model_dump_json()}"
        )
    choice = response.choices[0]
    print(f"llama.cpp finish reason: {choice.finish_reason}", file=sys.stderr)
    if choice.message.content is None:
        raise RuntimeError(
            f"Unexpected llama.cpp response: {response.model_dump_json()}"
        )
    print("----- llama.cpp response -----", file=sys.stderr)
    print(choice.message.content, file=sys.stderr)
    print("----- end llama.cpp response -----", file=sys.stderr)
    return choice.message.content


def strip_code_fence(content: str) -> str:
    candidate = content.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        candidate = "\n".join(lines).strip()
    return candidate


def parse_regex_pattern(content: str) -> str:
    pattern = strip_code_fence(content)
    if not pattern:
        raise InvalidRegexRuleError("Regex pattern is empty")
    if len(pattern) > 10_000:
        raise InvalidRegexRuleError("Regex pattern is unreasonably long")
    if pattern.startswith("{") or pattern.startswith("["):
        raise InvalidRegexRuleError(
            "Regex stage returned structured data instead of only the pattern"
        )
    return pattern


def parse_validation_examples(content: str) -> list[dict]:
    try:
        result = json.loads(strip_code_fence(content))
    except json.JSONDecodeError as error:
        raise InvalidRegexRuleError(
            "Invalid validation-example JSON at line "
            f"{error.lineno}, column {error.colno}: {error.msg}"
        ) from error

    if not isinstance(result, dict) or set(result) != {"examples"}:
        raise InvalidRegexRuleError(
            "Validation response must contain only an examples array"
        )
    examples = result["examples"]
    if not isinstance(examples, list) or not 1 <= len(examples) <= 8:
        raise InvalidRegexRuleError(
            "Validation examples must be an array containing 1 to 8 items"
        )
    required_fields = {"page", "text", "transaction_value"}
    for index, example in enumerate(examples, start=1):
        if not isinstance(example, dict) or set(example) != required_fields:
            raise InvalidRegexRuleError(
                f"Validation example {index} must contain exactly page, text, and "
                "transaction_value"
            )
        if not isinstance(example["page"], int):
            raise InvalidRegexRuleError(
                f"Validation example {index} page must be an integer"
            )
        if not isinstance(example["text"], str) or not example["text"]:
            raise InvalidRegexRuleError(
                f"Validation example {index} text must be a non-empty string"
            )
        if (
            not isinstance(example["transaction_value"], str)
            or not example["transaction_value"]
        ):
            raise InvalidRegexRuleError(
                f"Validation example {index} transaction_value must be non-empty"
            )
    return examples


def load_regex_module():
    try:
        import regex
    except ImportError as error:
        raise RuntimeError(
            "Safe regex execution requires the regex package "
            "(`python3 -m pip install -r requirements.txt`)."
        ) from error
    return regex


def compile_pattern(pattern: str):
    regex = load_regex_module()
    try:
        compiled = regex.compile(pattern, regex.VERSION1 | regex.MULTILINE)
    except regex.error as error:
        raise InvalidRegexRuleError(f"Regex does not compile: {error}") from error
    if "transaction_value" not in compiled.groupindex:
        raise InvalidRegexRuleError(
            "Regex has no named (?P<transaction_value>...) capture group"
        )
    return compiled


def validate_example_sources(
    examples: list[dict], sample_page_texts: dict[int, str]
) -> None:
    for index, example in enumerate(examples, start=1):
        page_text = sample_page_texts.get(example["page"])
        if page_text is None:
            raise InvalidRegexRuleError(
                f"Validation example {index} refers to a page that was not supplied"
            )
        if example["text"] not in page_text:
            raise InvalidRegexRuleError(
                f"Validation example {index} was not copied verbatim from page "
                f"{example['page']}"
            )
        if example["transaction_value"] not in example["text"]:
            raise InvalidRegexRuleError(
                f"Validation example {index} value does not occur in its exact text"
            )


def validate_pattern(
    compiled,
    examples: list[dict],
    sample_page_texts: dict[int, str],
    timeout: float,
) -> None:
    matches_by_page = {}
    for page, page_text in sample_page_texts.items():
        try:
            matches_by_page[page] = list(compiled.finditer(page_text, timeout=timeout))
        except TimeoutError as error:
            raise InvalidRegexRuleError(
                f"Regex timed out on complete sample page {page}"
            ) from error
    if not any(matches_by_page.values()):
        raise InvalidRegexRuleError("Regex found no transactions on the sample pages")


    for index, example in enumerate(examples, start=1):
        page_text = sample_page_texts[example["page"]]
        snippet_starts = []
        search_start = 0
        while True:
            snippet_start = page_text.find(example["text"], search_start)
            if snippet_start < 0:
                break
            snippet_starts.append(snippet_start)
            search_start = snippet_start + 1
        captured = False
        for snippet_start in snippet_starts:
            snippet_end = snippet_start + len(example["text"])
            for match in matches_by_page[example["page"]]:
                overlaps = match.start() < snippet_end and match.end() > snippet_start
                if (
                    overlaps
                    and match.group("transaction_value")
                    == example["transaction_value"]
                ):
                    captured = True
                    break
            if captured:
                break
        if not captured:
            raise InvalidRegexRuleError(
                f"Regex did not capture validation value {index} exactly: "
                f"{example['transaction_value']!r} on page {example['page']}"
            )


def collect_validation_examples(
    client: openai.OpenAI,
    model: str,
    original_message: dict,
    sample_page_texts: dict[int, str],
    max_tokens: int,
    retries: int,
) -> tuple[list[dict], str]:
    messages = [original_message]
    for attempt in range(retries + 1):
        model_response = request_model(
            client, model, messages, max_tokens, json_response=True
        )
        try:
            examples = parse_validation_examples(model_response)
            validate_example_sources(examples, sample_page_texts)
            return examples, model_response
        except InvalidRegexRuleError as error:
            if attempt == retries:
                raise RuntimeError(
                    "Could not obtain valid independent examples after "
                    f"{retries + 1} attempts: {error}"
                ) from error
            print(
                "Invalid validation examples; requesting correction "
                f"({attempt + 1}/{retries}): {error}",
                file=sys.stderr,
            )
            messages = [
                original_message,
                {"role": "assistant", "content": model_response},
                {
                    "role": "user",
                    "content": (
                        f"The examples failed source verification:\n{error}\n\n"
                        "Return corrected JSON using only exact text and values from "
                        "the supplied pages."
                    ),
                },
            ]
    raise RuntimeError("Validation-example collection ended unexpectedly")


def generate_validated_pattern(
    client: openai.OpenAI,
    model: str,
    original_message: dict,
    initial_model_response: str,
    examples: list[dict],
    sample_page_texts: dict[int, str],
    max_tokens: int,
    retries: int,
    timeout: float,
) -> tuple[str, object, str, list[dict[str, str]]]:
    failures = []
    model_response = initial_model_response
    for attempt in range(retries + 1):
        try:
            pattern = parse_regex_pattern(model_response)
            compiled = compile_pattern(pattern)
            validate_pattern(compiled, examples, sample_page_texts, timeout)
            return pattern, compiled, model_response, failures
        except InvalidRegexRuleError as error:
            validation_error = str(error)
            failures.append(
                {
                    "attempt": str(attempt + 1),
                    "validation_error": validation_error,
                    "model_response": model_response,
                }
            )
            if attempt == retries:
                raise RuntimeError(
                    f"Could not obtain a valid regex after {retries + 1} attempts: "
                    f"{validation_error}"
                ) from error
            print(
                f"Regex failed independent tests; recreating ({attempt + 1}/{retries}): "
                f"{validation_error}",
                file=sys.stderr,
            )
            messages = [
                original_message,
                {"role": "assistant", "content": model_response},
                {
                    "role": "user",
                    "content": (
                        "The regex failed these independently collected tests:\n"
                        f"{validation_error}\n\nGround-truth examples:\n"
                        f"{json.dumps(examples, ensure_ascii=False)}\n\n"
                        "Create a corrected regex. Return only the pattern itself, "
                        "with no JSON, Markdown, flags, or explanation."
                    ),
                },
            ]
            model_response = request_model(client, model, messages, max_tokens)
    raise RuntimeError("Regex generation ended unexpectedly")


def generate_compilable_pattern(
    client: openai.OpenAI,
    model: str,
    original_message: dict,
    initial_model_response: str,
    max_tokens: int,
    retries: int,
) -> tuple[str, object, str, list[dict[str, str]]]:
    failures = []
    model_response = initial_model_response
    for attempt in range(retries + 1):
        try:
            pattern = parse_regex_pattern(model_response)
            compiled = compile_pattern(pattern)
            return pattern, compiled, model_response, failures
        except InvalidRegexRuleError as error:
            validation_error = str(error)
            failures.append(
                {
                    "attempt": str(attempt + 1),
                    "validation_error": validation_error,
                    "model_response": model_response,
                }
            )
            if attempt == retries:
                raise RuntimeError(
                    "Could not obtain a compilable regex after "
                    f"{retries + 1} attempts: {validation_error}"
                ) from error
            print(
                f"Malformed regex; requesting correction ({attempt + 1}/{retries}): "
                f"{validation_error}",
                file=sys.stderr,
            )
            messages = [
                original_message,
                {"role": "assistant", "content": model_response},
                {
                    "role": "user",
                    "content": (
                        "The regex is malformed and failed to compile with this "
                        f"error:\n{validation_error}\n\nReturn a corrected regex pattern "
                        "only. Do not return JSON, Markdown, flags, examples, or an "
                        "explanation."
                    ),
                },
            ]
            model_response = request_model(client, model, messages, max_tokens)
    raise RuntimeError("Regex compilation retry loop ended unexpectedly")


def line_number_at(text: str, position: int) -> int:
    return text.count("\n", 0, position) + 1


def find_page_transactions(
    compiled, page_text: str, page: int, timeout: float
) -> tuple[list[dict], set[int]]:
    transactions = []
    matched_lines = set()
    try:
        matches = compiled.finditer(page_text, timeout=timeout)
        for match in matches:
            value = match.group("transaction_value")
            if value is None or value == "":
                raise RuntimeError(
                    f"Regex produced an empty transaction_value on page {page}"
                )
            start_line = line_number_at(page_text, match.start())
            end_line = line_number_at(page_text, max(match.start(), match.end() - 1))
            matched_lines.update(range(start_line, end_line + 1))
            captured_groups = {
                name: group_value
                for name, group_value in match.groupdict().items()
                if group_value is not None
            }
            transactions.append(
                {
                    "source_page": page,
                    "source_line": start_line,
                    "transaction_value": value,
                    "raw_match": match.group(0),
                    "captured_groups_json": json.dumps(
                        captured_groups, ensure_ascii=False
                    ),
                }
            )
    except TimeoutError as error:
        raise RuntimeError(f"Regex timed out while processing page {page}") from error
    return transactions, matched_lines


def find_unmatched_candidates(
    page_text: str, page: int, matched_lines: set[int]
) -> list[dict]:
    date_pattern = re.compile(
        r"(?:\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b|"
        r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b|"
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b)",
        re.IGNORECASE,
    )
    amount_pattern = re.compile(
        r"(?:^|\s)[(+-]?(?:\d{1,3}(?:[,. ]\d{3})+|\d+)[,.]\d{2}\)?(?:\s|$)"
    )
    candidates = []
    for line_number, line in enumerate(page_text.splitlines(), start=1):
        if line_number in matched_lines:
            continue
        if date_pattern.search(line) and amount_pattern.search(line):
            candidates.append(
                {
                    "source_page": page,
                    "source_line": line_number,
                    "raw_line": line,
                    "reason": "Contains both a date-like token and an amount-like token",
                }
            )
    return candidates


def regex_explanation_prompt(pattern: str) -> str:
    return f"""Explain this regex itself. Describe its anchors, groups, character
classes, quantifiers, inline flags, transaction-record matching strategy, and exactly
what the named transaction_value group captures. Mention limitations that are directly
visible in the pattern. Do not discuss execution results, match counts, sample values,
or unmatched candidates. Return plain text, not JSON or Markdown code fences.

REGEX PATTERN
{pattern}
"""


def explain_regex(
    client: openai.OpenAI,
    model: str,
    pattern: str,
    max_tokens: int,
) -> str:
    prompt = regex_explanation_prompt(pattern)
    return request_model(
        client,
        model,
        [{"role": "user", "content": prompt}],
        min(max_tokens, 1_200),
    ).strip()


def create_workbook():
    try:
        from openpyxl import Workbook
    except ImportError as error:
        raise RuntimeError(
            "Excel output requires openpyxl (`python3 -m pip install -r requirements.txt`)."
        ) from error

    workbook = Workbook()
    transactions_sheet = workbook.active
    transactions_sheet.title = "Transactions"
    transactions_sheet.append(TRANSACTION_COLUMNS)
    transactions_sheet.freeze_panes = "A2"
    transactions_sheet.auto_filter.ref = "A1:E1"

    verification_sheet = workbook.create_sheet("Verification")
    verification_sheet.append(
        ["source_page", "regex_matches", "unmatched_candidates", "status"]
    )
    verification_sheet.freeze_panes = "A2"

    candidates_sheet = workbook.create_sheet("Unmatched Candidates")
    candidates_sheet.append(["source_page", "source_line", "raw_line", "reason"])
    candidates_sheet.freeze_panes = "A2"

    rule_sheet = workbook.create_sheet("Regex Rule")
    rule_sheet.append(["field", "value"])
    rule_sheet.freeze_panes = "A2"

    retries_sheet = workbook.create_sheet("Regex Retries")
    retries_sheet.append(
        ["attempt", "validation_error", "errored_model_response"]
    )
    retries_sheet.freeze_panes = "A2"

    pages_sheet = workbook.create_sheet("Page Text")
    pages_sheet.append(["source_page", "pdftotext_layout"])
    pages_sheet.freeze_panes = "A2"

    transactions_sheet.column_dimensions["A"].width = 13
    transactions_sheet.column_dimensions["B"].width = 13
    transactions_sheet.column_dimensions["C"].width = 22
    transactions_sheet.column_dimensions["D"].width = 100
    transactions_sheet.column_dimensions["E"].width = 60
    verification_sheet.column_dimensions["A"].width = 13
    verification_sheet.column_dimensions["B"].width = 16
    verification_sheet.column_dimensions["C"].width = 22
    verification_sheet.column_dimensions["D"].width = 14
    candidates_sheet.column_dimensions["A"].width = 13
    candidates_sheet.column_dimensions["B"].width = 13
    candidates_sheet.column_dimensions["C"].width = 100
    candidates_sheet.column_dimensions["D"].width = 60
    rule_sheet.column_dimensions["A"].width = 28
    rule_sheet.column_dimensions["B"].width = 120
    retries_sheet.column_dimensions["A"].width = 12
    retries_sheet.column_dimensions["B"].width = 80
    retries_sheet.column_dimensions["C"].width = 120
    pages_sheet.column_dimensions["A"].width = 13
    pages_sheet.column_dimensions["B"].width = 120
    return workbook


def append_text_row(sheet, values: list) -> None:
    sheet.append(values)
    row_number = sheet.max_row
    for cell in sheet[row_number]:
        if isinstance(cell.value, str):
            cell.data_type = "s"


def populate_rule_sheet(
    sheet,
    pdf: Path,
    sample_pages: list[int],
    pattern: str,
    validation_examples: list[dict],
    explanation: str,
    pattern_response: str,
    validation_response: str,
    retry_count: int,
) -> None:
    rows = [
        ["source_pdf", str(pdf)],
        ["sample_pages", ",".join(str(page) for page in sample_pages)],
        ["pattern", pattern],
        ["automatic_flags", "VERSION1, MULTILINE"],
        ["validation_examples", json.dumps(validation_examples, ensure_ascii=False)],
        ["validation_retry_count", retry_count],
        ["regex_explanation", explanation],
        ["raw_pattern_response", pattern_response],
        ["raw_validation_response", validation_response],
    ]
    for row in rows:
        append_text_row(sheet, row)


def main() -> int:
    args = parse_args()
    pdf = args.pdf.expanduser().resolve()
    if not pdf.is_file():
        print(f"PDF not found: {pdf}", file=sys.stderr)
        return 2
    if args.dpi < 72:
        print("--dpi must be at least 72", file=sys.stderr)
        return 2
    if args.max_tokens < 200:
        print("--max-tokens must be at least 200", file=sys.stderr)
        return 2
    if args.rule_retries < 0:
        print("--rule-retries cannot be negative", file=sys.stderr)
        return 2
    if args.regex_timeout <= 0:
        print("--regex-timeout must be positive", file=sys.stderr)
        return 2

    output = args.output or pdf.with_suffix(".transactions.xlsx")
    output = output.expanduser().resolve()
    if output.suffix.lower() != ".xlsx":
        print("--output must use the .xlsx extension", file=sys.stderr)
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)

    total_pages = page_count(pdf)
    sample_pages = parse_sample_pages(args.sample_pages, total_pages)
    page_texts = extract_all_page_texts(pdf, total_pages)

    if args.keep_pages:
        pages_directory = args.keep_pages.expanduser().resolve()
        pages_directory.mkdir(parents=True, exist_ok=True)
        temporary_directory = None
    else:
        temporary_directory = tempfile.TemporaryDirectory(prefix="pdf-samples-")
        pages_directory = Path(temporary_directory.name)

    try:
        image_paths = {}
        for page in sample_pages:
            print(f"Rendering sample page {page} at {args.dpi} DPI...", file=sys.stderr)
            image_path = pages_directory / f"sample-page-{page:04d}.png"
            render_page(pdf, page, image_path, args.dpi)
            image_paths[page] = image_path

        client = openai.OpenAI(
            base_url=args.base_url,
            api_key="not-needed",
            timeout=600,
        )
        regex_message = build_sample_message(
            page_texts,
            sample_pages,
            image_paths,
            regex_generation_prompt(args.prompt),
        )
        # sample_page_texts = {
        #     page: page_texts[page - 1] for page in sample_pages
        # }
        print(
            f"Stage 1/3: asking {args.model} for only a regex pattern from pages "
            f"{','.join(str(page) for page in sample_pages)}...",
            file=sys.stderr,
        )
        initial_pattern_response = request_model(
            client,
            args.model,
            [regex_message],
            args.max_tokens,
        )
        # Runtime example collection and regex testing are temporarily disabled.
        # validation_message = build_sample_message(
        #     page_texts,
        #     sample_pages,
        #     image_paths,
        #     validation_examples_prompt(),
        # )
        # validation_examples, validation_response = collect_validation_examples(
        #     client,
        #     args.model,
        #     validation_message,
        #     sample_page_texts,
        #     args.max_tokens,
        #     args.rule_retries,
        # )
        # pattern, compiled, pattern_response, failures = generate_validated_pattern(
        #     client,
        #     args.model,
        #     regex_message,
        #     initial_pattern_response,
        #     validation_examples,
        #     sample_page_texts,
        #     args.max_tokens,
        #     args.rule_retries,
        #     args.regex_timeout,
        # )
        pattern, compiled, pattern_response, failures = generate_compilable_pattern(
            client,
            args.model,
            regex_message,
            initial_pattern_response,
            args.max_tokens,
            args.rule_retries,
        )
        validation_examples = []
        validation_response = "Runtime validation stage disabled"
    finally:
        if temporary_directory is not None:
            temporary_directory.cleanup()

    print("Stage 2/3: applying the regex to every page...", file=sys.stderr)
    workbook = create_workbook()
    transactions_sheet = workbook["Transactions"]
    verification_sheet = workbook["Verification"]
    candidates_sheet = workbook["Unmatched Candidates"]
    rule_sheet = workbook["Regex Rule"]
    retries_sheet = workbook["Regex Retries"]
    pages_sheet = workbook["Page Text"]

    for failure in failures:
        append_text_row(
            retries_sheet,
            [
                failure["attempt"],
                failure["validation_error"],
                failure["model_response"],
            ],
        )

    transaction_count = 0
    unmatched_count = 0
    for page, page_text in enumerate(page_texts, start=1):
        transactions, matched_lines = find_page_transactions(
            compiled, page_text, page, args.regex_timeout
        )
        candidates = find_unmatched_candidates(page_text, page, matched_lines)
        for transaction in transactions:
            append_text_row(
                transactions_sheet,
                [transaction[column] for column in TRANSACTION_COLUMNS],
            )
        for candidate in candidates:
            append_text_row(
                candidates_sheet,
                [
                    candidate["source_page"],
                    candidate["source_line"],
                    candidate["raw_line"],
                    candidate["reason"],
                ],
            )
        status = "REVIEW" if candidates else "OK"
        append_text_row(
            verification_sheet,
            [page, len(transactions), len(candidates), status],
        )
        append_text_row(pages_sheet, [page, page_text])
        transaction_count += len(transactions)
        unmatched_count += len(candidates)
    print("Stage 3/3: explaining the regex itself...", file=sys.stderr)
    explanation = explain_regex(
        client,
        args.model,
        pattern,
        args.max_tokens,
    )
    populate_rule_sheet(
        rule_sheet,
        pdf,
        sample_pages,
        pattern,
        validation_examples,
        explanation,
        pattern_response,
        validation_response,
        len(failures),
    )

    workbook.save(output)
    print(
        f"Wrote {transaction_count} transactions to {output}; "
        f"{unmatched_count} transaction-like lines require review.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1)
