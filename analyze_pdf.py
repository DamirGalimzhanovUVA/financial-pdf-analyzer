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

ALLOWED_REGEX_FLAGS = {
    "ASCII",
    "DOTALL",
    "IGNORECASE",
    "MULTILINE",
    "VERBOSE",
}


class InvalidRegexRuleError(RuntimeError):
    """The model response does not contain a safe, valid extraction rule."""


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
        default=4800,
        help="Maximum tokens for each regex-generation response (default: 2400)",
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

Return only one JSON object with exactly these fields:
- pattern: a regex string using a required named group (?P<transaction_value>...).
- flags: an array containing only MULTILINE, IGNORECASE, DOTALL, VERBOSE, or ASCII.
- transaction_value_group: exactly "transaction_value".
- explanation: explain how the pattern distinguishes transaction value from balance,
  totals, headers, and other monetary values.
- must_match: at least two exact, verbatim transaction substrings copied from the
  supplied layout text. Each must be matched and capture the correct value.
- must_not_match: exact, verbatim non-transaction substrings copied from the supplied
  layout text, such as headers, totals, or balance summaries.

Requirements:
- Preserve the captured value exactly as printed.
- Match complete transaction records, including wrapped records when necessary.
- Anchor the rule strongly enough to avoid summaries and prose.
- Do not assume that the left edge of right-aligned amounts is constant.
- Prefer whitespace-column structure and stable labels visible in the samples.
- Do not use recursive patterns, backtracking control verbs, or nested unbounded
  quantifiers. Keep the expression auditable and reasonably short.
- Do not invent examples: every must_match and must_not_match string must occur
  verbatim in the supplied pdftotext output.
"""
    if extra_prompt:
        prompt += f"\nAdditional statement-specific instructions:\n{extra_prompt}\n"
    return prompt


def build_sample_message(
    page_texts: list[str], sample_pages: list[int], image_paths: dict[int, Path], prompt: str
) -> dict:
    content = [{"type": "text", "text": regex_generation_prompt(prompt)}]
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
) -> str:
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.0,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            reasoning_effort="none",
        )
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
    return choice.message.content


def strip_json_fence(content: str) -> str:
    candidate = content.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        candidate = "\n".join(lines).strip()
    return candidate


def parse_regex_rule(content: str) -> dict:
    try:
        result = json.loads(strip_json_fence(content))
    except json.JSONDecodeError as error:
        raise InvalidRegexRuleError(
            f"Invalid JSON at line {error.lineno}, column {error.colno}: {error.msg}"
        ) from error

    required_types = {
        "pattern": str,
        "flags": list,
        "transaction_value_group": str,
        "explanation": str,
        "must_match": list,
        "must_not_match": list,
    }
    if not isinstance(result, dict):
        raise InvalidRegexRuleError("Response must be a JSON object")
    for field, field_type in required_types.items():
        if field not in result:
            raise InvalidRegexRuleError(f"Response is missing required field {field!r}")
        if not isinstance(result[field], field_type):
            raise InvalidRegexRuleError(
                f"Field {field!r} must be {field_type.__name__}"
            )
    if set(result) != set(required_types):
        raise InvalidRegexRuleError("Response contains unexpected fields")
    if result["transaction_value_group"] != "transaction_value":
        raise InvalidRegexRuleError(
            "transaction_value_group must be exactly 'transaction_value'"
        )
    if not result["pattern"] or len(result["pattern"]) > 10_000:
        raise InvalidRegexRuleError("Regex pattern is empty or unreasonably long")
    if not result["must_match"]:
        raise InvalidRegexRuleError("must_match must contain at least one example")
    for field in ("flags", "must_match", "must_not_match"):
        if not all(isinstance(item, str) for item in result[field]):
            raise InvalidRegexRuleError(f"Every {field} item must be a string")
    unknown_flags = set(result["flags"]) - ALLOWED_REGEX_FLAGS
    if unknown_flags:
        raise InvalidRegexRuleError(
            f"Unsupported regex flags: {', '.join(sorted(unknown_flags))}"
        )
    return result


def load_regex_module():
    try:
        import regex
    except ImportError as error:
        raise RuntimeError(
            "Safe regex execution requires the regex package "
            "(`python3 -m pip install -r requirements.txt`)."
        ) from error
    return regex


def compile_rule(rule: dict):
    regex = load_regex_module()
    flags = regex.VERSION1
    for flag in rule["flags"]:
        flags |= getattr(regex, flag)
    try:
        compiled = regex.compile(rule["pattern"], flags)
    except regex.error as error:
        raise InvalidRegexRuleError(f"Regex does not compile: {error}") from error
    if "transaction_value" not in compiled.groupindex:
        raise InvalidRegexRuleError(
            "Regex has no named (?P<transaction_value>...) capture group"
        )
    return compiled


def validate_rule(
    rule: dict, compiled, sample_texts: list[str], timeout: float
) -> None:
    combined_sample = "\n\n".join(sample_texts)
    for index, example in enumerate(rule["must_match"], start=1):
        if example not in combined_sample:
            raise InvalidRegexRuleError(
                f"must_match example {index} was not copied verbatim from sample text"
            )
        try:
            match = compiled.search(example, timeout=timeout)
        except TimeoutError as error:
            raise InvalidRegexRuleError(
                f"Regex timed out on must_match example {index}"
            ) from error
        if match is None or not match.group("transaction_value"):
            raise InvalidRegexRuleError(
                f"Regex failed must_match example {index}: {example!r}"
            )
    for index, example in enumerate(rule["must_not_match"], start=1):
        if example not in combined_sample:
            raise InvalidRegexRuleError(
                f"must_not_match example {index} was not copied verbatim from sample text"
            )
        try:
            match = compiled.search(example, timeout=timeout)
        except TimeoutError as error:
            raise InvalidRegexRuleError(
                f"Regex timed out on must_not_match example {index}"
            ) from error
        if match is not None:
            raise InvalidRegexRuleError(
                f"Regex incorrectly matched must_not_match example {index}: {example!r}"
            )

    sample_match_count = 0
    for sample_text in sample_texts:
        try:
            sample_match_count += sum(
                1 for _ in compiled.finditer(sample_text, timeout=timeout)
            )
        except TimeoutError as error:
            raise InvalidRegexRuleError("Regex timed out on a complete sample page") from error
    if sample_match_count == 0:
        raise InvalidRegexRuleError("Regex found no transactions on the sample pages")


def generate_regex_rule(
    client: openai.OpenAI,
    model: str,
    original_message: dict,
    sample_texts: list[str],
    max_tokens: int,
    retries: int,
    timeout: float,
) -> tuple[dict, str, list[dict[str, str]]]:
    messages = [original_message]
    failures = []
    for attempt in range(retries + 1):
        model_response = request_model(client, model, messages, max_tokens)
        try:
            rule = parse_regex_rule(model_response)
            compiled = compile_rule(rule)
            validate_rule(rule, compiled, sample_texts, timeout)
            return rule, model_response, failures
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
                f"Invalid regex rule; requesting correction ({attempt + 1}/{retries}): "
                f"{validation_error}",
                file=sys.stderr,
            )
            messages = [
                original_message,
                {"role": "assistant", "content": model_response},
                {
                    "role": "user",
                    "content": (
                        "The proposed rule failed deterministic validation with this "
                        f"error:\n{validation_error}\n\nCorrect the rule. Return only "
                        "the required JSON object, use exact examples from the supplied "
                        "layout text, and keep the transaction_value capture exact."
                    ),
                },
            ]
    raise RuntimeError("Regex generation ended unexpectedly")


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
    rule: dict,
    model_response: str,
    retry_count: int,
) -> None:
    rows = [
        ["source_pdf", str(pdf)],
        ["sample_pages", ",".join(str(page) for page in sample_pages)],
        ["pattern", rule["pattern"]],
        ["flags", json.dumps(rule["flags"])],
        ["transaction_value_group", rule["transaction_value_group"]],
        ["explanation", rule["explanation"]],
        ["must_match", json.dumps(rule["must_match"], ensure_ascii=False)],
        ["must_not_match", json.dumps(rule["must_not_match"], ensure_ascii=False)],
        ["validation_retry_count", retry_count],
        ["raw_model_response", model_response],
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
            n_ctx=8192*2
        )
        original_message = build_sample_message(
            page_texts, sample_pages, image_paths, args.prompt
        )
        sample_texts = [page_texts[page - 1] for page in sample_pages]
        print(
            f"Asking {args.model} to generate a regex from pages "
            f"{','.join(str(page) for page in sample_pages)}...",
            file=sys.stderr,
        )
        rule, model_response, failures = generate_regex_rule(
            client,
            args.model,
            original_message,
            sample_texts,
            args.max_tokens,
            args.rule_retries,
            args.regex_timeout,
        )
    finally:
        if temporary_directory is not None:
            temporary_directory.cleanup()

    compiled = compile_rule(rule)
    workbook = create_workbook()
    transactions_sheet = workbook["Transactions"]
    verification_sheet = workbook["Verification"]
    candidates_sheet = workbook["Unmatched Candidates"]
    rule_sheet = workbook["Regex Rule"]
    retries_sheet = workbook["Regex Retries"]
    pages_sheet = workbook["Page Text"]

    populate_rule_sheet(
        rule_sheet, pdf, sample_pages, rule, model_response, len(failures)
    )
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
