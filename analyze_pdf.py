#!/usr/bin/env python3
"""Extract bank-statement payments with a local llama.cpp vision server."""

import argparse
import base64
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import openai


PAYMENT_COLUMNS = [
    "source_page",
    "transaction_date",
    "posting_date",
    "value_date",
    "description",
    "reference",
    "debit",
    "credit",
    "amount",
    "balance",
    "currency",
    "other_fields_json",
]


class InvalidPaymentJsonError(RuntimeError):
    """The model response is not valid payment JSON."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render each bank-statement page, extract its embedded text, send both "
            "to a llama.cpp vision endpoint, and write payments to Excel."
        )
    )
    parser.add_argument("pdf", type=Path, help="PDF file to analyze")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080/v1",
        help="llama.cpp OpenAI-compatible API base URL",
    )
    parser.add_argument(
        "--model",
        default="Qwen2.5-VL-7B-Instruct",
        help="Model name included in the API request",
    )
    parser.add_argument(
        "--prompt",
        default=(
            "Extract every individual payment or transaction row from the bank "
            "statement tables on this page. Use the image to understand column "
            "boundaries and use the extracted text as supporting evidence. Include "
            "continued tables, but exclude headers, opening/closing balance summary "
            "lines, subtotals, and non-transaction prose. Preserve all dates, monetary "
            "values, signs, punctuation, and wording exactly as printed; do not "
            "calculate or reformat values. Return only a JSON object with a payments "
            "array. Every payment must contain these string fields: transaction_date, "
            "posting_date, value_date, description, reference, debit, credit, amount, "
            "balance, currency, and other_fields_json. Use an empty string when a "
            "field is absent. Put any useful statement columns that do not match the "
            "named fields into other_fields_json as a JSON object encoded as a string."
        ),
        help="Instruction sent for every page",
    )
    parser.add_argument("--dpi", type=int, default=160, help="Page render DPI")
    parser.add_argument(
        "--max-tokens", type=int, default=2048, help="Maximum output tokens per page"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output Excel path (default: <pdf-name>.payments.xlsx)",
    )
    parser.add_argument(
        "--keep-pages",
        type=Path,
        help="Optional directory in which rendered page PNGs are retained",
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
        return result.stdout.strip()

    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise RuntimeError(
            "Text extraction requires either the pdftotext command or the pypdf "
            "package (`python3 -m pip install pypdf`)."
        ) from error

    reader = PdfReader(str(pdf))
    return (reader.pages[page - 1].extract_text(extraction_mode="layout") or "").strip()


def encode_image(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def analyze_page(
    client: openai.OpenAI,
    model: str,
    prompt: str,
    page: int,
    total_pages: int,
    extracted_text: str,
    image_path: Path,
    max_tokens: int,
) -> tuple[str, list[dict[str, str]], list[dict[str, str]]]:
    text = extracted_text if extracted_text else "[No embedded text was extracted.]"
    original_message = {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": (
                    f"{prompt}\n\nPDF page: {page} of {total_pages}\n\n"
                    f"Extracted text for this exact page:\n---\n{text}\n---"
                ),
            },
            {
                "type": "image_url",
                "image_url": {"url": encode_image(image_path)},
            },
        ],
    }
    failed_responses = []
    messages = [original_message]

    while True:
        model_response = request_model(client, model, messages, max_tokens)
        try:
            payments = parse_payments(model_response)
            return model_response, payments, failed_responses
        except InvalidPaymentJsonError as error:
            retry_number = len(failed_responses) + 1
            validation_error = str(error)
            failed_responses.append(
                {
                    "retry": str(retry_number),
                    "validation_error": validation_error,
                    "model_response": model_response,
                }
            )
            print(
                f"Page {page}: invalid payment JSON; retrying "
                f"(retry {retry_number}): {validation_error}",
                file=sys.stderr,
            )
            messages = [
                original_message,
                {"role": "assistant", "content": model_response},
                {
                    "role": "user",
                    "content": (
                        "The JSON response above failed validation with this error: "
                        f"{validation_error}\n\nCorrect that exact response and return "
                        "only one valid JSON object with a payments array. Every "
                        "payment must contain every requested field as a string."
                    ),
                },
            ]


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
            temperature=0.1,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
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

    if not response.choices or response.choices[0].message.content is None:
        raise RuntimeError(
            f"Unexpected llama.cpp response: {response.model_dump_json()}"
        )
    return response.choices[0].message.content


def parse_payments(content: str) -> list[dict[str, str]]:
    candidate = content.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        candidate = "\n".join(lines).strip()

    try:
        result = json.loads(candidate)
    except json.JSONDecodeError as error:
        raise InvalidPaymentJsonError(
            f"Invalid JSON at line {error.lineno}, column {error.colno}: {error.msg}"
        ) from error

    if not isinstance(result, dict) or not isinstance(result.get("payments"), list):
        raise InvalidPaymentJsonError("Top-level object has no payments array")

    payments = []
    for index, payment in enumerate(result["payments"], start=1):
        if not isinstance(payment, dict):
            raise InvalidPaymentJsonError(f"Payment {index} is not a JSON object")
        row = {}
        for column in PAYMENT_COLUMNS[1:]:
            if column not in payment:
                raise InvalidPaymentJsonError(
                    f"Payment {index} is missing required field {column!r}"
                )
            value = payment[column]
            if not isinstance(value, str):
                raise InvalidPaymentJsonError(
                    f"Payment {index} field {column!r} must be a string"
                )
            row[column] = value
        payments.append(row)
    return payments


def create_workbook():
    try:
        from openpyxl import Workbook
    except ImportError as error:
        raise RuntimeError(
            "Excel output requires openpyxl (`python3 -m pip install openpyxl`)."
        ) from error

    workbook = Workbook()
    payments_sheet = workbook.active
    payments_sheet.title = "Payments"
    payments_sheet.append(PAYMENT_COLUMNS)
    payments_sheet.freeze_panes = "A2"
    payments_sheet.auto_filter.ref = f"A1:L1"

    pages_sheet = workbook.create_sheet("Page Audit")
    pages_sheet.append(
        ["source_page", "json_retry_count", "extracted_text", "raw_model_response"]
    )
    pages_sheet.freeze_panes = "A2"

    retries_sheet = workbook.create_sheet("JSON Retries")
    retries_sheet.append(
        ["source_page", "retry", "validation_error", "errored_model_response"]
    )
    retries_sheet.freeze_panes = "A2"

    widths = {
        "A": 13,
        "B": 18,
        "C": 18,
        "D": 18,
        "E": 50,
        "F": 25,
        "G": 15,
        "H": 15,
        "I": 15,
        "J": 15,
        "K": 12,
        "L": 35,
    }
    for column, width in widths.items():
        payments_sheet.column_dimensions[column].width = width
    pages_sheet.column_dimensions["A"].width = 13
    pages_sheet.column_dimensions["B"].width = 18
    pages_sheet.column_dimensions["C"].width = 100
    pages_sheet.column_dimensions["D"].width = 100
    retries_sheet.column_dimensions["A"].width = 13
    retries_sheet.column_dimensions["B"].width = 10
    retries_sheet.column_dimensions["C"].width = 70
    retries_sheet.column_dimensions["D"].width = 100
    return workbook


def append_text_row(sheet, values: list) -> None:
    sheet.append(values)
    row_number = sheet.max_row
    for cell in sheet[row_number]:
        if isinstance(cell.value, str):
            cell.data_type = "s"


def main() -> int:
    args = parse_args()
    pdf = args.pdf.expanduser().resolve()
    if not pdf.is_file():
        print(f"PDF not found: {pdf}", file=sys.stderr)
        return 2
    if args.dpi < 72:
        print("--dpi must be at least 72", file=sys.stderr)
        return 2

    output = args.output or pdf.with_suffix(".payments.xlsx")
    output = output.expanduser().resolve()
    if output.suffix.lower() != ".xlsx":
        print("--output must use the .xlsx extension", file=sys.stderr)
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)
    client = openai.OpenAI(
        base_url=args.base_url,
        api_key="not-needed",
        timeout=600,
    )
    total_pages = page_count(pdf)
    workbook = create_workbook()
    payments_sheet = workbook["Payments"]
    pages_sheet = workbook["Page Audit"]
    retries_sheet = workbook["JSON Retries"]
    payment_count = 0

    if args.keep_pages:
        pages_directory = args.keep_pages.expanduser().resolve()
        pages_directory.mkdir(parents=True, exist_ok=True)
        temporary_directory = None
    else:
        temporary_directory = tempfile.TemporaryDirectory(prefix="pdf-pages-")
        pages_directory = Path(temporary_directory.name)

    try:
        for page in range(1, total_pages + 1):
            print(f"Processing page {page}/{total_pages}...", file=sys.stderr)
            image_path = pages_directory / f"page-{page:04d}.png"
            render_page(pdf, page, image_path, args.dpi)
            extracted_text = extract_page_text(pdf, page)
            model_response, payments, failed_responses = analyze_page(
                client,
                args.model,
                args.prompt,
                page,
                total_pages,
                extracted_text,
                image_path,
                args.max_tokens,
            )
            for payment in payments:
                values = [page] + [payment[column] for column in PAYMENT_COLUMNS[1:]]
                append_text_row(payments_sheet, values)
                payment_count += 1
            append_text_row(
                pages_sheet,
                [page, len(failed_responses), extracted_text, model_response],
            )
            for failed_response in failed_responses:
                append_text_row(
                    retries_sheet,
                    [
                        page,
                        failed_response["retry"],
                        failed_response["validation_error"],
                        failed_response["model_response"],
                    ],
                )
            workbook.save(output)
    finally:
        if temporary_directory is not None:
            temporary_directory.cleanup()

    print(
        f"Wrote {payment_count} payments from {total_pages} pages to {output}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1)
