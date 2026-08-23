# Financial PDF analyzer

`analyze_pdf.py` uses a local vision-language model to discover and verify a regular
expression for a particular bank-statement format. It then applies that verified rule
locally to every page's exact `pdftotext -layout` output.

This design keeps the VLM responsible for understanding which visible column is
the transaction value, while deterministic regex matching performs the complete
statement extraction.

## Verification

The generated Excel workbook contains:

- `Transactions`: every regex match, its exact transaction value, page, source
  line, complete raw match, and all named capture groups.
- `Verification`: match and review counts for every page.
- `Unmatched Candidates`: unmatched lines containing both a date-like token and
  an amount-like token.
- `Regex Rule`: the generated pattern, raw model response, and an explanation of the
  regex itself.
- `Regex Retries`: invalid rules and the deterministic validation errors returned
  to the model for correction.
- `Page Text`: the exact `pdftotext -layout` input used by the regex.

The model work currently runs in three stages:

1. Generate only the regex pattern, with no JSON wrapper or explanation.
2. Apply the compiled regex locally to every page.
3. Explain the regex itself, including its groups, anchors, and capture behavior.

The independent transaction-example validation stage is temporarily commented out in
`analyze_pdf.py`. The active path checks that the pattern compiles and contains the
named `transaction_value` group, asks the model to correct malformed patterns up to
`--rule-retries` times, then applies a timeout during extraction. `MULTILINE` mode is
always enabled; any additional behavior is expressed inside the pattern with inline
flags.

## Prerequisites

- Python 3.10 or newer
- Poppler commands `pdfinfo`, `pdftoppm`, and preferably `pdftotext`
- A recent llama.cpp build
- Python packages from `requirements.txt`

On macOS:

```bash
brew install poppler
python3 -m pip install -r requirements.txt
```

If `pdftotext` is unavailable, the script supports `pypdf` as a fallback:

```bash
python3 -m pip install pypdf
```

## Run

Start the 3B vision model:

```bash
llama-server \
  -hf ggml-org/Qwen2.5-VL-3B-Instruct-GGUF:Q4_K_M \
  -c 8192 \
  -ngl 99 \
  -fa on \
  --reasoning off \
  --reasoning-budget 0 \
  --host 127.0.0.1 \
  --port 8080
```

Choose one or two pages that contain representative transaction tables:

```bash
python3 analyze_pdf.py statement.pdf --sample-pages 2,3
```

Only the selected pages are rendered and sent to the VLM. Text is extracted
locally from every page. The default output is `statement.transactions.xlsx`.

Useful options:

```bash
python3 analyze_pdf.py statement.pdf \
  --sample-pages 2,8 \
  --output results.xlsx \
  --dpi 110 \
  --max-tokens 2400 \
  --keep-pages sample-pages
```

If the statement changes table format partway through, run each format or
section separately with representative sample pages. A single regex should not
be trusted across visibly different table layouts.

Run `python3 analyze_pdf.py --help` for all options.
