# Financial PDF analyzer

`analyze_pdf.py` renders a bank statement one page at a time, extracts the
embedded text from the matching page, and submits both the page image and text
to a local llama.cpp vision server. It identifies transaction-table columns and
writes one payment per row to an Excel workbook.

The workbook contains a `Payments` sheet for extracted transactions, a
`Page Audit` sheet containing the source text and final model response for every
page, and a `JSON Retries` sheet recording invalid responses. When the model
returns invalid JSON or the wrong payment schema, the script feeds that exact
response and its validation error back to the model. It retries without a limit
until the response is valid. The workbook is saved after every completed page.

## Prerequisites

- Python 3.10 or newer
- Poppler commands `pdfinfo`, `pdftoppm`, and preferably `pdftotext`
- A recent llama.cpp build
- Python packages from `requirements.txt`

On macOS, Poppler can be installed with:

```bash
brew install poppler
```

If `pdftotext` is unavailable, install the supported Python fallback:

```bash
python3 -m pip install pypdf
```

Install the Python dependencies, including the OpenAI-compatible client used to
connect to the local llama.cpp server:

```bash
python3 -m pip install -r requirements.txt
```

## Run

Start the local vision server:

```bash
llama-server \
  -hf ggml-org/Qwen2.5-VL-7B-Instruct-GGUF:Q4_K_M \
  -c 8192 \
  --host 127.0.0.1 \
  --port 8080
```

In another terminal, analyze a PDF:

```bash
python3 analyze_pdf.py statement.pdf
```

The default output is `statement.payments.xlsx`. Payment values are kept as
printed strings so Excel does not silently reinterpret dates, signs, account
references, or leading zeroes.

Useful options:

```bash
python3 analyze_pdf.py statement.pdf \
  --output results.xlsx \
  --keep-pages rendered-pages \
  --dpi 180 \
  --max-tokens 3000
```

To use a llama.cpp server at a different address, pass its API base URL:

```bash
python3 analyze_pdf.py statement.pdf --base-url http://127.0.0.1:9000/v1
```

Run `python3 analyze_pdf.py --help` for all options.
