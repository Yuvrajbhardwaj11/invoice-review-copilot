# Invoice Review Copilot

A Python portfolio project for accounts payable teams. It compares an invoice, purchase order, and delivery receipt to flag issues before a human reviews the invoice. The included example is synthetic.

## Advanced GenAI workflow

See [the GenAI setup guide](GENAI_SETUP.md) for LangChain vector retrieval, LangGraph routing, FLAN-T5 generation, and supervised LoRA fine-tuning.

## Run it

Requires Python 3.10 or newer. No Python packages are needed.

```sh
python copilot.py
python -m unittest -v
```

The sample invoice bills 12 units at INR 270 each. The order lists INR 250 and the receipt records 10 units. The output flags both discrepancies and includes the applicable policy text.

## Try the GenAI workflow

With [Ollama](https://ollama.com/) running locally:

```sh
ollama pull qwen3
python copilot.py examples/variance.json --model qwen3
```

The model receives the structured review and can call a read-only policy search tool. The app returns retrieved evidence to the model in a bounded loop, then requests a JSON review note with policy citations. It validates citation IDs and returns a tool trace. If the model is unavailable or the draft fails validation, the deterministic review remains available. A person reviews every invoice. The app has no payment or approval tool.

### Scope

The prototype processes structured JSON, one invoice at a time, with exact unit-price matching and quantities grouped by SKU. It uses lexical retrieval over a small local policy catalog. It does not perform OCR, tax reconciliation, cumulative partial billing, or ERP integration. Tests cover matching, exceptions, duplicate detection, the tool loop, and citation validation using a mocked model. Citation validation checks identifiers, not whether every sentence is supported.

## Résumé bullet

Built an invoice review copilot that reconciles invoices against purchase orders and delivery receipts, then uses local LLM tool calling and policy retrieval to draft cited exception summaries for human review.


## Browser demo

Open index.html to try three sample invoice scenarios. The browser runs deterministic checks. Use the local Ollama commands above for live LLM drafting.

[Open the hosted demo (owner access)](https://yuvraj-invoice-review-copilot.slimlark2.chatgpt.site). For a shareable offline demo, clone this repository and open `index.html` in a browser.
