# Transformer RAG and LoRA workflow

This advanced Python entry point complements the CLI and static demo. Use Python 3.11 or 3.12 and an internet connection for the first model downloads.

```sh
python -m venv .venv
# PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-genai.txt
python genai_workflow.py review
python genai_workflow.py train --steps 30 --output invoice-adapter
python genai_workflow.py review --adapter invoice-adapter
python -m unittest -v
```

| Concept | Implementation |
| --- | --- |
| Transformer | FLAN-T5 encoder-decoder generates the note. MiniLM generates policy embeddings. |
| LangChain | Document objects, prompt templates, Hugging Face embeddings and an in-memory vector store. |
| RAG | Semantic similarity ranks policies. Verified rule IDs limit the context supplied to the model. |
| LangGraph | Reconcile, retrieve, generate, validate, fall back when needed, and mark for human review. |
| Fine-tuning | Supervised token prediction on synthetic examples. PEFT applies LoRA to attention query/value projections. |
| Adapter inference | Load the saved adapter on the same base model with `--adapter`. |
| Tool calling | The original `copilot.py --model qwen3` path demonstrates model-selected policy searches. The advanced path schedules retrieval explicitly through the graph. |
| Evaluation | Run the original tests and compare the base and adapted outputs. Six training examples demonstrate the mechanics without establishing quality improvements. |

The graph validates citation identifiers. Review narrative claims separately. This is a read-only demo with no payment action. The vector index is rebuilt each run. The browser demo continues to illustrate the deterministic matching.

## References

- [LangChain retrieval](https://docs.langchain.com/oss/python/langchain/retrieval)
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)
- [Hugging Face PEFT LoRA guide](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora)
- [FLAN-T5 small model card](https://huggingface.co/google/flan-t5-small)
