# Medical Question Answering with Retrieval-Augmented Generation (MedQuAD)

A complete RAG pipeline over the **MedQuAD** medical Q&A dataset (NIH-sourced answers). It retrieves relevant answer passages for a medical question and uses **GPT-OSS-20B (via Groq)** to write a grounded, concise answer with citations. It refuses to answer when the retrieved context does not contain the answer.



---

## Pipeline

```
MedQuAD answers -> chunking -> embeddings (MiniLM / BGE-small) -> ChromaDB (cosine)
   -> top-K retrieval (+ optional cross-encoder reranker) -> GPT-OSS-20B (Groq) -> answer + sources
```

| Stage | Choice |
|---|---|
| Dataset | `keivalya/MedQuad-MedicalQnADataset` (16,407 QA pairs, 15,817 unique answers, 16 question types) |
| Chunking | `RecursiveCharacterTextSplitter`, 1000 chars, 150 overlap (31,395 chunks) |
| Embeddings | `all-MiniLM-L6-v2` and `BAAI/bge-small-en-v1.5` (compared) |
| Vector store | ChromaDB, cosine similarity, persistent |
| Reranker (ablation) | `cross-encoder/ms-marco-MiniLM-L-6-v2` on top-20 candidates |
| Generator | `openai/gpt-oss-20b` via Groq API (temperature 0) |
| Evaluation | Hit@K, Precision@K, MRR, ROUGE-L, BERTScore, Ragas, out-of-scope refusal test |
| Demo | Gradio web app |

Only the answer text is embedded (not the question), so retrieval must match a question to an answer passage. A retrieved chunk counts as relevant if it comes from the gold answer of the test question.

---

## Results

### Retrieval (150 held-out questions)

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---|---|---|---|
| MiniLM (dense) | 0.487 | 0.707 | 0.800 | 0.610 |
| BGE-small (dense) | 0.513 | **0.760** | **0.813** | 0.632 |
| MiniLM + reranker | 0.600 | 0.753 | 0.800 | 0.676 |
| BGE-small + reranker | **0.607** | 0.753 | 0.780 | **0.676** |

The reranker improves top-1 accuracy and MRR but not Hit@3/Hit@5. The best configuration by Hit@3 (BGE-small, dense, K=3) was used for generation.

Note: MedQuAD contains many questions about the same topic (e.g. symptoms and treatment of the same disease), so this strict metric under-counts topically correct retrievals.

### Generation (60 questions, RAG vs. no-retrieval baseline)

| System | ROUGE-L F1 | BERTScore F1 |
|---|---|---|
| RAG | **0.2445** | **0.7994** |
| LLM only (no retrieval) | 0.1717 | 0.7807 |

- The gold passage was in the top-3 context for 76.7% of questions.
- When retrieval succeeded, RAG ROUGE-L was 0.2955 (vs 0.1884 for the baseline); when it failed, RAG fell below the baseline (0.0768 vs 0.1169), mostly because it refused.
- RAG refused 15% of in-scope questions (false refusals, mostly retrieval misses).

### Hallucination / out-of-scope test

20 non-medical questions (e.g. "Who won the FIFA World Cup in 2018?"): **100% correctly refused**.

### Ragas (20 samples, judge: `gpt-oss-120b`)

| Metric | Score |
|---|---|
| Faithfulness | 0.777 |
| Answer relevancy | 0.692 |
| Context precision (with reference) | 0.742 |

Result files: `retrieval_results.csv`, `generation_results.csv`, `ragas_results.csv`, `gen_results.json`.

---

## Repository contents

```
.
├── MedQuAD_RAG_Project.ipynb   # full pipeline (run in Google Colab)
├── gen_results.json            # cached generations (RAG + baseline) for 60 questions
├── retrieval_results.csv       # retrieval metrics
├── generation_results.csv      # ROUGE-L / BERTScore summary
├── ragas_results.csv           # Ragas per-sample scores
├── requirements.txt            # optional, for running locally
└── README.md
```

The ChromaDB index (`chroma_db/`) is not committed; it is rebuilt by the notebook (about 2 to 3 minutes per embedding model on a T4 GPU).

---

## How to run

### Google Colab (recommended)

1. Open `MedQuAD_RAG_Project.ipynb` in Colab (File > Open notebook > GitHub).
2. `Runtime > Change runtime type > T4 GPU`.
3. Create a free API key at <https://console.groq.com>. In Colab, open the key icon (Secrets), add a secret named `GROQ_API_KEY`, and enable notebook access.
4. `Runtime > Run all`. Sections 0 to 4 (data, chunking, indexing, retrieval evaluation) need no API calls. Section 5 onward uses Groq.

### Local

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export GROQ_API_KEY="your_key_here"
jupyter notebook MedQuAD_RAG_Project.ipynb
```

A GPU is recommended for indexing, but CPU works (slower).

### Notes

- Everything is seeded (`SEED = 42`).
- Generation results are cached in `gen_results.json`. If you change the model, K, or the prompt, delete that file first.
- Free-tier Groq rate limits change over time; the code retries automatically when rate limited.
- Model names on Groq change; check the Groq console if `openai/gpt-oss-20b` is unavailable.

---

## Demo

Section 9 of the notebook launches a Gradio app (`share=True` creates a temporary public link). Ask a medical question and it returns the grounded answer plus the retrieved source passages. Non-medical questions are refused.

---

## Limitations

- Answers are only as good as retrieval: about 23% of test questions did not have the gold passage in the top 3, leading to refusals or weaker answers.
- Many MedQuAD answers are templated (e.g. "These resources address the diagnosis or management of..."), which makes some questions hard to answer with substantive content.
- ROUGE-L is low in absolute terms because references are long; compare systems relative to each other.
- Ragas was run on only 20 samples and uses an LLM judge, so scores are noisy.
- Hit@K is a strict metric (see note above).

## Disclaimer

This project is for educational and research purposes only. It is **not medical advice**. Consult a qualified healthcare professional for any medical concern.

## Acknowledgements

- MedQuAD: Ben Abacha & Demner-Fushman, "A Question-Entailment Approach to Question Answering" (2019). Dataset on Hugging Face: `keivalya/MedQuad-MedicalQnADataset`.
- ChromaDB, Sentence-Transformers, Groq, Ragas, Gradio.

