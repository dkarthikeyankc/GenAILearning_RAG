# GenAILearning_RAG

A small program that shows how retrieval-augmented generation (RAG) works. It answers questions about the documents in `docs/`, which belong to a made-up company, so the model can't already know the answers.

All the code is in [`rag.py`](rag.py), in the order the steps happen:

```mermaid
flowchart LR
    D[1. Load documents] --> C[2. Chunk] --> E[3. Embed] --> S[(Vector store)]
    Q[Question] --> R[4. Retrieve]
    S --> R --> A[5. Augment the prompt] --> G[6. Generate the answer]
```

## Run it

You need Python 3.10 or later. Start without a model. This needs no install and no account, and it prints the passages found and the prompt they produce:

```bash
python rag.py --no-llm "How many vacation days do I get each year?"
```

Then let Claude write the answer. API use is billed to your Claude Console account.

```bash
pip install -r requirements.txt
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python rag.py "How many vacation days do I get each year?"
```

Run the tests with `python -m unittest`.

## Things to try

1. **See retrieval fail.** Ask `"How many holidays do I get?"`. The documents say "vacation", and this simple embedding only matches exact words, so nothing is found. Neural embedding models exist to solve this.
2. **Change how much is retrieved.** Compare `--top-k 1` with `--top-k 5`. Too few passages can miss the answer, and too many add noise and cost.
3. **Ask something the documents don't cover.** The system prompt tells the model to say it doesn't know. Remove that line and compare.
4. **Use your own documents.** Put `.md` files in `docs/`, with a blank line between paragraphs.

## What a real system changes

| Here | In production |
|---|---|
| One chunk per paragraph | Chunks of a set size, often overlapping |
| TF-IDF word vectors | A neural embedding model, often combined with keyword search |
| A Python list, searched in full | A vector database with an index |
| Top 3 by similarity | Retrieve more, then rerank |
| A few unit tests | Measured retrieval and answer quality on a question set |
