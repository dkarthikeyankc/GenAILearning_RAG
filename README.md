# GenAILearning_RAG

An HR leave policy assistant that shows how retrieval-augmented generation (RAG) works. It looks up the relevant sections of [`docs/hr_leave_policy.md`](docs/hr_leave_policy.md) and answers from them.

The policy is a sample for a made-up company. It is not a real policy or legal advice.

All the code is in [`rag.py`](rag.py), in the order the steps happen:

```mermaid
flowchart LR
    D[1. Load documents] --> C[2. Chunk] --> E[3. Embed] --> S[(Vector store)]
    Q[Question] --> R[4. Retrieve]
    S --> R --> A[5. Augment the prompt] --> G[6. Generate the answer]
```

## Run it

You need Python 3.10 or later. Start without a model. This needs no install and no account, and it prints the policy sections found and the prompt they produce:

```bash
python rag.py --no-llm "How many days of annual leave do I get?"
```

Then let Claude write the answer. API use is billed to your Claude Console account.

```bash
pip install -r requirements.txt
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python rag.py "How many days of annual leave do I get?"
```

Run the tests with `python -m unittest`.

## Change the policy

Edit `docs/hr_leave_policy.md` and ask again. The file is read on every run, so the next answer uses your new text. For example, change the sick leave from 12 days to 15 and ask `"How many sick days do I get?"`.

You can also add more `.md` files to `docs/`. Each topic needs a heading that starts with `## `, because the program searches section by section. Text before the first `## ` heading is not searched. This repository is public, so don't commit a confidential policy to it.

## Things to try

1. **See retrieval fail.** Ask `"How much vacation do I get?"`. The policy says "annual leave", and this simple embedding only matches exact words, so nothing is found. `"My father died, how many days can I take?"` misses the bereavement section for the same reason. Neural embedding models exist to solve this.
2. **Change how much is retrieved.** Compare `--top-k 1` with `--top-k 5`. Too few sections can miss the answer, and too many add noise and cost.
3. **Ask something the policy doesn't cover**, such as `"Can I bring my dog to work?"`. The system prompt tells the model to say so and suggest asking HR. Remove that line and compare.

## What a real system changes

| Here | In production |
|---|---|
| One chunk per section | Long sections split further, often with overlap |
| TF-IDF word vectors | A neural embedding model, often combined with keyword search |
| A Python list, searched in full | A vector database with an index |
| Top 3 by similarity | Retrieve more, then rerank |
| A few unit tests | Measured retrieval and answer quality on a question set |
