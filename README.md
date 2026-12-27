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

## Run it with a free LLM on your computer

You need Python 3.10 or later. [Ollama](https://ollama.com) runs an LLM on your own computer, with no account, no API key and no cost per question.

1. Install Ollama from <https://ollama.com/download>. On Windows it then runs in the background.
2. Open a new terminal and download the model, about 3 GB:

   ```bash
   ollama pull gemma3:4b
   ```

3. Ask a question:

   ```bash
   python rag.py "What is my total leave available?"
   ```

Or run `python rag.py` alone (or use the Run button of your editor) and type your questions. The first answer is the slowest, because the model has to be loaded. A computer with 8 GB of memory or more is best.

The output says who wrote the answer: the LLM, or the program. If Ollama isn't ready, it says what to do and quotes the policy instead.

**Check important answers against the policy.** A model this small sometimes misreads a rule or mixes up numbers, even with the right section in front of it. The "Your balance" lines are calculated by the program, not by the LLM.

### Other ways to run it

| Command | Who writes the answer |
|---|---|
| `python rag.py "..."` | A free model on your computer (Ollama) |
| `python rag.py --llm claude "..."` | Claude, which is more capable. Needs a paid account |
| `python rag.py --no-llm "..."` | No LLM. Quotes the best matching section |

Add `--show-prompt` to any of them to see what was retrieved, with scores, and the prompt built from it. To try another Ollama model, change `MODELS` in `rag.py`.

For Claude, API use is billed to your Claude Console account. Set it up once:

```bash
pip install -r requirements.txt
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Run the tests with `python -m unittest`. They don't need an LLM.

## Leave categories and pending days

If you ask for leave for a reason the policy has no category for, such as marriage, the program says so. It then offers casual leave, because the policy allows that, and shows how many casual days you have pending.

Pending days are the yearly days in the policy minus the days used in [`leave_used.csv`](leave_used.csv). The numbers in that file are samples, so put in your own. The program finds the yearly days by the words "a total of 6 days", so keep that wording when you edit the policy. Annual leave is added month by month, so its pending number is for the whole year.

## Change the policy

Edit `docs/hr_leave_policy.md` and ask again. The file is read on every run, so the next answer uses your new text. For example, change the carry forward limit from 8 days to 10 and ask `"Can I carry forward unused leave?"`. If you change the number of annual, sick or casual days, or of public holidays, update "Total leave per year" too.

You can also add more `.md` files to `docs/`. Each topic needs a heading that starts with `## `, because the program searches section by section. Text before the first `## ` heading is not searched. This repository is public, so don't commit a confidential policy to it.

## How the search avoids irrelevant results

- **It says when the policy doesn't cover a topic.** In "How many leaves will I get for marriage?", the word "leaves" matches many sections, but "marriage" is nowhere in the policy. Words the policy never uses lower the score, so the program says there is no such category instead of quoting an unrelated section. See `TfidfEmbedder.embed()`.
- **Weak matches are dropped.** There is always a "top 3", even when only one section is relevant. See `MIN_SCORE` and `MIN_SHARE_OF_BEST`.
- **Word forms are matched**, such as "cancel" and "cancelling". See `stem()`.
- **Common synonyms are listed**, such as "vacation" for annual leave. See `SYNONYMS`.
- **The policy has a section for the total.** A question like "What is my total leave?" needs facts from several sections, which is hard for retrieval. One summary section fixes that. Improving the documents often helps more than changing the code.

## Things to try

1. **See retrieval fail.** Ask `"I had an accident, can I take leave?"`. Sick leave would fit, but the policy never uses the word "accident", so the program wrongly says there is no such category. Add `"accident": "sick"` to `SYNONYMS` and ask again.
2. **See why weak matches matter.** Set `MIN_SCORE` and `MIN_SHARE_OF_BEST` to 0 and ask `"How many sick days do I get?"` with `--show-prompt`.
3. **Add a missing topic.** Ask `"How many leaves will I get for marriage?"`. Then add a `## Marriage leave` section to the policy and ask again.
4. **Take the facts away.** Ask the model directly with `ollama run gemma3:4b "How many sick days do I get at Example Company?"`. It has never seen the policy, so it can't know. Compare that with `rag.py`. This difference is what RAG is for.

## What a real system changes

| Here | In production |
|---|---|
| One chunk per section | Long sections split further, often with overlap |
| TF-IDF word vectors | A neural embedding model, often combined with keyword search |
| A Python list, searched in full | A vector database with an index |
| Top 3 by similarity | Retrieve more, then rerank |
| A few unit tests | Measured retrieval and answer quality on a question set |
