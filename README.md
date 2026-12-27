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

You need Python 3.10 or later. Start it, then type your questions. This also works with the Run button of your editor.

```bash
python rag.py --no-llm
```

You can also ask one question directly:

```bash
python rag.py --no-llm "What is my total leave available?"
```

`--no-llm` needs no install and no account. It answers by quoting the policy section that matches best. Add `--show-prompt` to see what was retrieved, with scores, and the prompt built from it.

To have Claude read the retrieved sections and write a real answer, leave out `--no-llm`. API use is billed to your Claude Console account.

```bash
pip install -r requirements.txt
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python rag.py "What is my total leave available?"
```

If Claude can't be reached, the program says why and quotes the policy instead.

Run the tests with `python -m unittest`.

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

## What a real system changes

| Here | In production |
|---|---|
| One chunk per section | Long sections split further, often with overlap |
| TF-IDF word vectors | A neural embedding model, often combined with keyword search |
| A Python list, searched in full | A vector database with an index |
| Top 3 by similarity | Retrieve more, then rerank |
| A few unit tests | Measured retrieval and answer quality on a question set |
