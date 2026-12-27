"""An HR leave policy assistant: a small RAG program, written to be read.

RAG stands for retrieval-augmented generation.

A language model only knows what it was trained on. It has never seen your
private documents. RAG fixes that by looking up the relevant text first and
putting it into the prompt:

    1. LOAD      read the documents
    2. CHUNK     split them into small passages
    3. EMBED     turn each passage into a vector (a list of numbers)
    4. RETRIEVE  find the passages whose vectors are closest to the question's
    5. AUGMENT   put those passages into the prompt
    6. GENERATE  ask the model to answer from them

Steps 1 to 5 are plain Python. Step 6 uses an LLM: a free model that runs on your
own computer with Ollama, or Claude. The README has the setup for both.

    python rag.py                                  asks you for questions
    python rag.py "How many sick days do I get?"   answers one question
    python rag.py --llm claude "..."               uses Claude, not Ollama
    python rag.py --no-llm "..."                   skips step 6: quotes the policy
    python rag.py --show-prompt "..."              also shows steps 4 and 5

The documents are read again on every run, so when you edit the policy in
docs/, the next answer uses the new text.
"""

import argparse
import csv
import json
import math
import re
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DOCS_DIR = Path(__file__).parent / "docs"
LEAVE_USED_FILE = Path(__file__).parent / "leave_used.csv"
OLLAMA_URL = "http://localhost:11434"
MODELS = {"ollama": "gemma3:4b", "claude": "claude-opus-5-6"}


@dataclass
class Chunk:
    source: str  # the file and section it came from, so that answers can cite it
    text: str


# ---------------------------------------------------------------- 1. LOAD
def load_documents(folder: Path) -> dict[str, str]:
    """Return {file name: file text} for every .md file in the folder."""
    return {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(folder.glob("*.md"))
    }


# --------------------------------------------------------------- 2. CHUNK
def chunk_document(source: str, text: str) -> list[Chunk]:
    """Make one chunk per "## " section of the document.

    Small chunks keep the search precise, and a section is a natural unit: it
    covers one topic. The heading stays in the chunk, because it often holds
    the very words people search for.
    """
    chunks = []
    # parts[0] is what comes before the first section: the title and a note.
    parts = re.split(r"^## ", text, flags=re.MULTILINE)
    for section in parts[1:]:
        heading, _, body = section.partition("\n")
        heading = heading.strip()
        chunks.append(Chunk(f"{source} > {heading}", f"{heading}\n{body.strip()}"))
    return chunks


# --------------------------------------------------------------- 3. EMBED
STOP_WORDS = set(
    "a about am an and any are as at be become been by can could did do does for "
    "from get give given had happen happens has have having how i if in is it its "
    "long many me much must my of on or our per should so tell that the their "
    "them there they this to today us want was we were what when where which who "
    "will with would you your".split()
)

# Words employees use, and the word the policy uses for the same thing.
# A neural embedding model learns such links by itself. Here we list them.
SYNONYMS = {
    "vacation": "annual",
    "pto": "annual",
    "ill": "sick",
    "illness": "sick",
    "unwell": "sick",
    "doctor": "medical",
    "died": "bereavement",
    "death": "bereavement",
    "funeral": "bereavement",
    "passed": "bereavement",
    "pending": "balance",
    "remaining": "balance",
    "pregnant": "maternity",
    "mother": "maternity",
    "father": "paternity",
    "dad": "paternity",
    "wife": "paternity",
    "overall": "total",
    "entitlement": "total",
    "encash": "encashment",
    "baby": "birth",
}


def stem(word: str) -> str:
    """Cut common endings, so that "cancel" and "cancelling" become equal."""
    for ending in ("ing", "ed", "es", "s", "e"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            word = word.removesuffix(ending)
            break
    if len(word) > 3 and word[-1] == word[-2]:
        word = word[:-1]  # cancell -> cancel
    return word[:-1] + "i" if word.endswith("y") else word  # carry, carri(ed)


def tokenize(text: str) -> list[str]:
    """Lowercase the text and split it into words that are easy to compare."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(SYNONYMS.get(w, w)) for w in words if w not in STOP_WORDS]


class TfidfEmbedder:
    """Turns text into a vector with one number per known word (TF-IDF).

    A word scores high when it is frequent in this text (TF, term frequency)
    and rare across all chunks (IDF, inverse document frequency).

    TF-IDF only matches words, not meaning: without the SYNONYMS list above it
    would not know that "vacation" is annual leave. Real systems often use a
    neural embedding model, which learns such links. To try one, write another
    class with the same methods.
    """

    def __init__(self, texts: list[str]):
        # In how many chunks does each word appear?
        counts = Counter(word for text in texts for word in set(tokenize(text)))
        self.vocabulary = sorted(counts)
        self.idf = {w: math.log(len(texts) / counts[w]) + 1 for w in counts}
        # A word that is in no chunk is as rare as can be.
        self.unknown_idf = math.log(len(texts)) + 1

    def unknown_words(self, text: str) -> list[str]:
        """The words of the text that are not in any chunk."""
        words = re.findall(r"[a-z0-9]+", text.lower())
        return [w for w in words if any(t not in self.idf for t in tokenize(w))]

    def embed(self, text: str) -> list[float]:
        term_counts = Counter(tokenize(text))
        vector = [term_counts[w] * self.idf[w] for w in self.vocabulary]
        # Scale to length 1, so that long texts do not win just by being long.
        # Unknown words count towards the length. That lowers every score for a
        # question like "Do I get marriage leave?": "leave" matches, but the
        # word that matters, "marriage", is nowhere in the documents.
        unknown = [n for w, n in term_counts.items() if w not in self.idf]
        length = math.sqrt(
            sum(x * x for x in vector)
            + sum((n * self.unknown_idf) ** 2 for n in unknown)
        )
        return [x / length for x in vector] if length else vector


def similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two length-1 vectors: 0 = unrelated, 1 = same."""
    return sum(x * y for x, y in zip(a, b))


# ------------------------------------------------------------ 4. RETRIEVE
MIN_SCORE = 0.2  # below this, a match is probably a coincidence
MIN_SHARE_OF_BEST = 0.5  # keep sections at least half as good as the best one


class VectorStore:
    """Keeps chunks with their vectors, and searches them.

    A vector database does the same job, but fast, for millions of chunks.
    """

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        # Repeat the heading, so that its words count more than body text.
        texts = [f"{c.text.splitlines()[0]}\n{c.text}" for c in chunks]
        self.embedder = TfidfEmbedder(texts)
        self.vectors = [self.embedder.embed(text) for text in texts]

    def search(self, question: str, top_k: int = 3) -> list[tuple[float, Chunk]]:
        """Return up to top_k (score, chunk) pairs, best first.

        There is always a "top 3", even when only one section is relevant. So
        we also drop the weak matches, which would only distract.
        """
        question_vector = self.embedder.embed(question)
        scored = [
            (similarity(question_vector, vector), chunk)
            for vector, chunk in zip(self.vectors, self.chunks)
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        cutoff = max(MIN_SCORE, scored[0][0] * MIN_SHARE_OF_BEST)
        return [(score, chunk) for score, chunk in scored[:top_k] if score >= cutoff]


# ------------------------------------------------------------- 5. AUGMENT
SYSTEM_PROMPT = """\
You answer an employee's question about the company's leave policy.

- Use only the facts in <context>. Never add rules, numbers or advice of your own.
- Check who each kind of leave is for, and mention every limit that affects the
  question, such as the most days in a row.
- Answer in one to three short sentences.
- End with the section you used, like this: (Section: Sick leave)
- If <context> does not contain the answer, say "The policy does not say" and
  suggest asking HR. Otherwise do not mention HR.
"""


def build_prompt(
    question: str, results: list[tuple[float, Chunk]], balance: str = ""
) -> str:
    passages = "\n\n".join(
        f"[source: {chunk.source}]\n{chunk.text}" for _, chunk in results
    )
    if balance:
        passages += f"\n\n[source: this employee's leave record]\n{balance}"
    return f"<context>\n{passages}\n</context>\n\nQuestion: {question}"


# ------------------------------------------------------------ 6. GENERATE
class LLMNotReady(Exception):
    """The model can't be used. The message says what to do about it."""


def generate(prompt: str, llm: str) -> str:
    return ask_ollama(prompt) if llm == "ollama" else ask_claude(prompt)


def ask_ollama(prompt: str) -> str:
    """Ask a model that runs on this computer. Nothing is sent to the internet."""
    model = MODELS["ollama"]
    request = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat",
        data=json.dumps({
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {"temperature": 0},  # facts, not creativity
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    # Ollama is on this computer, so go to it directly and not through a proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        # The first answer is the slowest, because the model has to be loaded.
        with opener.open(request, timeout=600) as response:
            return json.load(response)["message"]["content"].strip()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise LLMNotReady(
                f"The model is not downloaded yet. Run: ollama pull {model}"
            ) from error
        raise LLMNotReady(f"Ollama reported: {error.read().decode()}") from error
    except TimeoutError as error:
        raise LLMNotReady("The model took more than 10 minutes.") from error
    except urllib.error.URLError as error:
        raise LLMNotReady(
            "Ollama is not running. Install it from https://ollama.com/download "
            "or, if you have it, start the Ollama app."
        ) from error


def ask_claude(prompt: str) -> str:
    try:
        import anthropic
    except ImportError as error:
        raise LLMNotReady("Run: pip install -r requirements.txt") from error

    try:
        client = anthropic.Anthropic()  # finds your credentials by itself
        response = client.messages.create(
            model=MODELS["claude"],
            max_tokens=16000,
            output_config={"effort": "low"},  # a simple lookup needs little thinking
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
    except (anthropic.AnthropicError, TypeError) as error:  # TypeError: no key found
        raise LLMNotReady(f"Claude can't be used: {error}") from error
    if response.stop_reason == "refusal":
        return "The model declined to answer this question."
    return "".join(b.text for b in response.content if b.type == "text")


# ------------------------------------------------------- Put it together
def build_store(folder: Path = DOCS_DIR) -> VectorStore:
    chunks = [
        chunk
        for source, text in load_documents(folder).items()
        for chunk in chunk_document(source, text)
    ]
    if not chunks:
        raise SystemExit(f"No .md documents with '## ' sections found in {folder}")
    return VectorStore(chunks)


def heading(chunk: Chunk) -> str:
    return chunk.text.splitlines()[0]


def pending_leave(store: VectorStore) -> dict[str, tuple[float, int]]:
    """Return {leave type: (days pending, days per year)}.

    Days per year come from the policy ("a total of 6 days"), and days used
    from leave_used.csv. This is a plain calculation: don't leave arithmetic or
    personal records to the search or to the model.
    """
    if not LEAVE_USED_FILE.exists():
        return {}
    with LEAVE_USED_FILE.open(encoding="utf-8-sig", newline="") as file:
        used = {r["leave_type"]: float(r["days_used"]) for r in csv.DictReader(file)}
    pending = {}
    for chunk in store.chunks:
        name = heading(chunk)
        match = re.search(r"total of (\d+) days", chunk.text)
        if match and name in used:
            pending[name] = (max(int(match[1]) - used[name], 0), int(match[1]))
    return pending


def asks_for_balance(question: str) -> bool:
    """Tell "how many are pending?" from "how many do I get per year?".

    The LLM gets the balance only for the first kind. A small LLM mixes up the
    yearly days and the pending days when it sees both without need.
    """
    words = {"available", "balance", "left", "pending", "remaining", "used"}
    return bool(words & set(re.findall(r"[a-z]+", question.lower())))


def describe_balance(store: VectorStore, section: str) -> str:
    """Say how many days are pending, if the section is about such a leave."""
    pending = pending_leave(store)
    if section != "Total leave per year":  # that section covers all the types
        pending = {name: days for name, days in pending.items() if name == section}
    lines = [
        f"{name}: {left:g} days pending, {total - left:g} used"
        for name, (left, total) in pending.items()
    ]
    if len(pending) > 1:  # do the sum here, because small LLMs get sums wrong
        left = sum(left for left, _ in pending.values())
        total = sum(total for _, total in pending.values())
        lines.append(
            f"Sum of these leave types: {left:g} days pending, {total - left:g} used"
        )
    return "\n".join(lines)


def not_covered(store: VectorStore, question: str) -> str:
    """Better to say so than to quote an unrelated section."""
    unknown = ", ".join(store.embedder.unknown_words(question))
    asks_for_leave = {stem("leave"), stem("off")} & set(tokenize(question))
    if not asks_for_leave:
        hint = f" It never mentions: {unknown}." if unknown else ""
        return f"The leave policy doesn't seem to cover this.{hint} Please ask HR."

    # The policy says: with no category for your reason, use casual leave.
    reason = f" for: {unknown}" if unknown else ""
    sections = {heading(chunk): chunk.text for chunk in store.chunks}
    # Category headings are two words, such as "Sick leave".
    categories = [h for h in sections if re.fullmatch(r"\w+ leave", h)]
    reply = f"There is no such leave category in the policy{reason}."
    pending = pending_leave(store).get("Casual leave")
    if pending is None:
        reply += (
            "\nYou can take it from your casual leave. "
            "I have no record of your balance."
        )
    elif pending[0] > 0:
        reply += (
            "\nYou can take it from your casual leave: "
            f"{pending[0]:g} of {pending[1]} days pending."
        )
    else:
        reply += "\nYou have no casual leave pending to use instead. Please ask HR."
    return (
        f"{reply}\n\n{sections.get('Casual leave', '')}"
        f"\n\nCategories in the policy: {', '.join(categories)}"
    )


def answer_from_policy(results: list[tuple[float, Chunk]]) -> str:
    """Answer without a model: quote the section that matches best."""
    _, best = results[0]
    others = [chunk.source for _, chunk in results[1:]]
    see_also = f"\n\nSee also: {', '.join(others)}" if others else ""
    return f"{best.text}\n\nQuoted from: {best.source}{see_also}"


def answer(store: VectorStore, question: str, args: argparse.Namespace) -> None:
    """Print the answer, and say who wrote it: the LLM or this program."""
    results = store.search(question, args.top_k)
    if not results:
        # Nothing to give the LLM. Without facts it would only make things up.
        reply = not_covered(store, question)
        print(f"\n--- Answer from the program, no LLM ---\n{reply}")
        return

    balance = describe_balance(store, heading(results[0][1]))
    prompt = build_prompt(
        question, results, balance if asks_for_balance(question) else ""
    )
    if args.show_prompt:
        print(f"\n--- Retrieved {len(results)} of {len(store.chunks)} sections ---")
        for score, chunk in results:
            print(f"{score:.2f}  {chunk.source}")
        print(f"\n--- Prompt for the LLM ---\n{prompt}")

    reply = answer_from_policy(results)
    title = "Policy text, no LLM"
    if not args.no_llm:
        print(f"\n(Asking {MODELS[args.llm]}. This can take a minute.)", flush=True)
        try:
            reply = generate(prompt, args.llm)
            sources = ", ".join(chunk.source for _, chunk in results)
            reply += f"\n\nThe LLM was given: {sources}"
            title = f"Answer written by the LLM, {MODELS[args.llm]}"
        except LLMNotReady as problem:
            print(f"\n(No LLM answer. {problem})")
            print("(Showing the policy text instead. The README has the setup.)")
            args.no_llm = True  # don't try again for the next question

    if balance:
        reply += f"\n\nYour balance:\n{balance}"
    print(f"\n--- {title} ---\n{reply}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask about the HR leave policy")
    parser.add_argument("question", nargs="?", help="leave out to be asked for it")
    parser.add_argument("--llm", choices=MODELS, default="ollama", help="which LLM")
    parser.add_argument("--no-llm", action="store_true", help="only quote the policy")
    parser.add_argument("--top-k", type=int, default=3, help="most sections to use")
    parser.add_argument(
        "--show-prompt", action="store_true", help="show what was retrieved and sent"
    )
    args = parser.parse_args()
    store = build_store()

    if args.question:
        answer(store, args.question, args)
        return

    print("Ask about the leave policy. Press Enter on an empty line to stop.")
    while question := input("\nYour question: ").strip():
        answer(store, question, args)


if __name__ == "__main__":
    main()
