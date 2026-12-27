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

Steps 1 to 5 use only the Python standard library. Step 6 calls Claude.

    python rag.py "How many days of annual leave do I get?"
    python rag.py --no-llm "How many days of annual leave do I get?"

The documents are read again on every run, so when you edit the policy in
docs/, the next answer uses the new text.
"""

import argparse
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DOCS_DIR = Path(__file__).parent / "docs"
MODEL = "claude-opus-5-6"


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
    "a an and any are as at be by can do does for from get how i in is it its "
    "long many me much my of on or our per should that the their to we what "
    "when which who will with you your".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase the text, split it into words, and drop very common ones."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOP_WORDS]


class TfidfEmbedder:
    """Turns text into a vector with one number per known word (TF-IDF).

    A word scores high when it is frequent in this text (TF, term frequency)
    and rare across all chunks (IDF, inverse document frequency).

    TF-IDF only matches exact words: it does not know that "vacation" means
    "annual leave". Real systems use a neural embedding model, which does. To
    upgrade, write another class with the same embed() method.
    """

    def __init__(self, texts: list[str]):
        # In how many chunks does each word appear?
        counts = Counter(word for text in texts for word in set(tokenize(text)))
        self.vocabulary = sorted(counts)
        self.idf = {w: math.log(len(texts) / counts[w]) + 1 for w in counts}

    def embed(self, text: str) -> list[float]:
        term_counts = Counter(tokenize(text))
        vector = [term_counts[w] * self.idf[w] for w in self.vocabulary]
        # Scale to length 1, so that long texts do not win just by being long.
        length = math.sqrt(sum(x * x for x in vector))
        return [x / length for x in vector] if length else vector


def similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two length-1 vectors: 0 = unrelated, 1 = same."""
    return sum(x * y for x, y in zip(a, b))


# ------------------------------------------------------------ 4. RETRIEVE
class VectorStore:
    """Keeps chunks with their vectors, and searches them.

    A vector database does the same job, but fast, for millions of chunks.
    """

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.embedder = TfidfEmbedder([c.text for c in chunks])
        self.vectors = [self.embedder.embed(c.text) for c in chunks]

    def search(self, question: str, top_k: int = 3) -> list[tuple[float, Chunk]]:
        """Return up to top_k (score, chunk) pairs, best first."""
        question_vector = self.embedder.embed(question)
        scored = [
            (similarity(question_vector, vector), chunk)
            for vector, chunk in zip(self.vectors, self.chunks)
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [(score, chunk) for score, chunk in scored[:top_k] if score > 0]


# ------------------------------------------------------------- 5. AUGMENT
SYSTEM_PROMPT = (
    "You answer employees' questions about the company's leave policy. "
    "Use only the policy sections in <context>, and name the section you used. "
    "If they do not contain the answer, say so and suggest asking HR."
)


def build_prompt(question: str, results: list[tuple[float, Chunk]]) -> str:
    passages = "\n\n".join(
        f"[source: {chunk.source}]\n{chunk.text}" for _, chunk in results
    )
    return f"<context>\n{passages}\n</context>\n\nQuestion: {question}"


# ------------------------------------------------------------ 6. GENERATE
def generate(prompt: str) -> str:
    # Imported here so that --no-llm works without the package installed.
    import anthropic

    client = anthropic.Anthropic()  # finds your credentials by itself
    response = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": "low"},  # a simple lookup needs little thinking
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask about the HR leave policy")
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=3, help="sections to retrieve")
    parser.add_argument(
        "--no-llm", action="store_true", help="stop after building the prompt"
    )
    args = parser.parse_args()

    store = build_store()
    results = store.search(args.question, args.top_k)

    print(f"--- Retrieved {len(results)} of {len(store.chunks)} sections ---")
    for score, chunk in results:
        print(f"{score:.2f}  {chunk.source}")

    prompt = build_prompt(args.question, results)
    print(f"\n--- Prompt sent to the model ---\n{prompt}")

    if not args.no_llm:
        print(f"\n--- Answer ---\n{generate(prompt)}")


if __name__ == "__main__":
    main()
