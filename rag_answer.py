
import re
import requests

from search_hybrid import retrieve_chunks

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b"

def validate_citations(answer, chunks):
    """Check whether inline citations match retrieved sources."""

    allowed_sources = {
        (chunk["chunk_id"], str(chunk["page_number"]))
        for chunk in chunks
    }

    citations = re.findall(
        r"\[Source:\s*([^,\]]+),\s*Page\s*(\d+)\]",
        answer,
        flags=re.IGNORECASE,
    )

    if not citations:
        print("\nWARNING: No inline source citations were detected.")
        return

    for chunk_id, page in citations:
        citation = (chunk_id.strip(), page.strip())

        if citation in allowed_sources:
            print(f"VALID citation: {citation[0]}, Page {citation[1]}")
        else:
            print(f"INVALID citation: {citation[0]}, Page {citation[1]}")

def generate_answer(question, chunks):
    # Prepare retrieved regulatory evidence
    context_parts = []

    for chunk in chunks:
        source = (
            f"Document: {chunk['title']}\n"
            f"RBI Reference: {chunk['rbi_reference_number']}\n"
            f"Page: {chunk['page_number']}\n"
            f"Source URL: {chunk['source_url']}\n"
            f"Chunk ID: {chunk['chunk_id']}\n"
            f"Text: {chunk['chunk_text']}"
        )

        context_parts.append(source)

    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""
You are RegulaAI, an RBI regulatory compliance assistant.

Answer the question using only the regulatory evidence below.

Rules:
1. Do not invent requirements or facts.
2. If evidence is insufficient, say so clearly.
3. Cite the document title and page number for each
   important regulatory claim.
4. Distinguish what the source explicitly states from
   any interpretation.
5. Do not claim that these excerpts represent every
   applicable regulatory requirement.
6. This is decision support, not a final legal determination.

7. Every factual regulatory claim must be supported by
   the supplied context.
8. Do not add documents, exceptions, conditions, or
   requirements that are not explicitly present in the context.
9. Keep primary OVDs separate from documents accepted
   only for the limited purpose of proof of address.
10. Cite the page number for each major claim. If the
    evidence is incomplete, explicitly state the limitation.

11. Use only the exact regulatory statements supported
    by the supplied context.
12. Preserve the distinction between the OVD definition
    and documents accepted only for proof of address.
13. Cite each major claim inline using this format:
    [Source: RBI001_P007_C01, Page 7]
14. Never invent a source ID or page number.
15. If two passages appear inconsistent or incomplete,
    state the limitation instead of guessing.



REGULATORY EVIDENCE:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
        },
        timeout=120,
    )

    response.raise_for_status()

    return response.json()["response"]


def main():
    question = input("Ask a regulatory question: ").strip()

    if not question:
        print("Please enter a question.")
        return

    print("\nSearching RBI documents...")
    chunks = retrieve_chunks(question)

    if not chunks:
        print("No relevant regulatory evidence was retrieved.")
        return

    print(f"Retrieved {len(chunks)} chunks.")
    print("\nGenerating answer with Ollama...")

    answer = generate_answer(question, chunks)
    print("\n" + "=" * 60)
    print("CITATION VALIDATION")
    print("=" * 60)
    validate_citations(answer, chunks)

    print("\n" + "=" * 60)
    print("REGULAAI ANSWER")
    print("=" * 60)
    print(answer)

    print("\n" + "=" * 60)
    print("RETRIEVED SOURCES")
    print("=" * 60)

    for chunk in chunks:
        print(
            f"- {chunk['title']} | "
            f"Page {chunk['page_number']} | "
            f"{chunk['chunk_id']}"
        )
        print(f"  {chunk['source_url']}")


if __name__ == "__main__":
    main()
