
from search_hybrid import retrieve_chunks

question = (
    "Which Officially Valid Documents can be used "
    "for customer identification?"
)

chunks = retrieve_chunks(question)

print("\nRetrieved chunks:", len(chunks))

for rank, chunk in enumerate(chunks, start=1):
    print("\n" + "=" * 60)
    print(f"Result {rank}")
    print("Document:", chunk["title"])
    print("Page:", chunk["page_number"])
    print("Chunk ID:", chunk["chunk_id"])
    print("\nText preview:\n")
    print(chunk["chunk_text"][:500])
