# this file contains logic to create apis
import logging 
from fastapi import FastAPI
import inngest
import inngest.fast_api
from inngest.experimental import ai
from dotenv import load_dotenv
import os
import datetime
import uuid
from qdrant_client import QdrantClient
from google import genai
from data_loader import load_and_chunk_pdf, embed_texts
from vector_db import QdrantStorage
from custom_types import RAGChunkSRC, RAGUpsertResult, RAGSearchResult, RAGQueryResult
load_dotenv()

inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer()
)

app = FastAPI(title="Agentic AI RAG Chatbot", version="0.1.0")

@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf")
)
async def rag_ingest_pdf(ctx: inngest.Context):
    def _load(ctx: inngest.Context) -> RAGChunkSRC:
        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id") or pdf_path
        chunks = load_and_chunk_pdf(pdf_path)
        return RAGChunkSRC(chunks=chunks, source_id=source_id)

    def _upsert(chunks_and_src: RAGChunkSRC) -> RAGUpsertResult:
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id
        vectors = embed_texts(chunks)
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
        payloads = [{"text": chunks[i], "source": source_id} for i in range(len(chunks))]
        qdrant_storage = QdrantStorage()
        qdrant_storage.upsert(ids=ids, vectors=vectors, payloads=payloads)
        return RAGUpsertResult(ingested=len(chunks))
    
    chunks_and_src = await ctx.step.run("load-and-chunk", lambda: _load(ctx), output_type=RAGChunkSRC)
    ingested= await ctx.step.run("embed-and-upsert", lambda: _upsert(chunks_and_src), output_type=RAGUpsertResult)
    return ingested.model_dump()

@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai")

)
async def rag_query_pdf_ai(ctx: inngest.Context):
    def _search(question: str, top_k: int = 5) -> RAGSearchResult:
        query_vector = embed_texts([question])[0]
        storage = QdrantStorage()
        found = storage.search(query_vector, top_k=top_k)
        return RAGSearchResult(contexts=found["contexts"], sources=found["sources"])
    
    question = ctx.event.data["question"]
    top_k = ctx.event.data.get("top_k", 5)
    found = await ctx.step.run("search", lambda: _search(question, top_k), output_type=RAGSearchResult)
    
    context_block = "\n\n".join(f"- {c}" for c in found.contexts)
    user_content = (
        "Use the following context to answer the question. \n \n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer conscisely and accurately based on the context provided. If the answer is not present in the context, respond with 'I don't know.'"
    )
    def _generate_answer(prompt: str) -> str:
        client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))  # or "GENAI_API_KEY"
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config={
                "system_instruction": "You answer questions based on the context.",
                "temperature": 0.2,
                "max_output_tokens": 1024,
            },
        )
        return (response.text or "").strip()

    answer = await ctx.step.run("llm-answer", lambda: _generate_answer(user_content))
    return {
        "answer": answer,
        "sources": found.sources,
        "num_contexts": len(found.contexts),
    }


inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])