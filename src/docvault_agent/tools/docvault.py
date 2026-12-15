"""Document tools: search (DocVault-RAG), read and change (DocVault API)."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, Field, StringConstraints

from docvault_agent.state import Risk, RunState
from docvault_agent.tools.base import AgentTool, ToolContext, ToolResult

READ_PAGE_CHARS = 12_000
EXCERPT_CHARS = 900

Tag = Annotated[
    str, StringConstraints(strip_whitespace=True, to_lower=True, min_length=1, max_length=40)
]


# ---- arguments -----------------------------------------------------------------------------


class SearchArgs(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=500,
        description="A natural-language question or keywords. Hybrid (semantic + keyword) search.",
    )
    k: int = Field(ge=1, le=20, description="Number of passages to return (1-20). 8 is typical.")


class ListArgs(BaseModel):
    title_contains: str | None = Field(description="Words in the title, or null for any.")
    tag: str | None = Field(description="Only documents with this tag, or null for any.")
    limit: int = Field(ge=1, le=50, description="Maximum number of documents (1-50).")


class ReadArgs(BaseModel):
    document_id: UUID = Field(description="Id from search_documents or list_documents.")
    offset: int = Field(
        ge=0, description="Character offset to start reading from; 0 for the beginning."
    )


class CreateArgs(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    content: str = Field(max_length=100_000, description="Markdown body of the new document.")
    tags: list[Tag] = Field(max_length=10, description="Lower-case tags, e.g. ['report'].")


class UpdateArgs(BaseModel):
    document_id: UUID
    title: str | None = Field(max_length=200, description="New title, or null to keep it.")
    tags: list[Tag] | None = Field(
        max_length=20, description="The complete new tag list, or null to keep the tags."
    )


class DeleteArgs(BaseModel):
    document_id: UUID
    reason: str = Field(min_length=3, max_length=300, description="Why it should be deleted.")


# ---- prechecks -----------------------------------------------------------------------------


def _must_have_read(args: UpdateArgs | DeleteArgs, state: RunState) -> str | None:
    if str(args.document_id).lower() not in state.documents_read:
        return (
            f"refused: document {args.document_id} has not been opened in this run. Read it "
            "with read_document first, so the change is based on its actual content."
        )
    return None


def _update_has_changes(args: UpdateArgs, state: RunState) -> str | None:
    if args.title is None and args.tags is None:
        return "nothing to change: give a new title and/or a new tag list"
    return _must_have_read(args, state)


# ---- implementations -----------------------------------------------------------------------


async def search_documents(args: SearchArgs, ctx: ToolContext) -> ToolResult:
    hits = await ctx.runtime.rag.search(ctx.api_key, args.query, k=args.k)
    results = [
        {
            "document_id": h.document_id,
            "title": h.title,
            "section": h.section,
            "pages": h.pages,
            "score": h.score,
            "excerpt": h.content[:EXCERPT_CHARS],
        }
        for h in hits
    ]
    if not results:
        return ToolResult("No matching passages. Try different wording or list_documents.")
    return ToolResult(results, untrusted=True, documents=[h.document_id for h in hits])


async def list_documents(args: ListArgs, ctx: ToolContext) -> ToolResult:
    docs = await ctx.runtime.docvault.list(
        ctx.api_key, query=args.title_contains, tag=args.tag, limit=args.limit
    )
    return ToolResult(
        [
            {
                "document_id": d["id"],
                "title": d["title"],
                "tags": d["tags"],
                "updated_at": d["updated_at"][:10],
                "characters": len(d["content"]),
            }
            for d in docs
        ],
        untrusted=True,
    )


async def read_document(args: ReadArgs, ctx: ToolContext) -> ToolResult:
    doc = await ctx.runtime.docvault.get(ctx.api_key, args.document_id)
    content: str = doc["content"]
    page = content[args.offset : args.offset + READ_PAGE_CHARS]
    end = args.offset + len(page)
    more = (
        f"\n[{len(content) - end} more characters: call read_document with offset={end}]"
        if end < len(content)
        else ""
    )
    return ToolResult(
        {
            "document_id": doc["id"],
            "title": doc["title"],
            "tags": doc["tags"],
            "updated_at": doc["updated_at"][:10],
            "content": page + more,
        },
        untrusted=True,
        documents=[doc["id"]],
    )


async def create_document(args: CreateArgs, ctx: ToolContext) -> ToolResult:
    doc = await ctx.runtime.docvault.create(
        ctx.api_key,
        title=args.title,
        content=args.content,
        tags=args.tags,
        idempotency_key=ctx.idempotency_key,
    )
    return ToolResult(
        {"created": True, "document_id": doc["id"], "title": doc["title"]},
        documents=[doc["id"]],
    )


async def update_document(args: UpdateArgs, ctx: ToolContext) -> ToolResult:
    changes = {k: v for k, v in {"title": args.title, "tags": args.tags}.items() if v is not None}
    doc = await ctx.runtime.docvault.update(ctx.api_key, args.document_id, changes)
    return ToolResult(
        {"updated": True, "document_id": doc["id"], "title": doc["title"], "tags": doc["tags"]}
    )


async def delete_document(args: DeleteArgs, ctx: ToolContext) -> ToolResult:
    await ctx.runtime.docvault.delete(ctx.api_key, args.document_id)
    return ToolResult({"deleted": True, "document_id": str(args.document_id)})


def document_tools() -> list[AgentTool]:
    return [
        AgentTool(
            "search_documents",
            "Hybrid semantic + keyword search over the user's indexed documents. Returns the "
            "best-matching passages with document_id, title, section and pages. Start here "
            "for questions about document content.",
            SearchArgs,
            search_documents,
        ),
        AgentTool(
            "list_documents",
            "List the user's documents by title words and/or tag, newest first. Returns ids, "
            "titles, tags and sizes, not content. Use to find documents by name or to survey.",
            ListArgs,
            list_documents,
        ),
        AgentTool(
            "read_document",
            "Read a document's full text (12,000 characters per call; use offset to continue).",
            ReadArgs,
            read_document,
        ),
        AgentTool(
            "create_document",
            "Create a new document in DocVault, e.g. to save a report. Requires approval by "
            "the user; the call returns once they decide.",
            CreateArgs,
            create_document,
            risk=Risk.WRITE,
        ),
        AgentTool(
            "update_document",
            "Change a document's title and/or replace its tag list. The document must have "
            "been read in this run. Requires approval by the user.",
            UpdateArgs,
            update_document,
            risk=Risk.WRITE,
            precheck=_update_has_changes,
        ),
        AgentTool(
            "delete_document",
            "Permanently delete a document. The document must have been read in this run. "
            "Always requires approval by the user.",
            DeleteArgs,
            delete_document,
            risk=Risk.DESTRUCTIVE,
            precheck=_must_have_read,
        ),
    ]
