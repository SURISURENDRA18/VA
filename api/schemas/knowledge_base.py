"""Pydantic schemas for knowledge base operations."""

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

KNOWLEDGE_BASE_KEY_PREFIX = "knowledge_base"


def knowledge_base_object_key(
    organization_id: int, document_uuid: str, filename: str
) -> str:
    return f"{KNOWLEDGE_BASE_KEY_PREFIX}/{organization_id}/{document_uuid}/{filename}"


def ensure_knowledge_base_key(
    s3_key: str, organization_id: int, document_uuid: Optional[str] = None
) -> str:
    """Validate a client-supplied knowledge-base key and return its filename.

    The key must be exactly ``knowledge_base/{organization_id}/{uuid}/{name}``
    (as issued by /upload-url), and its uuid must match ``document_uuid`` when
    given. Raises ValueError otherwise.
    """
    parts = s3_key.split("/")
    if (
        len(parts) != 4
        or parts[0] != KNOWLEDGE_BASE_KEY_PREFIX
        or parts[1] != str(organization_id)
    ):
        raise ValueError("Document key does not belong to your organization")
    _, _, key_uuid, filename = parts
    try:
        uuid.UUID(key_uuid)
    except ValueError:
        raise ValueError("Document key has an invalid document id")
    if document_uuid is not None and key_uuid != document_uuid:
        raise ValueError("Document key does not match document_uuid")
    if not filename or filename in {".", ".."} or "\\" in filename:
        raise ValueError("Document key has an invalid filename")
    return filename


class DocumentUploadRequestSchema(BaseModel):
    """Request schema for initiating document upload."""

    filename: str = Field(..., description="Name of the file to upload")
    mime_type: str = Field(..., description="MIME type of the file")
    custom_metadata: Optional[Dict[str, Any]] = Field(
        default=None, description="Optional custom metadata"
    )


class DocumentUploadResponseSchema(BaseModel):
    """Response schema containing upload URL and document metadata."""

    upload_url: str = Field(..., description="Signed URL for uploading the file")
    document_uuid: str = Field(..., description="Unique identifier for the document")
    s3_key: str = Field(..., description="S3 key where file should be uploaded")


class ProcessDocumentRequestSchema(BaseModel):
    """Request schema for triggering document processing."""

    document_uuid: str = Field(..., description="Document UUID to process")
    s3_key: str = Field(..., description="S3 key of the uploaded file")
    retrieval_mode: str = Field(
        default="chunked",
        description="Retrieval mode: 'chunked' for vector search or 'full_document' for full text retrieval",
    )

    @field_validator("document_uuid")
    @classmethod
    def _validate_document_uuid(cls, value: str) -> str:
        try:
            return str(uuid.UUID(value))
        except ValueError:
            raise ValueError("document_uuid must be a UUID")


class DocumentResponseSchema(BaseModel):
    """Response schema for document metadata."""

    id: int
    document_uuid: str
    filename: str
    file_size_bytes: int
    file_hash: str
    mime_type: str
    processing_status: str  # pending, processing, completed, failed
    processing_error: Optional[str] = None
    total_chunks: int
    retrieval_mode: str = "chunked"
    custom_metadata: Dict[str, Any]
    docling_metadata: Dict[str, Any]
    source_url: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    organization_id: int
    created_by: int
    is_active: bool


class DocumentListResponseSchema(BaseModel):
    """Response schema for list of documents."""

    documents: List[DocumentResponseSchema]
    total: int
    limit: int
    offset: int


class ChunkSearchRequestSchema(BaseModel):
    """Request schema for searching similar chunks."""

    query: str = Field(..., description="Search query text")
    limit: int = Field(default=5, ge=1, le=50, description="Maximum number of results")
    document_uuids: Optional[List[str]] = Field(
        default=None, description="Filter by specific document UUIDs"
    )
    min_similarity: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Minimum similarity threshold"
    )


class ChunkResponseSchema(BaseModel):
    """Response schema for a document chunk."""

    id: int
    document_id: int
    chunk_text: str
    contextualized_text: Optional[str]
    chunk_index: int
    chunk_metadata: Dict[str, Any]
    filename: str
    document_uuid: str
    similarity: float


class ChunkSearchResponseSchema(BaseModel):
    """Response schema for chunk search results."""

    chunks: List[ChunkResponseSchema]
    query: str
    total_results: int
