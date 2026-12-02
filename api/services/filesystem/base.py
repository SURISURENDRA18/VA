from abc import ABC, abstractmethod
from typing import Any, BinaryIO, Dict, Optional


class BaseFileSystem(ABC):
    """Abstract base class for filesystem operations."""

    @abstractmethod
    async def acreate_file(self, file_path: str, content: BinaryIO) -> bool:
        """Create a new file with the given content.

        Args:
            file_path: Path where the file should be created
            content: File content as a binary stream

        Returns:
            bool: True if file was created successfully, False otherwise
        """
        pass

    @abstractmethod
    async def aupload_file(self, local_path: str, destination_path: str) -> bool:
        """Upload a file from local path to destination.

        Args:
            local_path: Path to the local file
            destination_path: Path where the file should be uploaded

        Returns:
            bool: True if file was uploaded successfully, False otherwise
        """
        pass

    @abstractmethod
    async def aget_signed_url(
        self,
        file_path: str,
        expiration: int = 3600,
        force_inline: bool = False,
        use_internal_endpoint: bool = False,
    ) -> Optional[str]:
        """Generate a signed URL for temporary access to a file.

        Args:
            file_path: Path to the file
            expiration: URL expiration time in seconds (default: 1 hour)
            force_inline: Force inline display (browser preview vs download)
            use_internal_endpoint: Use internal endpoint (for container-to-container access)

        Returns:
            Optional[str]: Signed URL if successful, None otherwise
        """
        pass

    @abstractmethod
    async def aget_file_metadata(self, file_path: str) -> Optional[Dict[str, Any]]:
        """Get metadata for a file.

        Args:
            file_path: Path to the file

        Returns:
            Optional[Dict[str, Any]]: File metadata if successful, None otherwise
            Contains: size, created_at, modified_at, etag, etc.
        """
        pass

    @abstractmethod
    async def aget_presigned_put_url(
        self,
        file_path: str,
        expiration: int = 900,
        content_type: str = "text/csv",
        max_size: int = 10_485_760,
        content_length: Optional[int] = None,
    ) -> Optional[str]:
        """Generate a presigned PUT URL for direct file upload.

        A presigned PUT cannot express a size range, so ``max_size`` is advisory
        here. Backends that can sign headers bind ``content_length`` (the exact
        size the client declared) into the signature. Callers must still check
        the stored object with ``aget_object_size`` before using an upload.

        Args:
            file_path: Path where the file should be uploaded
            expiration: URL expiration time in seconds (default: 15 minutes)
            content_type: MIME type of the file (default: text/csv)
            max_size: Maximum file size in bytes (default: 10MB)
            content_length: Exact upload size to bind into the signature, if supported

        Returns:
            Optional[str]: Presigned PUT URL if successful, None otherwise
        """
        pass

    async def aget_object_size(self, file_path: str) -> Optional[int]:
        """Return the stored object's size in bytes, or None if it is missing."""
        metadata = await self.aget_file_metadata(file_path)
        if not metadata or metadata.get("size") is None:
            return None
        return int(metadata["size"])

    async def aensure_object_size_within(self, file_path: str, max_bytes: int) -> int:
        """Check the size of an uploaded object against ``max_bytes``.

        This is the authoritative upload limit: presigned PUTs cannot cap size,
        so callers must run it before reading or acting on a client upload.

        Returns:
            int: The object size in bytes.

        Raises:
            ValueError: If the object is missing or larger than ``max_bytes``.
        """
        size = await self.aget_object_size(file_path)
        if size is None:
            raise ValueError("Uploaded file not found in storage")
        if size > max_bytes:
            raise ValueError(
                f"Uploaded file is {size} bytes, which exceeds the "
                f"{max_bytes}-byte limit"
            )
        return size

    @abstractmethod
    async def adownload_file(self, source_path: str, local_path: str) -> bool:
        """Download a file from storage to local path.

        Args:
            source_path: Path to the file in storage
            local_path: Local path where file should be downloaded

        Returns:
            bool: True if file was downloaded successfully, False otherwise
        """
        pass

    @abstractmethod
    async def acopy_file(self, source_path: str, destination_path: str) -> bool:
        """Copy a file within storage (server-side copy).

        Args:
            source_path: Path to the source file
            destination_path: Path for the copied file

        Returns:
            bool: True if file was copied successfully, False otherwise
        """
        pass
