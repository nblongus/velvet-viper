"""OpenAI requests for the daily job. Check remote state before repeating a write."""

from openai import OpenAI
from openai.types.vector_stores import VectorStoreFile

from src.indexing.upload_state import Document
from src.indexing.vector_stores import STATIC, check_strategy, list_attachments
from src.retry import retry


def read_attachments(client: OpenAI, store_id: str) -> dict[str, VectorStoreFile]:
    return retry(lambda: list_attachments(client, store_id))


def find_uploaded_files(client: OpenAI) -> dict[str, str]:
    def read_all_pages():
        uploaded = {}
        for file in client.files.list(purpose="assistants", limit=100):
            if file.filename.startswith("vv-"):
                uploaded[file.filename] = file.id
        return uploaded

    return retry(read_all_pages)


def upload_document(client: OpenAI, document: Document) -> str:
    def upload():
        result = client.files.create(
            file=(document.remote_name, document.content, "text/markdown"),
            purpose="assistants",
        )
        return result.id

    # A timeout can mean the server saved the file but the reply was lost.
    def find_upload():
        return find_uploaded_files(client).get(document.remote_name)

    return retry(upload, recover=find_upload)


def detach_file(client: OpenAI, store_id: str, file_id: str) -> None:
    def detach():
        return client.vector_stores.files.delete(file_id, vector_store_id=store_id)

    def already_detached():
        if file_id not in read_attachments(client, store_id):
            return True
        return None

    # Never delete the original Files API object shared with vv-default.
    retry(detach, recover=already_detached)


def restore_attributes(
    client: OpenAI, store_id: str, original: VectorStoreFile, document: Document
) -> VectorStoreFile:
    files = client.vector_stores.files
    file_id = original.id
    expected = document.attributes()

    def update():
        return files.update(file_id, vector_store_id=store_id, attributes=expected)

    def check_update():
        file = retry(lambda: files.retrieve(file_id, vector_store_id=store_id))
        if file.attributes == expected:
            return file
        if file.attributes != original.attributes or file.status != "completed":
            raise RuntimeError(f"Unexpected metadata on {file_id}.")
        return None

    return retry(update, recover=check_update)


def attach_document(client: OpenAI, store_id: str, file_id: str, document: Document) -> VectorStoreFile:
    files = client.vector_stores.files

    def attach():
        return files.create(
            vector_store_id=store_id,
            file_id=file_id,
            attributes=document.attributes(),
            chunking_strategy=STATIC.settings(),
        )

    def find_attachment():
        return read_attachments(client, store_id).get(file_id)

    # Poll separately so a failed GET never repeats the POST.
    retry(attach, recover=find_attachment)
    return retry(lambda: files.poll(file_id, vector_store_id=store_id, max_wait_seconds=600))


def verify_version(file: VectorStoreFile, document: Document) -> None:
    if file.status != "completed":
        raise RuntimeError(f"Indexing {file.id} ended with status {file.status}.")
    if file.attributes != document.attributes():
        raise RuntimeError(f"Cannot verify metadata on {file.id}.")
    check_strategy(file, STATIC)
