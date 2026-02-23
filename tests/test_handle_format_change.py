"""
Standalone unit test for issue #3198: UniqueViolationError when OPENAI_BASE_URL
changes between proxy and official after DB was populated.

This test mocks the ORM/DB layer so it can run without PostgreSQL.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from letta.schemas.embedding_config import EmbeddingConfig
from letta.schemas.enums import ProviderCategory, ProviderType
from letta.schemas.llm_config import LLMConfig
from letta.schemas.providers import Provider as PydanticProvider
from letta.services.provider_manager import ProviderManager


class FakeProviderModelORM:
    """Fake ORM object that behaves like ProviderModelORM rows."""

    def __init__(self, handle, name, provider_id, organization_id, model_type,
                 model_endpoint_type="openai", max_context_window=128000,
                 embedding_dim=None, is_deleted=False, enabled=True,
                 display_name=None, supports_token_streaming=True,
                 supports_tool_calling=True):
        self.id = f"pm-fake-{name}-{model_type}"
        self.handle = handle
        self.name = name
        self.display_name = display_name or name
        self.provider_id = provider_id
        self.organization_id = organization_id
        self.model_type = model_type
        self.model_endpoint_type = model_endpoint_type
        self.max_context_window = max_context_window
        self.embedding_dim = embedding_dim
        self.is_deleted = is_deleted
        self.enabled = enabled
        self.supports_token_streaming = supports_token_streaming
        self.supports_tool_calling = supports_tool_calling

    async def delete_async(self, session):
        self.is_deleted = True

    async def update_async(self, session):
        pass

    async def create_async(self, session):
        pass

    def to_pydantic(self):
        return MagicMock(
            handle=self.handle,
            name=self.name,
            model_type=self.model_type,
            provider_id=self.provider_id,
        )


def build_provider(provider_id="prov-test-openai"):
    """Build a fake PydanticProvider."""
    return PydanticProvider(
        id=provider_id,
        name="openai",
        provider_type=ProviderType.openai,
        provider_category=ProviderCategory.base,
    )


def build_llm_models(handle_prefix, endpoint):
    """Build a list of LLMConfig with the given handle prefix."""
    models = ["gpt-4o", "o4-mini"]
    return [
        LLMConfig(
            model=name,
            model_endpoint_type="openai",
            model_endpoint=endpoint,
            context_window=128000,
            handle=f"{handle_prefix}/{name}",
            provider_name="openai",
            provider_category=ProviderCategory.base,
        )
        for name in models
    ]


def build_embedding_models(handle_prefix, endpoint):
    """Build a list of EmbeddingConfig with the given handle prefix."""
    return [
        EmbeddingConfig(
            embedding_model="text-embedding-3-small",
            embedding_endpoint_type="openai",
            embedding_endpoint=endpoint,
            embedding_dim=1536,
            embedding_chunk_size=300,
            handle=f"{handle_prefix}/text-embedding-3-small",
        ),
    ]


@pytest.mark.asyncio
async def test_sync_handle_change_proxy_to_official():
    """
    Simulate the exact scenario from issue #3198:
    1. DB has models with 'openai-proxy/...' handles
    2. Sync is called with 'openai/...' handles
    3. Verify: no UniqueViolationError, handles are updated in-place
    """
    provider = build_provider()
    provider_id = provider.id
    org_id = "org-test-123"

    # --- Existing DB state: models with proxy handles ---
    existing_rows = [
        FakeProviderModelORM(
            handle="openai-proxy/gpt-4o", name="gpt-4o",
            provider_id=provider_id, organization_id=org_id,
            model_type="llm",
        ),
        FakeProviderModelORM(
            handle="openai-proxy/o4-mini", name="o4-mini",
            provider_id=provider_id, organization_id=org_id,
            model_type="llm",
        ),
        FakeProviderModelORM(
            handle="openai-proxy/text-embedding-3-small",
            name="text-embedding-3-small",
            provider_id=provider_id, organization_id=org_id,
            model_type="embedding", embedding_dim=1536,
        ),
    ]

    # --- Incoming models: official handles ---
    llm_models = build_llm_models("openai", "https://api.openai.com/v1")
    embedding_models = build_embedding_models("openai", "https://api.openai.com/v1")

    # Track what happens to each row
    deleted_handles = []
    updated_rows = []
    created_rows = []

    original_delete = FakeProviderModelORM.delete_async
    original_update = FakeProviderModelORM.update_async
    original_create = FakeProviderModelORM.create_async

    async def tracking_delete(self, session):
        deleted_handles.append(self.handle)
        await original_delete(self, session)

    async def tracking_update(self, session):
        updated_rows.append({"handle": self.handle, "name": self.name})
        await original_update(self, session)

    async def tracking_create(self, session):
        created_rows.append({"handle": self.handle, "name": self.name})
        await original_create(self, session)

    FakeProviderModelORM.delete_async = tracking_delete
    FakeProviderModelORM.update_async = tracking_update
    FakeProviderModelORM.create_async = tracking_create

    # --- Build the mock for list_async ---
    # This needs to match the various lookup patterns used by sync_provider_models_async
    call_count = {"n": 0}

    async def mock_list_async(db_session, limit=None, check_is_deleted=True, **kwargs):
        """
        Simulate ProviderModelORM.list_async behavior.
        Returns rows from existing_rows that match the given kwargs.
        """
        results = []
        for row in existing_rows:
            if row.is_deleted and check_is_deleted:
                continue
            match = True
            for key, value in kwargs.items():
                if getattr(row, key, None) != value:
                    match = False
                    break
            if match:
                results.append(row)
        if limit:
            results = results[:limit]
        return results

    # Mock the async session and ORM
    mock_session = AsyncMock()
    mock_session.commit = AsyncMock()
    mock_session.rollback = AsyncMock()
    mock_session.execute = AsyncMock(return_value=MagicMock(scalars=MagicMock(return_value=MagicMock(all=MagicMock(return_value=existing_rows)))))

    mock_context = AsyncMock()
    mock_context.__aenter__ = AsyncMock(return_value=mock_session)
    mock_context.__aexit__ = AsyncMock(return_value=False)

    pm = ProviderManager()

    with patch("letta.services.provider_manager.db_registry") as mock_db_reg, \
         patch("letta.services.provider_manager.ProviderModelORM") as MockORM:

        mock_db_reg.async_session.return_value = mock_context

        # For the initial fetch of existing models (org_id is not None path)
        MockORM.list_async = AsyncMock(side_effect=mock_list_async)

        # For the select() path (org_id is None) — not used in this test
        MockORM.is_deleted = MagicMock()
        MockORM.provider_id = MagicMock()
        MockORM.organization_id = MagicMock()

        await pm.sync_provider_models_async(
            provider=provider,
            llm_models=llm_models,
            embedding_models=embedding_models,
            organization_id=org_id,
        )

    # Restore
    FakeProviderModelORM.delete_async = original_delete
    FakeProviderModelORM.update_async = original_update
    FakeProviderModelORM.create_async = original_create

    # --- Assertions ---
    # 1. No models should have been deleted (name still matches incoming)
    assert len(deleted_handles) == 0, f"Models were incorrectly deleted: {deleted_handles}"

    # 2. Existing models should have their handles updated
    updated_handle_values = [r["handle"] for r in updated_rows]
    assert "openai/gpt-4o" in updated_handle_values, f"gpt-4o handle not updated: {updated_rows}"
    assert "openai/o4-mini" in updated_handle_values, f"o4-mini handle not updated: {updated_rows}"
    assert "openai/text-embedding-3-small" in updated_handle_values, f"embedding handle not updated: {updated_rows}"

    # 3. No new models should have been created (they were updated instead)
    assert len(created_rows) == 0, f"New rows were incorrectly created: {created_rows}"

    # 4. Verify the actual handle values on the fake rows were mutated
    for row in existing_rows:
        assert not row.handle.startswith("openai-proxy/"), \
            f"Row {row.name} still has old proxy handle: {row.handle}"

    print("PASS: proxy -> official handle change works correctly")


@pytest.mark.asyncio
async def test_sync_handle_change_official_to_proxy():
    """
    Reverse direction: DB has 'openai/...' handles, sync with 'openai-proxy/...'
    """
    provider = build_provider()
    provider_id = provider.id
    org_id = "org-test-456"

    existing_rows = [
        FakeProviderModelORM(
            handle="openai/gpt-4o", name="gpt-4o",
            provider_id=provider_id, organization_id=org_id,
            model_type="llm",
        ),
        FakeProviderModelORM(
            handle="openai/text-embedding-3-small",
            name="text-embedding-3-small",
            provider_id=provider_id, organization_id=org_id,
            model_type="embedding", embedding_dim=1536,
        ),
    ]

    llm_models = build_llm_models("openai-proxy", "https://my-proxy.example.com/v1")
    # Only keep gpt-4o for simplicity
    llm_models = [m for m in llm_models if m.model == "gpt-4o"]

    embedding_models = build_embedding_models("openai-proxy", "https://my-proxy.example.com/v1")

    deleted_handles = []
    updated_rows = []
    created_rows = []

    original_delete = FakeProviderModelORM.delete_async
    original_update = FakeProviderModelORM.update_async
    original_create = FakeProviderModelORM.create_async

    async def tracking_delete(self, session):
        deleted_handles.append(self.handle)
        self.is_deleted = True

    async def tracking_update(self, session):
        updated_rows.append({"handle": self.handle, "name": self.name})

    async def tracking_create(self, session):
        created_rows.append({"handle": self.handle, "name": self.name})

    FakeProviderModelORM.delete_async = tracking_delete
    FakeProviderModelORM.update_async = tracking_update
    FakeProviderModelORM.create_async = tracking_create

    async def mock_list_async(db_session, limit=None, check_is_deleted=True, **kwargs):
        results = []
        for row in existing_rows:
            if row.is_deleted and check_is_deleted:
                continue
            match = True
            for key, value in kwargs.items():
                if getattr(row, key, None) != value:
                    match = False
                    break
            if match:
                results.append(row)
        if limit:
            results = results[:limit]
        return results

    mock_session = AsyncMock()
    mock_session.commit = AsyncMock()
    mock_session.rollback = AsyncMock()
    mock_session.execute = AsyncMock(return_value=MagicMock(scalars=MagicMock(return_value=MagicMock(all=MagicMock(return_value=existing_rows)))))

    mock_context = AsyncMock()
    mock_context.__aenter__ = AsyncMock(return_value=mock_session)
    mock_context.__aexit__ = AsyncMock(return_value=False)

    pm = ProviderManager()

    with patch("letta.services.provider_manager.db_registry") as mock_db_reg, \
         patch("letta.services.provider_manager.ProviderModelORM") as MockORM:

        mock_db_reg.async_session.return_value = mock_context
        MockORM.list_async = AsyncMock(side_effect=mock_list_async)
        MockORM.is_deleted = MagicMock()
        MockORM.provider_id = MagicMock()
        MockORM.organization_id = MagicMock()

        await pm.sync_provider_models_async(
            provider=provider,
            llm_models=llm_models,
            embedding_models=embedding_models,
            organization_id=org_id,
        )

    FakeProviderModelORM.delete_async = original_delete
    FakeProviderModelORM.update_async = original_update
    FakeProviderModelORM.create_async = original_create

    # The o4-mini model was in existing but NOT in incoming → should be deleted
    # (it's not a name match since incoming only has gpt-4o)
    # But gpt-4o and text-embedding-3-small should be updated, not deleted
    updated_handle_values = [r["handle"] for r in updated_rows]
    assert "openai-proxy/gpt-4o" in updated_handle_values
    assert "openai-proxy/text-embedding-3-small" in updated_handle_values

    # No new rows should be created
    assert len(created_rows) == 0, f"Unexpected creates: {created_rows}"

    # Verify the row handles were actually changed
    gpt4o_row = [r for r in existing_rows if r.name == "gpt-4o"][0]
    emb_row = [r for r in existing_rows if r.name == "text-embedding-3-small"][0]
    assert gpt4o_row.handle == "openai-proxy/gpt-4o"
    assert emb_row.handle == "openai-proxy/text-embedding-3-small"

    print("PASS: official -> proxy handle change works correctly")


@pytest.mark.asyncio
async def test_sync_no_change_is_noop():
    """
    When handles haven't changed, nothing should be deleted or created.
    """
    provider = build_provider()
    provider_id = provider.id
    org_id = "org-test-789"

    existing_rows = [
        FakeProviderModelORM(
            handle="openai/gpt-4o", name="gpt-4o",
            provider_id=provider_id, organization_id=org_id,
            model_type="llm",
        ),
    ]

    llm_models = build_llm_models("openai", "https://api.openai.com/v1")
    llm_models = [m for m in llm_models if m.model == "gpt-4o"]
    embedding_models = []

    deleted_handles = []
    created_rows = []

    original_delete = FakeProviderModelORM.delete_async
    original_create = FakeProviderModelORM.create_async

    async def tracking_delete(self, session):
        deleted_handles.append(self.handle)
        self.is_deleted = True

    async def tracking_create(self, session):
        created_rows.append({"handle": self.handle, "name": self.name})

    FakeProviderModelORM.delete_async = tracking_delete
    FakeProviderModelORM.create_async = tracking_create

    async def mock_list_async(db_session, limit=None, check_is_deleted=True, **kwargs):
        results = []
        for row in existing_rows:
            if row.is_deleted and check_is_deleted:
                continue
            match = True
            for key, value in kwargs.items():
                if getattr(row, key, None) != value:
                    match = False
                    break
            if match:
                results.append(row)
        if limit:
            results = results[:limit]
        return results

    mock_session = AsyncMock()
    mock_session.commit = AsyncMock()
    mock_session.rollback = AsyncMock()
    mock_session.execute = AsyncMock(return_value=MagicMock(scalars=MagicMock(return_value=MagicMock(all=MagicMock(return_value=existing_rows)))))

    mock_context = AsyncMock()
    mock_context.__aenter__ = AsyncMock(return_value=mock_session)
    mock_context.__aexit__ = AsyncMock(return_value=False)

    pm = ProviderManager()

    with patch("letta.services.provider_manager.db_registry") as mock_db_reg, \
         patch("letta.services.provider_manager.ProviderModelORM") as MockORM:

        mock_db_reg.async_session.return_value = mock_context
        MockORM.list_async = AsyncMock(side_effect=mock_list_async)
        MockORM.is_deleted = MagicMock()
        MockORM.provider_id = MagicMock()
        MockORM.organization_id = MagicMock()

        await pm.sync_provider_models_async(
            provider=provider,
            llm_models=llm_models,
            embedding_models=embedding_models,
            organization_id=org_id,
        )

    FakeProviderModelORM.delete_async = original_delete
    FakeProviderModelORM.create_async = original_create

    # No deletions, no creations when handles match
    assert len(deleted_handles) == 0, f"Unexpected deletes: {deleted_handles}"
    assert len(created_rows) == 0, f"Unexpected creates: {created_rows}"

    # Handle should remain unchanged
    assert existing_rows[0].handle == "openai/gpt-4o"

    print("PASS: no-change sync is a noop")


if __name__ == "__main__":
    asyncio.run(test_sync_handle_change_proxy_to_official())
    asyncio.run(test_sync_handle_change_official_to_proxy())
    asyncio.run(test_sync_no_change_is_noop())
    print("\nAll tests passed!")
