import hashlib
import json
import wave
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from api.services.configuration.registry import ServiceProviders
from api.services.livekit import worker
from api.services.workflow.dto import ReactFlowDTO
from api.services.workflow.workflow_graph import WorkflowGraph


def _workflow_with_kb() -> WorkflowGraph:
    return WorkflowGraph(
        ReactFlowDTO.model_validate(
            {
                "nodes": [
                    {
                        "id": "start",
                        "type": "startCall",
                        "position": {"x": 0, "y": 0},
                        "data": {
                            "name": "Start",
                            "prompt": "You are helping {{customer_name}}.",
                            "is_start": True,
                            "allow_interrupt": True,
                            "add_global_prompt": False,
                            "document_uuids": ["doc-123"],
                        },
                    },
                    {
                        "id": "end",
                        "type": "endCall",
                        "position": {"x": 0, "y": 200},
                        "data": {
                            "name": "End",
                            "prompt": "Say goodbye.",
                            "is_end": True,
                            "add_global_prompt": False,
                        },
                    },
                ],
                "edges": [
                    {
                        "id": "start-end",
                        "source": "start",
                        "target": "end",
                        "data": {"label": "End", "condition": "End the call"},
                    }
                ],
            }
        )
    )


def _workflow_without_greeting() -> WorkflowGraph:
    return WorkflowGraph(
        ReactFlowDTO.model_validate(
            {
                "nodes": [
                    {
                        "id": "start",
                        "type": "startCall",
                        "position": {"x": 0, "y": 0},
                        "data": {
                            "name": "Start",
                            "prompt": "You are a concise assistant.",
                            "is_start": True,
                            "allow_interrupt": True,
                            "add_global_prompt": False,
                        },
                    }
                ],
                "edges": [],
            }
        )
    )


def _workflow_with_start_auto_advance() -> WorkflowGraph:
    return WorkflowGraph(
        ReactFlowDTO.model_validate(
            {
                "nodes": [
                    {
                        "id": "start",
                        "type": "startCall",
                        "position": {"x": 0, "y": 0},
                        "data": {
                            "name": "Start",
                            "prompt": "Say exactly in Telugu: Hello.",
                            "is_start": True,
                            "allow_interrupt": True,
                            "add_global_prompt": False,
                        },
                    },
                    {
                        "id": "main",
                        "type": "agentNode",
                        "position": {"x": 0, "y": 200},
                        "data": {
                            "name": "Main",
                            "prompt": "Main scheme facts are available here.",
                            "allow_interrupt": True,
                            "add_global_prompt": False,
                        },
                    },
                    {
                        "id": "end",
                        "type": "endCall",
                        "position": {"x": 0, "y": 400},
                        "data": {
                            "name": "End",
                            "prompt": "Say goodbye.",
                            "is_end": True,
                            "add_global_prompt": False,
                        },
                    },
                ],
                "edges": [
                    {
                        "id": "start-main",
                        "source": "start",
                        "target": "main",
                        "data": {
                            "label": "Move to Main",
                            "condition": "Use after the greeting.",
                        },
                    },
                    {
                        "id": "start-end",
                        "source": "start",
                        "target": "end",
                        "data": {"label": "End", "condition": "End the call"},
                    },
                    {
                        "id": "main-end",
                        "source": "main",
                        "target": "end",
                        "data": {"label": "End", "condition": "End the call"},
                    },
                ],
            }
        )
    )


def _job_context():
    return SimpleNamespace(
        room=SimpleNamespace(
            local_participant=SimpleNamespace(publish_data=Mock()),
        ),
        shutdown=Mock(),
    )


def test_livekit_prompt_includes_kb_grounding_instruction():
    graph = _workflow_with_kb()
    start_node = graph.nodes[graph.start_node_id]

    prompt = worker._compose_system_prompt(
        node=start_node,
        workflow=graph,
        call_context_vars={"customer_name": "Asha"},
    )

    assert "You are helping Asha." in prompt
    assert "KNOWLEDGE BASE GROUNDING" in prompt
    assert "Do not invent facts" in prompt


@pytest.mark.asyncio
async def test_livekit_kb_tool_uses_node_documents_and_embedding_settings(monkeypatch):
    graph = _workflow_with_kb()
    agent = worker.LiveKitWorkflowAgent(
        ctx=_job_context(),
        workflow=graph,
        workflow_run_id=17,
        organization_id=9,
        call_context_vars={"customer_name": "Asha"},
        embeddings_api_key="embed-key",
        embeddings_provider=ServiceProviders.GOOGLE.value,
        embeddings_model="gemini-embedding-001",
        embeddings_base_url=None,
    )
    start_node = graph.nodes[graph.start_node_id]
    tools = agent._tools_for_node(start_node)
    kb_tool = next(tool for tool in tools if tool.id == "retrieve_from_knowledge_base")

    calls = {}

    async def fake_retrieve(**kwargs):
        calls.update(kwargs)
        return {
            "chunks": [{"text": "grounded"}],
            "query": kwargs["query"],
            "total_results": 1,
        }

    monkeypatch.setattr(worker, "retrieve_from_knowledge_base", fake_retrieve)

    result = await kb_tool({"query": "What does the uploaded document say?"})

    assert result["chunks"][0]["text"] == "grounded"
    assert calls == {
        "query": "What does the uploaded document say?",
        "organization_id": 9,
        "document_uuids": ["doc-123"],
        "limit": 3,
        "embeddings_api_key": "embed-key",
        "embeddings_provider": ServiceProviders.GOOGLE.value,
        "embeddings_model": "gemini-embedding-001",
        "embeddings_base_url": None,
    }


def test_livekit_text_google_session_uses_low_latency_model_settings(monkeypatch):
    captured = {}

    class FakeLLM:
        def __init__(self, **kwargs):
            captured["llm"] = kwargs

    class FakeSTT:
        def __init__(self, **kwargs):
            captured["stt"] = kwargs

    class FakeTTS:
        def __init__(self, **kwargs):
            captured["tts"] = kwargs

    class FakeSession:
        def __init__(self, **kwargs):
            captured["session"] = kwargs

    monkeypatch.setattr(worker.google, "LLM", FakeLLM)
    monkeypatch.setattr(worker.google, "STT", FakeSTT)
    monkeypatch.setattr(worker.google, "TTS", FakeTTS)
    monkeypatch.setattr(worker, "AgentSession", FakeSession)

    user_config = SimpleNamespace(
        is_realtime=False,
        realtime=None,
        llm=SimpleNamespace(
            provider=ServiceProviders.GOOGLE.value,
            model="gemini-2.5-flash",
            api_key="llm-key",
        ),
        stt=SimpleNamespace(
            provider=ServiceProviders.GOOGLE.value,
            model="chirp",
            language="en-US",
        ),
        tts=SimpleNamespace(
            provider=ServiceProviders.GOOGLE.value,
            model="gemini-2.5-flash-tts",
            voice="Kore",
            language="en-US",
        ),
    )

    worker._create_session(user_config, vad="vad")

    assert captured["llm"]["temperature"] == 0.1
    assert captured["llm"]["thinking_config"] == {"thinking_budget": 0}
    assert captured["session"]["turn_handling"]["endpointing"]["max_delay"] == 0.75
    assert (
        captured["session"]["turn_handling"]["preemptive_generation"]["enabled"] is True
    )


def test_livekit_google_realtime_session_uses_local_vad_turn_detection(monkeypatch):
    captured = {}

    class FakeRealtimeModel:
        def __init__(self, **kwargs):
            captured["llm"] = kwargs

    class FakeSession:
        def __init__(self, **kwargs):
            captured["session"] = kwargs

    monkeypatch.setattr(
        worker.google.beta.realtime,
        "RealtimeModel",
        FakeRealtimeModel,
    )
    monkeypatch.setattr(worker, "AgentSession", FakeSession)

    user_config = SimpleNamespace(
        is_realtime=True,
        realtime=SimpleNamespace(
            provider=ServiceProviders.GOOGLE_REALTIME.value,
            model="gemini-2.5-flash-native-audio-preview-12-2025",
            voice="Kore",
            language="te-IN",
            api_key="realtime-key",
        ),
        llm=None,
        stt=None,
        tts=None,
    )

    worker._create_session(user_config, vad="vad")

    realtime_input_config = captured["llm"]["realtime_input_config"]
    assert realtime_input_config.automatic_activity_detection.disabled is True
    assert captured["session"]["turn_handling"]["turn_detection"] == "vad"


def test_livekit_google_31_realtime_uses_server_turn_detection(monkeypatch):
    captured = {}

    class FakeRealtimeModel:
        def __init__(self, **kwargs):
            captured["llm"] = kwargs

    class FakeSession:
        def __init__(self, **kwargs):
            captured["session"] = kwargs

    monkeypatch.setattr(
        worker.google.beta.realtime,
        "RealtimeModel",
        FakeRealtimeModel,
    )
    monkeypatch.setattr(worker, "AgentSession", FakeSession)

    user_config = SimpleNamespace(
        is_realtime=True,
        realtime=SimpleNamespace(
            provider=ServiceProviders.GOOGLE_REALTIME.value,
            model="gemini-3.1-flash-live-preview",
            voice="Kore",
            language="te-IN",
            api_key="realtime-key",
        ),
        llm=None,
        stt=None,
        tts=None,
    )

    worker._create_session(user_config, vad="vad")

    realtime_input_config = captured["llm"]["realtime_input_config"]
    automatic_detection = realtime_input_config.automatic_activity_detection
    assert automatic_detection.disabled is False
    assert (
        automatic_detection.start_of_speech_sensitivity
        == worker.genai_types.StartSensitivity.START_SENSITIVITY_LOW
    )
    assert (
        automatic_detection.end_of_speech_sensitivity
        == worker.genai_types.EndSensitivity.END_SENSITIVITY_LOW
    )
    assert (
        automatic_detection.silence_duration_ms
        == worker.GEMINI_SERVER_VAD_SILENCE_DURATION_MS
    )
    assert (
        realtime_input_config.activity_handling
        == worker.genai_types.ActivityHandling.NO_INTERRUPTION
    )
    assert captured["session"]["turn_handling"]["turn_detection"] == "realtime_llm"
    assert captured["session"]["turn_handling"]["interruption"]["enabled"] is True
    assert (
        captured["session"]["turn_handling"]["interruption"]["min_words"]
        == worker.FAST_INTERRUPTION_MIN_WORDS
    )
    assert (
        captured["session"]["turn_handling"]["preemptive_generation"]["enabled"]
        is False
    )


def test_livekit_fast_profile_uses_noise_resistant_google_31_turn_taking(monkeypatch):
    captured = {}

    class FakeRealtimeModel:
        def __init__(self, **kwargs):
            captured["llm"] = kwargs

    class FakeSession:
        def __init__(self, **kwargs):
            captured["session"] = kwargs

    monkeypatch.setattr(
        worker.google.beta.realtime,
        "RealtimeModel",
        FakeRealtimeModel,
    )
    monkeypatch.setattr(worker, "AgentSession", FakeSession)

    user_config = SimpleNamespace(
        is_realtime=True,
        realtime=SimpleNamespace(
            provider=ServiceProviders.GOOGLE_REALTIME.value,
            model="gemini-3.1-flash-live-preview",
            voice="Kore",
            language="te-IN",
            api_key="realtime-key",
        ),
        llm=None,
        stt=None,
        tts=None,
    )

    worker._create_session(
        user_config,
        vad="vad",
        latency_profile="realtime_telugu_primary_fast_close_v4",
    )

    realtime_input_config = captured["llm"]["realtime_input_config"]
    automatic_detection = realtime_input_config.automatic_activity_detection
    assert (
        automatic_detection.prefix_padding_ms
        == worker.FAST_GEMINI_SERVER_VAD_PREFIX_PADDING_MS
    )
    assert (
        automatic_detection.silence_duration_ms
        == worker.FAST_GEMINI_SERVER_VAD_SILENCE_DURATION_MS
    )
    assert captured["llm"]["temperature"] == 0.0
    assert "max_output_tokens" not in captured["llm"]
    assert (
        captured["llm"]["tool_response_scheduling"]
        == worker.genai_types.FunctionResponseScheduling.INTERRUPT
    )
    turn_handling = captured["session"]["turn_handling"]
    assert turn_handling["endpointing"]["max_delay"] == (
        worker.FAST_ENDPOINTING_MAX_DELAY_SECONDS
    )
    assert turn_handling["interruption"]["enabled"] is True
    assert (
        turn_handling["interruption"]["min_words"] == worker.FAST_INTERRUPTION_MIN_WORDS
    )
    assert turn_handling["preemptive_generation"]["enabled"] is False


def test_livekit_google_31_realtime_say_text_allows_interruptions(monkeypatch):
    graph = _workflow_without_greeting()
    agent = worker.LiveKitWorkflowAgent(
        ctx=_job_context(),
        workflow=graph,
        workflow_run_id=17,
        organization_id=9,
        call_context_vars={},
        uses_realtime=True,
        realtime_generate_reply_supported=False,
    )
    captured = {}

    class FakeSession:
        def say(self, text, **kwargs):
            captured["text"] = text
            captured["kwargs"] = kwargs
            return "speech"

    monkeypatch.setattr(
        worker.LiveKitWorkflowAgent,
        "session",
        property(lambda self: FakeSession()),
    )

    result = agent._say_text("hello", allow_interruptions=False)

    assert result == "speech"
    assert captured == {
        "text": "hello",
        "kwargs": {
            "allow_interruptions": True,
            "add_to_chat_ctx": True,
        },
    }


@pytest.mark.asyncio
async def test_livekit_feedback_persistence_is_buffered(monkeypatch):
    graph = _workflow_without_greeting()
    agent = worker.LiveKitWorkflowAgent(
        ctx=_job_context(),
        workflow=graph,
        workflow_run_id=17,
        organization_id=9,
        call_context_vars={},
    )
    persisted = []

    async def fake_get_workflow_run_by_id(run_id):
        return SimpleNamespace(logs={"realtime_feedback_events": [{"type": "old"}]})

    async def fake_update_workflow_run(run_id, **kwargs):
        persisted.append((run_id, kwargs))

    monkeypatch.setattr(
        worker.db_client,
        "get_workflow_run_by_id",
        fake_get_workflow_run_by_id,
    )
    monkeypatch.setattr(
        worker.db_client,
        "update_workflow_run",
        fake_update_workflow_run,
    )

    message = {"type": "rtf-bot-text", "payload": {"text": "hi"}}
    await agent._emit_feedback_now(message)

    assert persisted == []
    await agent.flush_feedback()

    assert persisted == [
        (
            17,
            {
                "logs": {
                    "realtime_feedback_events": [
                        {"type": "old"},
                        message,
                    ]
                }
            },
        )
    ]
    if agent._feedback_flush_task:
        agent._feedback_flush_task.cancel()


def test_livekit_message_metrics_payload_keeps_latency_numbers():
    item = SimpleNamespace(
        metrics={
            "e2e_latency": 0.12345,
            "llm_node_ttft": 0.02,
            "ignored": 7,
            "playback_latency": "slow",
        }
    )

    assert worker._message_metrics_payload(item) == {
        "e2e_latency": 0.1235,
        "llm_node_ttft": 0.02,
    }


def test_livekit_usage_info_serializes_session_usage():
    session_usage = SimpleNamespace(
        model_usage=[
            SimpleNamespace(
                type="llm_usage",
                provider="google_realtime",
                model="gemini-3.1-flash-live-preview",
                input_tokens=1200,
                input_cached_tokens=100,
                input_audio_tokens=900,
                input_cached_audio_tokens=80,
                input_text_tokens=300,
                input_cached_text_tokens=20,
                output_tokens=240,
                output_audio_tokens=200,
                output_text_tokens=40,
                session_duration=31.5,
            ),
            SimpleNamespace(
                type="tts_usage",
                provider="google",
                model="gemini-2.5-flash-preview-tts",
                characters_count=42,
            ),
            SimpleNamespace(
                type="stt_usage",
                provider="google",
                model="chirp",
                audio_duration=12.5,
            ),
        ]
    )

    usage_info = worker._livekit_usage_info(session_usage, 33)

    llm_usage = next(iter(usage_info["llm"].values()))
    assert usage_info["call_duration_seconds"] == 33
    assert llm_usage["prompt_tokens"] == 1200
    assert llm_usage["completion_tokens"] == 240
    assert llm_usage["cache_read_input_tokens"] == 100
    assert llm_usage["input_audio_tokens"] == 900
    assert llm_usage["output_audio_tokens"] == 200
    assert next(iter(usage_info["tts"].values())) == 42
    assert next(iter(usage_info["stt"].values())) == 12.5


@pytest.mark.asyncio
async def test_livekit_finalize_persists_usage_and_calculates_cost(monkeypatch):
    monkeypatch.setattr(worker.time, "monotonic", lambda: 112.9)
    updates = []
    events = []
    completed_run = SimpleNamespace(
        created_at=datetime(2026, 5, 31, 7, 0, tzinfo=timezone.utc),
        initial_context={"caller_number": "+9170", "called_number": "+9180"},
        gathered_context={},
        cost_info={"call_duration_seconds": 12},
        recording_url=None,
        logs={},
    )

    async def fake_update_workflow_run(run_id, **kwargs):
        updates.append((run_id, kwargs))
        return completed_run

    monkeypatch.setattr(
        worker.db_client,
        "get_workflow_run_by_id",
        AsyncMock(
            side_effect=[
                SimpleNamespace(cost_info={"call_id": "SCL_1"}),
            ]
        ),
    )
    monkeypatch.setattr(
        worker.db_client, "update_workflow_run", fake_update_workflow_run
    )

    async def fake_calculate_cost(run_id):
        events.append("cost")

    calculate_cost = AsyncMock(side_effect=fake_calculate_cost)
    monkeypatch.setattr(worker, "_calculate_livekit_workflow_run_cost", calculate_cost)
    session = SimpleNamespace(
        history=SimpleNamespace(to_dict=lambda: {"items": []}),
        usage=SimpleNamespace(model_usage=[]),
    )
    agent = SimpleNamespace(
        _started_at=100,
        stop_recording=AsyncMock(return_value=None),
    )

    await worker._finalize_livekit_workflow_run(
        workflow_run_id=41,
        session=session,
        agent=agent,
        room_name="vak-wf-1",
        reason="test complete",
    )

    first_update = updates[0][1]
    assert first_update["usage_info"]["call_duration_seconds"] == 12
    assert first_update["cost_info"] == {
        "call_id": "SCL_1",
        "call_duration_seconds": 12,
    }
    calculate_cost.assert_awaited_once_with(41)
    assert events == ["cost"]


def test_livekit_recording_key_uses_default_inbound_prefix():
    key = worker.post_call._recording_key(
        "vak-wf-1-_+15555550123",
        58,
        worker.post_call.DEFAULT_RECORDING_PREFIX,
    )

    assert key.startswith("VAK-VOICE-INBOUND/58-vak-wf-1-_")
    assert key.endswith(".mp3")


def test_livekit_recording_url_resolves_to_default_object_key(monkeypatch):
    monkeypatch.setenv(
        worker.post_call.RECORDINGS_PUBLIC_BASE_ENV,
        "https://recordings.example.test",
    )
    key = (
        "VAK-VOICE-INBOUND/60-vak-wf-1-__15555550123_fJ5iwepdr987-20260531T075345Z.mp3"
    )
    url = f"https://recordings.example.test/{key}"

    assert worker.post_call.recording_object_key_from_url_or_key(url) == key
    assert worker.post_call.workflow_run_id_from_recording_key(key) == 60


def test_livekit_professional_persona_does_not_prompt_casual_phrases():
    casual_examples = [
        "Namaskaram ji",
        "ji",
        "all the best",
        "good luck",
        "babu",
        "amma",
        "dear",
        "friendly woman",
        "warm, sweet",
        "sweet",
        "Ey ante",
        "Bagunte",
        "Aage ela",
        "Lede...",
    ]
    prompt = worker.FAST_RESPONSE_INSTRUCTIONS

    assert "professional voice assistant" in prompt
    assert "Do not ask for OTPs" in prompt
    assert "Do not promise messages" in prompt
    # The generic low-latency persona must stay tenant-neutral: deployment- and
    # language-specific lead-capture details belong to the opt-in lead block.
    assert "Required tracking fields" not in prompt
    assert "record_lead_details" not in prompt
    assert "saar" not in prompt.lower()
    for term in casual_examples:
        assert term.lower() not in prompt.lower()


@pytest.mark.asyncio
async def test_livekit_google_31_realtime_opening_uses_tts_fallback(monkeypatch):
    graph = _workflow_without_greeting()
    agent = worker.LiveKitWorkflowAgent(
        ctx=_job_context(),
        workflow=graph,
        workflow_run_id=17,
        organization_id=9,
        call_context_vars={},
        uses_realtime=True,
        realtime_generate_reply_supported=False,
        realtime_tool_choice_supported=False,
        realtime_exact_speech_uses_tts=True,
        tts_api_key="google-api-key",
    )
    spoken = {}

    async def fake_speak_opening(text, *, allow_interruptions=True, prefer_tts=False):
        spoken["text"] = text
        spoken["allow_interruptions"] = allow_interruptions
        return _FakeSpeechHandle(chat_items=[text])

    async def fake_record_node_transition(node, previous_node):
        spoken["node"] = node.id
        spoken["previous_node"] = previous_node

    monkeypatch.setattr(agent, "_speak_opening", fake_speak_opening)
    monkeypatch.setattr(agent, "_record_node_transition", fake_record_node_transition)

    await agent.start_opening()

    assert spoken["text"] == worker.DEFAULT_OPENING
    assert "ji" not in spoken["text"].lower()
    assert spoken["text"].startswith("Hello, this is your VAK assistant.")
    assert spoken["allow_interruptions"] is False
    assert spoken["node"] == "start"


@pytest.mark.asyncio
async def test_livekit_google_31_realtime_end_node_uses_exact_tts_fallback(
    monkeypatch,
):
    graph = _workflow_with_start_auto_advance()
    ctx = _job_context()
    agent = worker.LiveKitWorkflowAgent(
        ctx=ctx,
        workflow=graph,
        workflow_run_id=17,
        organization_id=9,
        call_context_vars={},
        uses_realtime=True,
        realtime_generate_reply_supported=False,
        realtime_tool_choice_supported=False,
        realtime_exact_speech_uses_tts=True,
        tts_api_key="google-api-key",
    )
    spoken = {}
    emitted = []

    class FakeSession:
        def generate_reply(self, **kwargs):
            raise AssertionError("Gemini 3.1 realtime must not call generate_reply")

    class FakeSpeech:
        async def wait_for_playout(self):
            spoken["waited"] = True

    async def fake_speak_text(text, *, allow_interruptions=True):
        spoken["text"] = text
        spoken["allow_interruptions"] = allow_interruptions
        return FakeSpeech()

    async def fake_emit_feedback_now(message):
        emitted.append(message)

    async def fake_shutdown_call(reason):
        spoken["shutdown_reason"] = reason

    monkeypatch.setattr(
        worker.LiveKitWorkflowAgent,
        "session",
        property(lambda self: FakeSession()),
    )
    monkeypatch.setattr(agent, "_speak_text", fake_speak_text)
    monkeypatch.setattr(agent, "_emit_feedback_now", fake_emit_feedback_now)
    monkeypatch.setattr(agent, "_shutdown_call", fake_shutdown_call)

    await agent._complete_end_node(graph.nodes["end"])

    assert spoken["text"] == worker.DEFAULT_END_CALL_TEXT
    assert spoken["allow_interruptions"] is graph.nodes["end"].allow_interrupt
    assert spoken["waited"] is True
    assert emitted[-1]["type"] == "rtf-run-completed"
    assert spoken["shutdown_reason"] == "workflow reached end node"


@pytest.mark.asyncio
async def test_livekit_realtime_opening_prefers_cached_live_audio(monkeypatch):
    graph = _workflow_without_greeting()
    agent = worker.LiveKitWorkflowAgent(
        ctx=_job_context(),
        workflow=graph,
        workflow_run_id=17,
        organization_id=9,
        call_context_vars={},
        uses_realtime=True,
        realtime_generate_reply_supported=False,
        realtime_exact_speech_uses_tts=True,
        tts_api_key="google-api-key",
        opening_model="gemini-3.1-flash-live-preview",
        tts_voice="Kore",
        tts_language="te-IN",
    )
    captured = {}
    live_opening_call = {}

    async def fake_live_opening_audio_path(**kwargs):
        live_opening_call.update(kwargs)
        return Path("opening.wav")

    monkeypatch.setattr(
        worker,
        "_live_opening_audio_path",
        fake_live_opening_audio_path,
    )
    monkeypatch.setattr(worker, "_wav_audio_frames", lambda path: "audio-frames")

    def fake_say_text(text, *, allow_interruptions=True, audio=None):
        captured["text"] = text
        captured["allow_interruptions"] = allow_interruptions
        captured["audio"] = audio
        return "speech"

    monkeypatch.setattr(agent, "_say_text", fake_say_text)

    greeting = "\u0c28\u0c2e\u0c38\u0c4d\u0c15\u0c3e\u0c30\u0c02"
    result = await agent._speak_opening(greeting, allow_interruptions=False)

    assert result == "speech"
    assert live_opening_call == {
        "api_key": "google-api-key",
        "model": "gemini-3.1-flash-live-preview",
        "voice": "Kore",
        "language": "te-IN",
        "text": greeting,
    }
    assert captured == {
        "text": greeting,
        "allow_interruptions": False,
        "audio": "audio-frames",
    }


@pytest.mark.asyncio
async def test_livekit_realtime_opening_cache_failure_records_fallback(monkeypatch):
    graph = _workflow_without_greeting()
    agent = worker.LiveKitWorkflowAgent(
        ctx=_job_context(),
        workflow=graph,
        workflow_run_id=17,
        organization_id=9,
        call_context_vars={},
        uses_realtime=True,
        realtime_generate_reply_supported=False,
        realtime_exact_speech_uses_tts=True,
        tts_api_key="google-api-key",
        opening_model="gemini-3.1-flash-live-preview",
        tts_voice="Kore",
        tts_language="en",
    )
    captured = {}
    persisted = AsyncMock()

    async def fail_live_opening_audio_path(**kwargs):
        raise RuntimeError("Gemini cache failed")

    def fake_say_text(text, *, allow_interruptions=True, audio=None):
        captured["text"] = text
        captured["allow_interruptions"] = allow_interruptions
        captured["audio"] = audio
        return "speech"

    monkeypatch.setattr(
        worker,
        "_live_opening_audio_path",
        fail_live_opening_audio_path,
    )
    monkeypatch.setattr(worker, "_append_livekit_run_event", persisted)
    monkeypatch.setattr(
        worker, "_synthesize_gemini_tts_pcm", lambda **kwargs: b"\x00\x00" * 480
    )
    monkeypatch.setattr(agent, "_say_text", fake_say_text)

    result = await agent._speak_opening("Hello.", allow_interruptions=False)

    assert result == "speech"
    assert captured["text"] == "Hello."
    assert captured["allow_interruptions"] is False
    # TTS audio is synthesized before say(), so failures surface here.
    assert len([frame async for frame in captured["audio"]]) == 1
    persisted.assert_awaited_once()
    assert persisted.await_args.args[0] == 17
    assert persisted.await_args.args[1]["type"] == "opening_audio_cache_failed"
    assert persisted.await_args.args[1]["fallback"] == "gemini_tts"


@pytest.mark.asyncio
async def test_livekit_immutable_realtime_auto_advance_skips_session_updates(
    monkeypatch,
):
    graph = _workflow_with_start_auto_advance()
    agent = worker.LiveKitWorkflowAgent(
        ctx=_job_context(),
        workflow=graph,
        workflow_run_id=17,
        organization_id=9,
        call_context_vars={},
        uses_realtime=True,
        realtime_generate_reply_supported=False,
    )
    observed = {"transitions": []}

    class FakeSpeech:
        async def wait_for_playout(self):
            observed["waited"] = True

    async def fake_speak_opening(text, *, allow_interruptions=True):
        observed["spoken"] = text
        observed["allow_interruptions"] = allow_interruptions
        return FakeSpeech()

    async def fake_record_node_transition(node, previous_node):
        observed["transitions"].append(
            (node.id, previous_node.id if previous_node else None)
        )

    async def fail_update_instructions(instructions):
        raise AssertionError("immutable realtime sessions must not update instructions")

    async def fail_update_tools(tools):
        raise AssertionError("immutable realtime sessions must not update tools")

    monkeypatch.setattr(agent, "_speak_opening", fake_speak_opening)
    monkeypatch.setattr(agent, "_record_node_transition", fake_record_node_transition)
    monkeypatch.setattr(agent, "update_instructions", fail_update_instructions)
    monkeypatch.setattr(agent, "update_tools", fail_update_tools)

    await agent.start_opening()

    assert [tool.id for tool in agent.tools] == ["end"]
    assert "OPENING STATE:" in agent.instructions
    assert '"Hello."' in agent.instructions
    assert observed["spoken"] == "Hello."
    assert observed["allow_interruptions"] is False
    assert observed["waited"] is True
    assert observed["transitions"] == [("start", None), ("main", "start")]
    assert agent._current_node.id == "main"


def test_livekit_opening_cache_key_changes_only_for_opening_inputs():
    base = worker._opening_audio_cache_path(
        text="hello",
        model="gemini-3.1-flash-live-preview",
        voice="Kore",
        language="te",
    )

    assert base == worker._opening_audio_cache_path(
        text="hello",
        model="gemini-3.1-flash-live-preview",
        voice="Kore",
        language="te",
    )
    assert base != worker._opening_audio_cache_path(
        text="hello",
        model="gemini-3.1-flash-live-preview",
        voice="Puck",
        language="te",
    )
    assert base != worker._opening_audio_cache_path(
        text="hello",
        model="gemini-3.1-flash-live-preview",
        voice="Kore",
        language="en",
    )
    assert base != worker._opening_audio_cache_path(
        text="hi",
        model="gemini-3.1-flash-live-preview",
        voice="Kore",
        language="te",
    )

    old_cache_input = json.dumps(
        {
            "text": "hello",
            "model": "gemini-3.1-flash-live-preview",
            "voice": "Kore",
            "language": "te",
            "format": "pcm24k-wav-v2",
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    old_digest = hashlib.sha256(old_cache_input.encode("utf-8")).hexdigest()[:24]
    assert base != worker.OPENING_AUDIO_CACHE_DIR / f"{old_digest}.wav"
    assert (
        str(worker.OPENING_AUDIO_LEADING_SILENCE_MS)
        in worker.OPENING_AUDIO_CACHE_FORMAT
    )
    assert (
        str(worker.OPENING_AUDIO_TRAILING_SILENCE_MS)
        in worker.OPENING_AUDIO_CACHE_FORMAT
    )


def test_livekit_write_pcm_wav_can_pad_opening_audio(tmp_path):
    path = tmp_path / "opening.wav"
    source_pcm = b"\x01\x02\x03\x04"

    worker._write_pcm_wav(
        path,
        source_pcm,
        sample_rate=1000,
        leading_silence_ms=2,
        trailing_silence_ms=1,
    )

    with wave.open(str(path), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 1000
        assert wav.readframes(wav.getnframes()) == (
            b"\x00\x00" * 2 + source_pcm + b"\x00\x00"
        )


async def test_livekit_schedule_shutdown_emits_completion_and_shuts_down(monkeypatch):
    graph = _workflow_without_greeting()
    ctx = _job_context()
    agent = worker.LiveKitWorkflowAgent(
        ctx=ctx,
        workflow=graph,
        workflow_run_id=17,
        organization_id=9,
        call_context_vars={},
    )
    emitted = []

    async def fake_emit_feedback_now(message):
        emitted.append(message)

    monkeypatch.setattr(agent, "_emit_feedback_now", fake_emit_feedback_now)

    agent._schedule_shutdown("assistant closed conversation")
    await agent._shutdown_task

    assert emitted[-1]["type"] == "rtf-run-completed"
    assert emitted[-1]["payload"] == {"reason": "assistant closed conversation"}
    ctx.shutdown.assert_called_once_with("assistant closed conversation")


@pytest.mark.asyncio
async def test_livekit_schedule_shutdown_deletes_room_before_worker_shutdown(
    monkeypatch,
):
    graph = _workflow_without_greeting()
    ctx = _job_context()
    ctx.delete_room = Mock(return_value=None)
    agent = worker.LiveKitWorkflowAgent(
        ctx=ctx,
        workflow=graph,
        workflow_run_id=17,
        organization_id=9,
        call_context_vars={},
    )

    async def fake_emit_feedback_now(message):
        return None

    monkeypatch.setattr(agent, "_emit_feedback_now", fake_emit_feedback_now)

    agent._schedule_shutdown("assistant closed conversation")
    await agent._shutdown_task

    ctx.delete_room.assert_called_once_with()
    ctx.shutdown.assert_called_once_with("assistant closed conversation")


@pytest.mark.asyncio
async def test_livekit_opening_auto_advances_single_non_end_start_transition(
    monkeypatch,
):
    graph = _workflow_with_start_auto_advance()
    agent = worker.LiveKitWorkflowAgent(
        ctx=_job_context(),
        workflow=graph,
        workflow_run_id=17,
        organization_id=9,
        call_context_vars={},
    )
    observed = {"transitions": [], "events": []}

    class FakeSpeech:
        async def wait_for_playout(self):
            observed["events"].append("wait_for_playout")
            observed["waited"] = True

    async def fake_speak_text(text, *, allow_interruptions=True):
        observed["events"].append("speak")
        observed["spoken"] = text
        observed["allow_interruptions"] = allow_interruptions
        return FakeSpeech()

    async def fake_record_node_transition(node, previous_node):
        observed["events"].append(f"record:{node.id}")
        observed["transitions"].append(
            (node.id, previous_node.id if previous_node else None)
        )

    async def fake_update_instructions(instructions):
        observed["events"].append("update_instructions")
        observed["instructions"] = instructions

    async def fake_update_tools(tools):
        observed["events"].append("update_tools")
        observed["tools"] = [tool.id for tool in tools]

    monkeypatch.setattr(agent, "_speak_text", fake_speak_text)
    monkeypatch.setattr(agent, "_record_node_transition", fake_record_node_transition)
    monkeypatch.setattr(agent, "update_instructions", fake_update_instructions)
    monkeypatch.setattr(agent, "update_tools", fake_update_tools)

    await agent.start_opening()

    assert observed["spoken"] == "Hello."
    assert observed["allow_interruptions"] is False
    assert observed["waited"] is True
    assert observed["events"] == [
        "speak",
        "record:start",
        "wait_for_playout",
        "update_instructions",
        "update_tools",
        "record:main",
    ]
    assert observed["transitions"] == [("start", None), ("main", "start")]
    assert observed["instructions"].startswith("Main scheme facts are available here.")
    assert "OPENING STATE:" in observed["instructions"]
    assert '"Hello."' in observed["instructions"]
    assert observed["tools"] == ["end"]
    assert agent._current_node.id == "main"


def _realtime_config(model="gemini-3.1-flash-live-preview"):
    return SimpleNamespace(
        is_realtime=True,
        realtime=SimpleNamespace(
            provider=ServiceProviders.GOOGLE_REALTIME,
            model=model,
            voice="Kore",
            language="en",
        ),
        llm=None,
        stt=None,
        tts=None,
    )


def test_uses_realtime_requires_realtime_section():
    cfg = _realtime_config()
    assert worker._uses_realtime(cfg) is True

    # is_realtime flag set but no realtime section -> NOT realtime (no split brain)
    cfg_missing = SimpleNamespace(is_realtime=True, realtime=None)
    assert worker._uses_realtime(cfg_missing) is False

    cfg_pipeline = SimpleNamespace(is_realtime=False, realtime=None)
    assert worker._uses_realtime(cfg_pipeline) is False


def test_runtime_configuration_reports_mode():
    realtime_mode = worker._runtime_configuration_from_user_config(_realtime_config())
    assert realtime_mode["mode"] == "realtime"

    pipeline_cfg = SimpleNamespace(
        is_realtime=True,
        realtime=None,
        llm=SimpleNamespace(provider=ServiceProviders.OPENAI, model="gpt-4.1"),
        stt=SimpleNamespace(
            provider=ServiceProviders.OPENAI, model="gpt-4o-transcribe"
        ),
        tts=SimpleNamespace(provider=ServiceProviders.OPENAI, model="gpt-4o-mini-tts"),
    )
    pipeline_mode = worker._runtime_configuration_from_user_config(pipeline_cfg)
    assert pipeline_mode["mode"] == "pipeline"


def test_supports_realtime_generate_reply_prefix_match():
    google = ServiceProviders.GOOGLE_REALTIME.value
    # The known unsupported preview model.
    assert (
        worker._supports_realtime_generate_reply(
            google, "gemini-3.1-flash-live-preview"
        )
        is False
    )
    # A "3.1"-containing but unrelated name must NOT be misclassified.
    assert (
        worker._supports_realtime_generate_reply(google, "gemini-3.10-pro-live") is True
    )
    assert (
        worker._supports_realtime_generate_reply(google, "gemini-2.5-flash-live")
        is True
    )
    # Non-google realtime providers always support it here.
    assert (
        worker._supports_realtime_generate_reply(
            ServiceProviders.OPENAI_REALTIME.value, "gpt-realtime"
        )
        is True
    )


def test_participant_context_captures_full_sip_call_id():
    participant = SimpleNamespace(
        identity="sip-3",
        name="+917013744935",
        kind=3,
        metadata="",
        attributes={
            "sip.callID": "SCL_abc",
            "sip.callIDFull": "LKfull123",
            "sip.phoneNumber": "+917013744935",
        },
    )

    context = worker._participant_context(participant)

    assert context["call_id"] == "SCL_abc"
    assert context["sip_call_id"] == "LKfull123"


def test_final_sip_context_reads_latest_attributes():
    participant = SimpleNamespace(
        attributes={
            "sip.callID": "SCL_abc",
            "sip.callIDFull": "LKfull123",
            "sip.callStatus": "hangup",
            "other": "ignored",
        }
    )

    context = worker._final_sip_context(participant)

    assert context["sip_call_id"] == "LKfull123"
    assert context["sip_participant_attributes"] == {
        "sip.callID": "SCL_abc",
        "sip.callIDFull": "LKfull123",
        "sip.callStatus": "hangup",
    }
    assert worker._final_sip_context(None) == {}


# --- Blank-call fixes: reliable opening + session error visibility -----------


def _gemini_38_agent(graph=None, **overrides):
    kwargs = dict(
        ctx=_job_context(),
        workflow=graph or _workflow_without_greeting(),
        workflow_run_id=42,
        organization_id=9,
        call_context_vars={},
        uses_realtime=True,
        realtime_generate_reply_supported=True,
        realtime_tool_choice_supported=False,
        realtime_exact_speech_uses_tts=False,
        realtime_opening_uses_tts=True,
        tts_api_key="google-api-key",
        opening_model="gemini-3.8-live",
        tts_voice="Kore",
        tts_language="en",
    )
    kwargs.update(overrides)
    return worker.LiveKitWorkflowAgent(**kwargs)


@pytest.mark.asyncio
async def test_gemini_38_fixed_opening_uses_cached_audio_not_model(monkeypatch):
    agent = _gemini_38_agent()
    captured = {}

    async def fake_live_opening_audio_path(**kwargs):
        captured["cache_model"] = kwargs["model"]
        return Path("opening.wav")

    def fake_say_text(text, *, allow_interruptions=True, audio=None):
        captured["text"] = text
        captured["audio"] = audio
        return "speech"

    async def fail_speak_text(text, *, allow_interruptions=True):
        raise AssertionError("fixed openings must not prompt the realtime model")

    monkeypatch.setattr(
        worker, "_live_opening_audio_path", fake_live_opening_audio_path
    )
    monkeypatch.setattr(worker, "_wav_audio_frames", lambda path: "audio-frames")
    monkeypatch.setattr(agent, "_say_text", fake_say_text)
    monkeypatch.setattr(agent, "_speak_text", fail_speak_text)

    result = await agent._speak_opening("Namaste ji.", allow_interruptions=False)

    assert result == "speech"
    assert captured == {
        "cache_model": "gemini-3.8-live",
        "text": "Namaste ji.",
        "audio": "audio-frames",
    }


@pytest.mark.asyncio
async def test_gemini_38_opening_cache_failure_falls_back_to_tts_not_model(
    monkeypatch,
):
    agent = _gemini_38_agent()
    captured = {}

    async def fail_cache(**kwargs):
        raise RuntimeError("cache failed")

    def fake_say_text(text, *, allow_interruptions=True, audio=None):
        captured["text"] = text
        captured["audio"] = audio
        return "speech"

    async def fail_speak_text(text, *, allow_interruptions=True):
        raise AssertionError("fallback must use TTS, not generate_reply")

    monkeypatch.setattr(worker, "_live_opening_audio_path", fail_cache)
    monkeypatch.setattr(worker, "_append_livekit_run_event", AsyncMock())
    monkeypatch.setattr(
        worker, "_synthesize_gemini_tts_pcm", lambda **kwargs: b"\x00\x00" * 480
    )
    monkeypatch.setattr(agent, "_say_text", fake_say_text)
    monkeypatch.setattr(agent, "_speak_text", fail_speak_text)

    assert await agent._speak_opening("Hello.", allow_interruptions=False) == "speech"
    assert captured["text"] == "Hello."
    assert captured["audio"] is not None


@pytest.mark.asyncio
async def test_gemini_38_spoken_opening_is_synced_into_realtime_context(monkeypatch):
    agent = _gemini_38_agent(graph=_workflow_with_start_auto_advance())
    events = []

    class FakeSpeech:
        async def wait_for_playout(self):
            events.append("playout")

    async def fake_speak_opening(text, *, allow_interruptions=True):
        return FakeSpeech()

    async def fake_update_chat_ctx(chat_ctx):
        events.append("sync_chat_ctx")

    async def fake_record_node_transition(node, previous_node):
        events.append(f"record:{node.id}")

    async def noop(*args, **kwargs):
        return None

    monkeypatch.setattr(agent, "_speak_opening", fake_speak_opening)
    monkeypatch.setattr(agent, "update_chat_ctx", fake_update_chat_ctx)
    monkeypatch.setattr(agent, "_record_node_transition", fake_record_node_transition)
    monkeypatch.setattr(agent, "update_instructions", noop)
    monkeypatch.setattr(agent, "update_tools", noop)

    await agent.start_opening()

    assert events == ["record:start", "playout", "sync_chat_ctx", "record:main"]


@pytest.mark.asyncio
async def test_immutable_realtime_opening_does_not_sync_chat_ctx(monkeypatch):
    agent = _gemini_38_agent(
        graph=_workflow_with_start_auto_advance(),
        realtime_generate_reply_supported=False,
        realtime_exact_speech_uses_tts=True,
        opening_model="gemini-3.1-flash-live-preview",
    )

    async def fail_update_chat_ctx(chat_ctx):
        raise AssertionError("Gemini 3.1 has an immutable realtime chat context")

    monkeypatch.setattr(agent, "update_chat_ctx", fail_update_chat_ctx)

    await agent._sync_spoken_opening_to_realtime()


class _FakeSpeechHandle:
    def __init__(self, chat_items=None, interrupted=False):
        self.chat_items = chat_items if chat_items is not None else []
        self.interrupted = interrupted

    async def wait_for_playout(self):
        return None


def _fake_realtime_session(**state):
    session = SimpleNamespace(
        agent_state="listening",
        user_state="listening",
        history=SimpleNamespace(items=[]),
        generate_calls=[],
    )
    for key, value in state.items():
        setattr(session, key, value)
    return session


def _patch_session(monkeypatch, session):
    monkeypatch.setattr(
        worker.LiveKitWorkflowAgent,
        "session",
        property(lambda self: session),
    )


@pytest.mark.asyncio
async def test_dropped_generated_opening_is_retried_once(monkeypatch):
    agent = _gemini_38_agent()
    session = _fake_realtime_session()
    _patch_session(monkeypatch, session)
    persisted = AsyncMock()
    monkeypatch.setattr(worker, "_append_livekit_run_event", persisted)
    monkeypatch.setattr(worker, "OPENING_RETRY_GRACE_SECONDS", 0.0)
    retried = _FakeSpeechHandle(chat_items=["greeting"])
    monkeypatch.setattr(agent, "_request_generated_opening", lambda node: retried)

    start_node = agent._workflow.nodes[agent._workflow.start_node_id]
    await agent._ensure_generated_opening(start_node, _FakeSpeechHandle())

    persisted.assert_awaited_once()
    event = persisted.await_args.args[1]
    assert persisted.await_args.args[0] == 42
    assert event["type"] == "opening_reply_failed"
    assert event["attempt"] == 1
    assert event["level"] == "warning"


@pytest.mark.asyncio
async def test_dropped_generated_opening_gives_up_after_max_attempts(monkeypatch):
    agent = _gemini_38_agent()
    _patch_session(monkeypatch, _fake_realtime_session())
    persisted = AsyncMock()
    monkeypatch.setattr(worker, "_append_livekit_run_event", persisted)
    monkeypatch.setattr(worker, "OPENING_RETRY_GRACE_SECONDS", 0.0)
    monkeypatch.setattr(worker, "OPENING_MAX_ATTEMPTS", 2)
    requests = []

    def fake_request(node):
        requests.append(node.id)
        return _FakeSpeechHandle()

    monkeypatch.setattr(agent, "_request_generated_opening", fake_request)

    start_node = agent._workflow.nodes[agent._workflow.start_node_id]
    await agent._ensure_generated_opening(start_node, _FakeSpeechHandle())

    assert requests == ["start"]
    assert [call.args[1]["level"] for call in persisted.await_args_list] == [
        "warning",
        "error",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state",
    [
        {"agent_state": "speaking"},
        {"user_state": "speaking"},
        {"history": SimpleNamespace(items=[SimpleNamespace(role="assistant")])},
    ],
)
async def test_generated_opening_not_retried_once_conversation_started(
    monkeypatch, state
):
    agent = _gemini_38_agent()
    _patch_session(monkeypatch, _fake_realtime_session(**state))
    persisted = AsyncMock()
    monkeypatch.setattr(worker, "_append_livekit_run_event", persisted)

    def fail_request(node):
        raise AssertionError("must not re-request an opening that already started")

    monkeypatch.setattr(agent, "_request_generated_opening", fail_request)

    start_node = agent._workflow.nodes[agent._workflow.start_node_id]
    await agent._ensure_generated_opening(start_node, _FakeSpeechHandle())

    persisted.assert_not_awaited()


@pytest.mark.asyncio
async def test_successful_or_interrupted_opening_is_not_retried(monkeypatch):
    agent = _gemini_38_agent()
    _patch_session(monkeypatch, _fake_realtime_session())
    monkeypatch.setattr(worker, "OPENING_RETRY_GRACE_SECONDS", 0.0)

    def fail_request(node):
        raise AssertionError("must not retry")

    monkeypatch.setattr(agent, "_request_generated_opening", fail_request)
    start_node = agent._workflow.nodes[agent._workflow.start_node_id]

    await agent._ensure_generated_opening(start_node, _FakeSpeechHandle(["hi"]))
    await agent._ensure_generated_opening(
        start_node, _FakeSpeechHandle(interrupted=True)
    )
    await agent._ensure_generated_opening(start_node, None)


def test_session_error_event_from_realtime_model_error():
    from livekit.agents import llm as lk_llm

    error = lk_llm.RealtimeModelError(
        timestamp=0.0,
        label="livekit.plugins.google.realtime.RealtimeModel",
        error=RuntimeError("generate_reply timed out"),
        recoverable=False,
    )
    ev = SimpleNamespace(error=error, source=SimpleNamespace(model="gemini-3.8-live"))

    event = worker._session_error_event(ev)

    assert event["type"] == "session_error"
    assert event["level"] == "error"
    assert event["recoverable"] is False
    assert event["message"] == "RuntimeError: generate_reply timed out"
    assert event["source"] == "livekit.plugins.google.realtime.RealtimeModel"
    assert event["model"] == "gemini-3.8-live"


class _FakeEventSession:
    def __init__(self):
        self.handlers = {}

    def on(self, name):
        def register(fn):
            self.handlers[name] = fn
            return fn

        return register


def test_session_error_and_close_handlers_record_runtime_events(monkeypatch):
    agent = _gemini_38_agent()
    session = _FakeEventSession()
    recorded = []
    monkeypatch.setattr(agent, "record_runtime_event", recorded.append)

    worker._register_feedback_handlers(session, agent)

    error = SimpleNamespace(
        error=RuntimeError("socket closed 1011"), recoverable=True, label="gemini"
    )
    session.handlers["error"](SimpleNamespace(error=error, source=None))
    session.handlers["close"](
        SimpleNamespace(
            reason=SimpleNamespace(value="participant_disconnected"), error=None
        )
    )
    session.handlers["close"](
        SimpleNamespace(
            reason=SimpleNamespace(value="error"),
            error=SimpleNamespace(
                error=RuntimeError("Failed to connect to Gemini Live"),
                recoverable=False,
                label="gemini",
            ),
        )
    )

    assert [event["type"] for event in recorded] == [
        "session_error",
        "session_closed_with_error",
    ]
    assert recorded[0]["level"] == "warning"
    assert recorded[1]["level"] == "error"
    assert recorded[1]["reason"] == "error"
    assert "Failed to connect to Gemini Live" in recorded[1]["message"]


def test_session_error_events_are_capped(monkeypatch):
    agent = _gemini_38_agent()
    session = _FakeEventSession()
    recorded = []
    monkeypatch.setattr(agent, "record_runtime_event", recorded.append)
    worker._register_feedback_handlers(session, agent)

    error = SimpleNamespace(error=RuntimeError("x"), recoverable=True, label="gemini")
    for _ in range(worker.MAX_SESSION_ERROR_EVENTS + 5):
        session.handlers["error"](SimpleNamespace(error=error, source=None))

    assert len(recorded) == worker.MAX_SESSION_ERROR_EVENTS


@pytest.mark.asyncio
async def test_runtime_error_event_persists_annotation(monkeypatch):
    agent = _gemini_38_agent()
    appended = AsyncMock()
    update = AsyncMock()
    monkeypatch.setattr(worker, "_append_livekit_run_event", appended)
    monkeypatch.setattr(worker.db_client, "update_workflow_run", update)

    agent.record_runtime_event(
        {"type": "session_error", "level": "error", "message": "boom"}
    )
    agent.record_runtime_event(
        {"type": "session_error", "level": "warning", "message": "meh"}
    )
    await agent.flush_runtime_events()

    assert appended.await_count == 2
    update.assert_awaited_once_with(42, annotations={"livekit_runtime_error": "boom"})


# --- Blank-call fixes: wait for SIP answer, bounded opening audio ------------


class _FakeRoom:
    def __init__(self):
        self.handlers = {}

    def on(self, event, callback):
        self.handlers.setdefault(event, []).append(callback)

    def off(self, event, callback):
        self.handlers[event].remove(callback)

    def emit(self, event, *args):
        for callback in list(self.handlers.get(event, [])):
            callback(*args)

    def listener_count(self):
        return sum(len(callbacks) for callbacks in self.handlers.values())


def _sip_participant(status="ringing", identity="sip-42"):
    from livekit import rtc

    attributes = {"sip.callStatus": status} if status else {}
    return SimpleNamespace(
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_SIP,
        identity=identity,
        attributes=attributes,
    )


@pytest.mark.asyncio
async def test_wait_for_sip_answer_returns_immediately_when_not_ringing():
    room = _FakeRoom()
    web_participant = SimpleNamespace(kind=0, identity="web", attributes={})

    assert await worker._wait_for_sip_answer(room, web_participant) == "not_sip"
    assert await worker._wait_for_sip_answer(room, _sip_participant("active")) == (
        "active"
    )
    # Older LiveKit SIP versions do not publish a call status at all.
    assert await worker._wait_for_sip_answer(room, _sip_participant(None)) == "active"
    assert room.listener_count() == 0


@pytest.mark.asyncio
async def test_wait_for_sip_answer_resolves_when_call_is_answered():
    import asyncio

    room = _FakeRoom()
    participant = _sip_participant("ringing")
    other = _sip_participant("active", identity="someone-else")

    def answer():
        room.emit("participant_attributes_changed", {}, other)
        participant.attributes["sip.callStatus"] = "active"
        room.emit(
            "participant_attributes_changed",
            {"sip.callStatus": "active"},
            participant,
        )

    asyncio.get_running_loop().call_later(0.01, answer)

    assert await worker._wait_for_sip_answer(room, participant, timeout=1) == "active"
    assert room.listener_count() == 0


@pytest.mark.asyncio
async def test_wait_for_sip_answer_reports_hangup_and_timeout():
    import asyncio

    room = _FakeRoom()
    participant = _sip_participant("dialing")
    asyncio.get_running_loop().call_later(
        0.01, room.emit, "participant_disconnected", participant
    )
    assert await worker._wait_for_sip_answer(room, participant, timeout=1) == "hangup"

    assert (
        await worker._wait_for_sip_answer(room, _sip_participant(), timeout=0.01)
        == "timeout"
    )
    assert room.listener_count() == 0


def _answer_gate_agent():
    return SimpleNamespace(
        _workflow_run_id=42,
        start_opening=AsyncMock(),
        record_runtime_event=Mock(),
        _schedule_shutdown=Mock(),
    )


def _audio_toggle_session():
    return SimpleNamespace(input=SimpleNamespace(set_audio_enabled=Mock()))


@pytest.mark.asyncio
async def test_opening_waits_for_answer_and_mutes_ringing_audio(monkeypatch):
    agent = _answer_gate_agent()
    session = _audio_toggle_session()
    participant = _sip_participant("ringing")

    async def fake_wait(room, waited_participant, *, timeout):
        # Ringing audio must already be muted towards the model.
        session.input.set_audio_enabled.assert_called_once_with(False)
        agent.start_opening.assert_not_awaited()
        assert waited_participant is participant
        return "active"

    monkeypatch.setattr(worker, "_wait_for_sip_answer", fake_wait)

    await worker._start_call_when_answered(
        room=_FakeRoom(), session=session, agent=agent, participant=participant
    )

    assert [call.args for call in session.input.set_audio_enabled.call_args_list] == [
        (False,),
        (True,),
    ]
    agent.start_opening.assert_awaited_once()
    event = agent.record_runtime_event.call_args.args[0]
    assert event["type"] == "sip_call_answered"
    assert event["initial_status"] == "ringing"
    assert event["level"] == "info"


@pytest.mark.asyncio
async def test_unanswered_call_skips_opening_and_shuts_down(monkeypatch):
    agent = _answer_gate_agent()
    session = _audio_toggle_session()

    async def fake_wait(room, participant, *, timeout):
        return "hangup"

    monkeypatch.setattr(worker, "_wait_for_sip_answer", fake_wait)

    await worker._start_call_when_answered(
        room=_FakeRoom(),
        session=session,
        agent=agent,
        participant=_sip_participant("ringing"),
    )

    agent.start_opening.assert_not_awaited()
    session.input.set_audio_enabled.assert_called_once_with(False)
    assert agent.record_runtime_event.call_args.args[0]["type"] == "call_not_answered"
    agent._schedule_shutdown.assert_called_once_with("call not answered")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "participant",
    [
        SimpleNamespace(kind=0, identity="web", attributes={}),
        _sip_participant("active"),
    ],
)
async def test_answered_or_web_calls_start_opening_immediately(
    monkeypatch, participant
):
    agent = _answer_gate_agent()
    session = _audio_toggle_session()

    async def fail_wait(*args, **kwargs):
        raise AssertionError("must not wait for an answered call")

    monkeypatch.setattr(worker, "_wait_for_sip_answer", fail_wait)

    await worker._start_call_when_answered(
        room=_FakeRoom(), session=session, agent=agent, participant=participant
    )

    agent.start_opening.assert_awaited_once()
    session.input.set_audio_enabled.assert_not_called()
    agent.record_runtime_event.assert_not_called()


def _gemini_31_agent(**overrides):
    return _gemini_38_agent(
        realtime_generate_reply_supported=False,
        realtime_exact_speech_uses_tts=True,
        opening_model="gemini-3.1-flash-live-preview",
        **overrides,
    )


@pytest.mark.asyncio
async def test_slow_cached_opening_falls_back_to_presynthesized_tts(monkeypatch):
    import asyncio

    agent = _gemini_31_agent()
    persisted = AsyncMock()
    captured = {}

    async def slow_cache(**kwargs):
        await asyncio.sleep(10)

    def fake_say_text(text, *, allow_interruptions=True, audio=None):
        captured["audio"] = audio
        return "speech"

    monkeypatch.setattr(worker, "OPENING_AUDIO_WAIT_SECONDS", 0.01)
    monkeypatch.setattr(worker, "_live_opening_audio_path", slow_cache)
    monkeypatch.setattr(worker, "_append_livekit_run_event", persisted)
    monkeypatch.setattr(
        worker, "_synthesize_gemini_tts_pcm", lambda **kwargs: b"\x00\x00" * 960
    )
    monkeypatch.setattr(agent, "_say_text", fake_say_text)

    assert await agent._speak_opening("Hello.") == "speech"
    assert len([frame async for frame in captured["audio"]]) == 2
    event = persisted.await_args.args[1]
    assert event["type"] == "opening_audio_cache_failed"
    assert "not ready within" in event["message"]


@pytest.mark.asyncio
async def test_unavailable_opening_audio_is_recorded_not_left_silent(monkeypatch):
    import time as time_module

    agent = _gemini_31_agent()
    recorded = []

    async def no_cache(**kwargs):
        return None

    def slow_tts(**kwargs):
        time_module.sleep(0.2)
        return b"\x00\x00"

    def fail_say_text(*args, **kwargs):
        raise AssertionError("nothing to play")

    monkeypatch.setattr(worker, "OPENING_TTS_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(worker, "_live_opening_audio_path", no_cache)
    monkeypatch.setattr(worker, "_synthesize_gemini_tts_pcm", slow_tts)
    monkeypatch.setattr(agent, "record_runtime_event", recorded.append)
    monkeypatch.setattr(agent, "_say_text", fail_say_text)

    assert await agent._speak_opening("Hello.") is None
    assert [event["type"] for event in recorded] == ["opening_audio_unavailable"]
    assert recorded[0]["level"] == "error"
    assert "within" in recorded[0]["message"]


@pytest.mark.asyncio
async def test_opening_with_no_audio_is_replayed_once_with_tts(monkeypatch):
    agent = _gemini_31_agent()
    recorded = []
    calls = []

    async def fake_speak_opening(text, *, allow_interruptions=True, prefer_tts=False):
        calls.append((text, prefer_tts))
        return _FakeSpeechHandle(chat_items=[text])

    monkeypatch.setattr(agent, "_speak_opening", fake_speak_opening)
    monkeypatch.setattr(agent, "record_runtime_event", recorded.append)

    await agent._ensure_fixed_opening_heard("Hello.", _FakeSpeechHandle())

    assert calls == [("Hello.", True)]
    assert [(e["type"], e["level"]) for e in recorded] == [
        ("opening_playout_failed", "warning")
    ]


@pytest.mark.asyncio
async def test_opening_replay_failure_is_recorded_as_error(monkeypatch):
    agent = _gemini_31_agent()
    recorded = []

    async def fake_speak_opening(text, *, allow_interruptions=True, prefer_tts=False):
        return None

    monkeypatch.setattr(agent, "_speak_opening", fake_speak_opening)
    monkeypatch.setattr(agent, "record_runtime_event", recorded.append)

    await agent._ensure_fixed_opening_heard("Hello.", None)

    assert [(e["type"], e["level"]) for e in recorded] == [
        ("opening_playout_failed", "warning"),
        ("opening_playout_failed", "error"),
    ]
    assert recorded[0]["outcome"] == "not_started"


@pytest.mark.asyncio
async def test_opening_interrupted_before_audio_is_replayed_if_nobody_spoke(
    monkeypatch,
):
    agent = _gemini_31_agent()
    _patch_session(monkeypatch, _fake_realtime_session())
    monkeypatch.setattr(worker, "OPENING_RETRY_GRACE_SECONDS", 0.0)
    recorded = []
    calls = []

    async def fake_speak_opening(text, *, allow_interruptions=True, prefer_tts=False):
        calls.append(prefer_tts)
        return _FakeSpeechHandle(chat_items=[text])

    monkeypatch.setattr(agent, "_speak_opening", fake_speak_opening)
    monkeypatch.setattr(agent, "record_runtime_event", recorded.append)

    await agent._ensure_fixed_opening_heard(
        "Hello.", _FakeSpeechHandle(interrupted=True)
    )

    # The cached audio was fine; only the timing was bad, so reuse it.
    assert calls == [False]
    assert recorded[0]["outcome"] == "interrupted_before_audio"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_state, agent_speaks_later",
    [
        ({}, True),
        ({"agent_state": "thinking"}, False),
        ({"user_state": "speaking"}, False),
    ],
)
async def test_interrupted_opening_not_replayed_once_conversation_moves_on(
    monkeypatch, session_state, agent_speaks_later
):
    import asyncio

    agent = _gemini_31_agent()
    _patch_session(monkeypatch, _fake_realtime_session(**session_state))
    monkeypatch.setattr(
        worker, "OPENING_RETRY_GRACE_SECONDS", 2.0 if agent_speaks_later else 0.0
    )
    recorded = []

    async def fail_speak_opening(*args, **kwargs):
        raise AssertionError("must not replay over an active conversation")

    def agent_starts_speaking():
        agent._agent_speech_starts += 1

    monkeypatch.setattr(agent, "_speak_opening", fail_speak_opening)
    monkeypatch.setattr(agent, "record_runtime_event", recorded.append)
    if agent_speaks_later:
        asyncio.get_running_loop().call_later(0.05, agent_starts_speaking)

    await agent._ensure_fixed_opening_heard(
        "Hello.", _FakeSpeechHandle(interrupted=True)
    )

    assert [event["type"] for event in recorded] == ["opening_interrupted"]


@pytest.mark.asyncio
async def test_heard_opening_is_left_alone(monkeypatch):
    agent = _gemini_31_agent()
    recorded = []
    monkeypatch.setattr(agent, "record_runtime_event", recorded.append)

    await agent._ensure_fixed_opening_heard(
        "Hello.", _FakeSpeechHandle(chat_items=["Hello."])
    )
    await agent._ensure_fixed_opening_heard(
        "Hello.", _FakeSpeechHandle(chat_items=["Hel"], interrupted=True)
    )
    # Handles without chat item tracking are treated as spoken.
    await agent._ensure_fixed_opening_heard("Hello.", "speech")

    assert recorded == []


def test_agent_state_handler_counts_agent_speech_starts():
    agent = _gemini_38_agent()
    session = _FakeEventSession()
    worker._register_feedback_handlers(session, agent)

    session.handlers["agent_state_changed"](
        SimpleNamespace(new_state="thinking", created_at=1.0)
    )
    session.handlers["agent_state_changed"](
        SimpleNamespace(new_state="speaking", created_at=2.0)
    )

    assert agent._agent_speech_starts == 1


def _fake_live_client(sent):
    class FakeLiveSession:
        async def send_client_content(self, **kwargs):
            sent.append(("client_content", kwargs))

        async def send_realtime_input(self, **kwargs):
            sent.append(("realtime_input", kwargs))

        async def receive(self):
            yield SimpleNamespace(
                server_content=SimpleNamespace(
                    model_turn=SimpleNamespace(
                        parts=[
                            SimpleNamespace(
                                inline_data=SimpleNamespace(data=b"\x01\x00" * 240)
                            )
                        ]
                    ),
                    turn_complete=True,
                )
            )

    class FakeConnect:
        async def __aenter__(self):
            return FakeLiveSession()

        async def __aexit__(self, *exc):
            return False

    live = SimpleNamespace(connect=lambda **kwargs: FakeConnect())
    return SimpleNamespace(aio=SimpleNamespace(live=live))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, expected",
    [
        ("gemini-3.1-flash-live-preview", "realtime_input"),
        ("gemini-2.5-flash-native-audio-preview-12-2025", "client_content"),
    ],
)
async def test_live_opening_generation_uses_supported_input_for_model(
    monkeypatch, tmp_path, model, expected
):
    sent = []
    clients = []

    def fake_client(**kwargs):
        clients.append(kwargs)
        return _fake_live_client(sent)

    monkeypatch.setattr(worker.genai, "Client", fake_client)

    path = await worker._generate_live_opening_audio(
        api_key="key",
        model=model,
        voice="Kore",
        language="en-US",
        text="Hello.",
        output_path=tmp_path / "opening.wav",
    )

    assert [kind for kind, _ in sent] == [expected]
    assert clients[0]["http_options"].api_version == "v1beta"
    if expected == "realtime_input":
        assert sent[0][1] == {"text": '"Hello."'}
    assert worker._is_playable_opening_wav(path)


@pytest.mark.asyncio
async def test_corrupt_cached_opening_is_regenerated(monkeypatch, tmp_path):
    monkeypatch.setattr(worker, "OPENING_AUDIO_CACHE_DIR", tmp_path)
    generated = []

    async def fake_generate(**kwargs):
        generated.append(kwargs["output_path"])
        worker._write_pcm_wav(kwargs["output_path"], b"\x01\x00" * 10)
        return kwargs["output_path"]

    monkeypatch.setattr(worker, "_generate_live_opening_audio", fake_generate)
    kwargs = {
        "api_key": "key",
        "model": "gemini-3.1-flash-live-preview",
        "voice": "Kore",
        "language": "en-US",
        "text": "Hello.",
    }
    cache_path = worker._opening_audio_cache_path(
        text="Hello.",
        model=kwargs["model"],
        voice="Kore",
        language="en-US",
    )
    cache_path.write_bytes(b"not a wav")

    assert await worker._live_opening_audio_path(**kwargs) == cache_path
    assert generated == [cache_path]
    # A valid cached file is reused without regenerating.
    assert await worker._live_opening_audio_path(**kwargs) == cache_path
    assert generated == [cache_path]


def test_write_pcm_wav_uses_unique_temp_files(monkeypatch, tmp_path):
    temp_names = []
    original_replace = Path.replace

    def recording_replace(self, target):
        temp_names.append(self.name)
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", recording_replace)
    path = tmp_path / "opening.wav"

    worker._write_pcm_wav(path, b"\x01\x00")
    worker._write_pcm_wav(path, b"\x01\x00")

    assert len(set(temp_names)) == 2
    assert all(name.endswith(".tmp.wav") for name in temp_names)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["opening.wav"]


def test_gemini_tts_uses_v1beta_api(monkeypatch):
    clients = []

    class FakeModels:
        def generate_content(self, **kwargs):
            part = SimpleNamespace(inline_data=SimpleNamespace(data=b"\x01\x00"))
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))]
            )

    def fake_client(**kwargs):
        clients.append(kwargs)
        return SimpleNamespace(models=FakeModels())

    monkeypatch.setattr(worker.genai, "Client", fake_client)
    monkeypatch.setattr(worker, "_GEMINI_TTS_CACHE", {})

    audio = worker._synthesize_gemini_tts_pcm(
        api_key="key", voice="Kore", language="hi", text="Namaste."
    )

    assert audio == b"\x01\x00"
    # speech_config only exists on v1beta; v1 rejects it with a 400.
    assert clients == [{"api_key": "key", "http_options": clients[0]["http_options"]}]
    assert clients[0]["http_options"].api_version == "v1beta"
