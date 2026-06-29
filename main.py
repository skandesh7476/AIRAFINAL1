"""
main.py — Entry point for the Emotion/MBTI RAG Companion Pet

Two modes:
  --preprocess   Run the data synthesis + preprocessing pipeline (offline, run once)
  (default)      Start the companion (runtime loop)
"""

# --- Preprocessing pipeline (run offline to build the dataset) ---
import os
import json
import traceback
import time
from datetime import datetime, timedelta, timezone
from tempfile import NamedTemporaryFile

import asyncio

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from openai import OpenAI
from zoneinfo import ZoneInfo

# from preprocess import preprocess (Moved to run_preprocessing)
from emotion.engine import analyze_turn, get_current_state
from emotion.models import TurnObservation
from integrations.emotion_language_model import (
    build_external_emotion_context,
    latest_external_emotion,
)
from integrations.openai_params import completion_token_param
from integrations.openai_realtime import OpenAIRealtimeIntegration
from conversation import get_session_state
from conversation import generate_companion_reply
from conversation.humanizer import humanize_reply, humanizer_status, preload_humanizer
# from router.router import Router (Lazy loaded in get_or_create_router)
from tts.prosody import build_speech_plan
from tts.tts import preload_kokoro, synthesize_from_plan, synthesize_text
from reminders.agent import get_reminder_agent
from reminders.models import ReminderAction, ReminderType
from reminders.store import create_reminder_store

# --- Runtime companion modules (uncomment as teammates implement them) ---
# from rag import RAGPipeline                    # Database + RAG toolchain
# from memory.memory import ConversationMemory   # Database + RAG toolchain
# from persona.persona import Persona            # Uses conversation.engine via persona.py
# from tts.tts import synthesize                 # Postprocessing (ElevenLabs)
# from router.router import handle_turn          # Integration

from contextlib import asynccontextmanager
from tts.coqui_engine import preload_coqui


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Background the Coqui preload so it doesn't block server startup
    if os.getenv("AIRA_TTS_ENGINE") == "coqui":
        asyncio.create_task(run_in_threadpool(preload_coqui))
    if os.getenv("AIRA_TTS_ENGINE", "").strip().lower() == "kokoro":
        asyncio.create_task(run_in_threadpool(preload_kokoro))
    if os.getenv("AIRA_HUMANIZER_PRELOAD", "false").strip().lower() in ("1", "true", "yes"):
        asyncio.create_task(run_in_threadpool(preload_humanizer))
    yield


app = FastAPI(title="AIRA Companion Server", lifespan=lifespan)
router_instances: dict[int, object] = {}
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.get("/humanizer/status")
async def humanizer_health():
    return humanizer_status()


class TextTurnRequest(BaseModel):
    text: str
    user_id: int
    visual_context: str | None = None


class MultimodalEmotionRequest(BaseModel):
    heuristic_state: str = "Neutral"
    confidence: int = 50
    face_cues: list[str] = []
    voice_cues: list[str] = []
    text_cues: list[str] = []
    gesture_cues: list[str] = []
    transcript: str = ""
    image_data_url: str | None = None
    user_id: int | None = None
    speech_speed_wpm: float | None = None
    pause_count: int | None = None
    pause_ratio: float | None = None


class ActionDetectionRequest(BaseModel):
    image_data_url: str
    user_id: int | None = None
    context: str | None = None


class EmotionCompanionTextRequest(BaseModel):
    text: str
    user_id: int | None = None
    visual_context: str | None = None
    fast: bool = True


class TranscriptionResponse(BaseModel):
    success: bool
    text: str = ""


class ReminderAgentRequest(BaseModel):
    text: str
    user_id: int
    timezone: str = "UTC"


class ReminderCreateBody(BaseModel):
    user_id: int
    task: str
    title: str | None = None
    reminder_type: ReminderType = ReminderType.ONE_TIME
    scheduled_at: str | None = None
    time_of_day: str | None = None
    days_of_week: list[int] = []
    medication_name: str | None = None
    timezone: str = "UTC"


class ReminderUpdateBody(BaseModel):
    task: str | None = None
    title: str | None = None
    reminder_type: ReminderType | None = None
    scheduled_at: str | None = None
    time_of_day: str | None = None
    days_of_week: list[int] | None = None
    medication_name: str | None = None
    timezone: str | None = None
    is_active: bool | None = None


def run_preprocessing():
    from preprocess import preprocess
    preprocess.preprocess_test()


def run_companion():
    """Runtime: start FastAPI companion server."""
    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)


async def get_or_create_router(user_id: int):
    """Return the active Router for user_id, creating a new one if needed."""
    from router.router import Router
    existing = router_instances.get(user_id)
    if existing is None or not existing.active:
        r = Router(user_id=user_id)
        router_instances[user_id] = r
        loop = asyncio.get_running_loop()
        loop.run_in_executor(None, r.monitor_session)
        print(f"[main] Router initialized for user_id={user_id}")
    return router_instances[user_id]


@app.post("/handle_turn")
async def handle_turn(
    user_id: int = Form(...),
    audio_file: UploadFile = File(...),
    visual_context: str | None = Form(None),
):
    """
    Accept one audio turn from the frontend, run the router pipeline,
    and return a success response.
    """
    router = await get_or_create_router(user_id)

    suffix = os.path.splitext(audio_file.filename or "")[1] or ".wav"
    temp_path = ""
    try:
        with NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = temp_file.name
            contents = await audio_file.read()
            temp_file.write(contents)

        emotion_context = build_external_emotion_context(visual_context)
        await run_in_threadpool(router.handle_turn, temp_path, emotion_context)
        assistant_payload = _latest_assistant_payload(router)
        return {
            "success": True,
            "message": "Audio turn processed successfully.",
            "assistant_text": assistant_payload["text"],
            "assistant_audio_url": assistant_payload["audio_url"],
        }
    except Exception as exc:
        print(f"[main] /handle_turn failed: {exc}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to handle turn: {exc}") from exc
    finally:
        await audio_file.close()
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/handle_turn_text")
async def handle_turn_text(payload: TextTurnRequest):
    """
    Accept typed text from frontend by converting it to a temporary text file,
    then route through the same Router.handle_turn pipeline.
    """
    router = await get_or_create_router(payload.user_id)

    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    temp_path = ""
    try:
        with NamedTemporaryFile(delete=False, suffix=".txt", mode="w", encoding="utf-8") as temp_file:
            temp_path = temp_file.name
            temp_file.write(text)

        obs = _observation_from_visual_context(transcript=text, visual_context=payload.visual_context)
        await run_in_threadpool(
            analyze_turn,
            payload.user_id,
            obs,
            conversation_history=get_session_state(payload.user_id).get("history", []),
        )
        emotion_context = build_external_emotion_context(payload.visual_context, user_id=payload.user_id)
        await run_in_threadpool(router.handle_turn, temp_path, emotion_context)
        assistant_payload = _latest_assistant_payload(router)
        return {
            "success": True,
            "message": "Text turn processed successfully.",
            "assistant_text": assistant_payload["text"],
            "assistant_audio_url": assistant_payload["audio_url"],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to handle text turn: {exc}") from exc
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def _latest_assistant_payload(router: object) -> dict[str, str]:
    """Best-effort fetch of latest response text/audio for the given router's conversation.

    In this codebase, persona writes robot reply to `text_output` on the same
    user transcript row (speaker_role='user'), and TTS updates `audio_output`
    on that row.
    """
    try:
        result = (
            router.memory_router.supabase.table("transcripts")
            .select("text_output, audio_output")
            .eq("conversation_id", router.conv_id)
            .eq("speaker_role", "user")
            .not_.is_("text_output", "null")
            .order("created_at", desc=True)
            .limit(1)
            .execute()
        )
        if result.data:
            row = result.data[0]
            return {
                "text": row.get("text_output", "") or "",
                "audio_url": row.get("audio_output", "") or "",
            }
    except Exception:
        return {"text": "", "audio_url": ""}
    return {"text": "", "audio_url": ""}


@app.post("/transcribe_audio")
async def transcribe_audio(audio_file: UploadFile = File(...)):
    """Transcribe a short browser-recorded audio chunk for wake word and emotion context."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not configured.")

    suffix = os.path.splitext(audio_file.filename or "")[1] or ".webm"
    temp_path = ""
    try:
        contents = await audio_file.read()
        min_audio_bytes = int(os.getenv("AIRA_TRANSCRIBE_MIN_BYTES", "7000"))
        if len(contents) < min_audio_bytes:
            return TranscriptionResponse(success=True, text="")

        with NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = temp_file.name
            temp_file.write(contents)

        client = OpenAI(api_key=api_key)
        with open(temp_path, "rb") as handle:
            transcription_kwargs = {
                "model": os.getenv("AIRA_TRANSCRIBE_MODEL", "gpt-4o-transcribe"),
                "file": handle,
                "language": os.getenv("AIRA_TRANSCRIBE_LANGUAGE", "en"),
            }
            prompt = os.getenv(
                "AIRA_TRANSCRIBE_PROMPT",
                "Transcribe only clear speech spoken by the user. If the audio is silence, background noise, unclear, cut off, or too short to understand, return an empty transcript. Do not guess, infer, complete partial phrases, or add words the user did not say. The assistant wake word is AIRA, pronounced like eye-rah or air-ah.",
            ).strip()
            if prompt:
                transcription_kwargs["prompt"] = prompt
            transcript = await run_in_threadpool(
                client.audio.transcriptions.create,
                **transcription_kwargs,
            )
        text = str(getattr(transcript, "text", "") or "").strip()
        return TranscriptionResponse(success=True, text=text)
    except Exception as exc:
        message = str(exc)
        if (
            "Invalid file format" in message
            or "'duration', 'seconds': 0" in message
            or '"seconds": 0' in message
        ):
            return TranscriptionResponse(success=True, text="")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Audio transcription failed: {exc}") from exc
    finally:
        await audio_file.close()
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@app.get("/external_emotion")
async def external_emotion(user_id: int = 0):
    state = get_current_state(user_id)
    if state:
        payload = state.to_api_dict()
        payload["available"] = True
        payload["source"] = "smoothed_multimodal"
        return payload
    emotion = latest_external_emotion(max_age_seconds=120)
    if not emotion:
        return {"available": False}
    return {
        "available": True,
        "source": "external_csv",
        "emotion": emotion.emotion,
        "current_emotion": emotion.emotion,
        "confidence": emotion.confidence,
        "timestamp": emotion.timestamp,
        "context": emotion.as_context(),
    }


@app.post("/emotion_companion_text")
async def emotion_companion_text(payload: EmotionCompanionTextRequest):
    """
    Lightweight companion endpoint inspired by Emotion-Language-Model's
    companion/aira_companion.py. It uses the latest external emotion CSV plus
    browser emotion context, generates a short reply, and returns TTS audio.
    """
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not configured.")

    user_id = payload.user_id if payload.user_id is not None else 0
    use_fast = payload.fast or os.getenv("AIRA_FAST_MODE", "true").lower() not in ("0", "false", "no")
    prev_fast = os.environ.get("AIRA_FAST_MODE")
    if use_fast:
        os.environ["AIRA_FAST_MODE"] = "true"

    client = OpenAI(api_key=api_key)
    agent_result = None
    state = None
    try:
        if use_fast:
            from conversation.fast import generate_fast_reply, quick_emotion_context

            reply, was_reminder = await run_in_threadpool(
                lambda: generate_fast_reply(
                    client=client,
                    user_text=text,
                    user_id=user_id,
                    timezone_name=os.getenv("AIRA_TIMEZONE", "Asia/Kolkata"),
                )
            )
            if was_reminder:
                agent_result = type("R", (), {"handled": True, "action": ReminderAction.CREATE})()
            emotion_context = quick_emotion_context(text)
            current_emotion = "Neutral"
            visual_obs = _observation_from_visual_context(
                transcript=text,
                visual_context=payload.visual_context,
            )
            if visual_obs.heuristic_state:
                current_emotion = visual_obs.heuristic_state
                emotion_context = f"{emotion_context}\n{_turn_observation_context(visual_obs)}"
            if "sad" in emotion_context.lower():
                current_emotion = "Sad"
            elif "stress" in emotion_context.lower() or "anxious" in emotion_context.lower():
                current_emotion = "Stressed"
            elif "upbeat" in emotion_context.lower():
                current_emotion = "Excited"
        else:
            session_history = get_session_state(user_id).get("history", [])
            obs = _observation_from_visual_context(
                transcript=text,
                visual_context=payload.visual_context,
            )
            state = await run_in_threadpool(
                analyze_turn,
                user_id,
                obs,
                conversation_history=session_history,
            )
            emotion_context = state.as_context()
            external = latest_external_emotion()
            if external:
                emotion_context = f"{emotion_context}\n{external.as_context()}"

            if os.getenv("AIRA_REMINDER_AGENT_IN_CHAT", "true").lower() not in ("0", "false", "no"):
                agent_result = await run_in_threadpool(
                    lambda: get_reminder_agent().handle(user_id, text, client=client)
                )
                if agent_result.handled and agent_result.action != ReminderAction.UNKNOWN:
                    reply = agent_result.message
                else:
                    agent_result = None
                    reply = await run_in_threadpool(
                        lambda: generate_companion_reply(
                            client=client,
                            user_text=text,
                            emotion_context=emotion_context,
                            user_id=user_id,
                        )
                    )
            else:
                reply = await run_in_threadpool(
                    lambda: generate_companion_reply(
                        client=client,
                        user_text=text,
                        emotion_context=emotion_context,
                        user_id=user_id,
                    )
                )
            current_emotion = state.current_emotion

        reminder_handled = bool(agent_result and getattr(agent_result, "handled", False))
        humanized_reply = await run_in_threadpool(
            lambda: humanize_reply(reply, skip=reminder_handled)
        )
        humanizer_used = humanized_reply != reply
        reply = humanized_reply

        speech_plan = build_speech_plan(reply, current_emotion)
        audio_url = ""
        sync_tts = os.getenv("AIRA_SYNC_TTS", "false").lower() in ("1", "true", "yes")
        if sync_tts:
            try:
                audio_path = await run_in_threadpool(lambda: synthesize_from_plan(speech_plan))
                audio_url = f"/static/audio/{os.path.basename(audio_path)}"
            except Exception as tts_exc:
                print(f"[main] TTS failed; returning text fallback: {tts_exc}")
        return {
            "success": True,
            "assistant_text": reply,
            "assistant_speech_text": speech_plan.speech_text,
            "assistant_audio_url": audio_url,
            "speech_speed": speech_plan.speed,
            "emotion_context": emotion_context,
            "emotion_state": state.to_api_dict() if state else {"current_emotion": current_emotion, "fast": use_fast},
            "reminder_handled": reminder_handled,
            "humanizer": {
                **humanizer_status(),
                "used": humanizer_used,
            },
            "fast": use_fast,
        }
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Emotion companion failed: {exc}") from exc
    finally:
        if prev_fast is None:
            os.environ.pop("AIRA_FAST_MODE", None)
        else:
            os.environ["AIRA_FAST_MODE"] = prev_fast


@app.post("/reminders/agent")
async def reminders_agent(payload: ReminderAgentRequest):
    """Parse natural language and create/list/update/delete reminders."""
    api_key = os.getenv("OPENAI_API_KEY")
    client = OpenAI(api_key=api_key) if api_key else None
    try:
        result = await run_in_threadpool(
            lambda: get_reminder_agent().handle(
                payload.user_id,
                payload.text.strip(),
                client=client,
                timezone=payload.timezone,
            )
        )
        return {
            "success": True,
            "handled": result.handled,
            "action": result.action.value,
            "message": result.message,
            "reminder": result.reminder.to_dict() if result.reminder else None,
            "reminders": [r.to_dict() for r in result.reminders],
        }
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Reminder agent failed: {exc}") from exc


@app.get("/reminders/{user_id}")
async def list_reminders(user_id: int):
    store = create_reminder_store()
    items = await run_in_threadpool(store.list_active, user_id)
    return {"reminders": [r.to_dict() for r in items]}


@app.get("/reminders/due/{user_id}")
async def due_reminders(user_id: int, lookback_seconds: int = 90):
    """Return reminders due around the current local time.

    The browser polls this endpoint and announces each due_key once locally.
    One-time reminders can be acknowledged afterward to deactivate them.
    """
    store = create_reminder_store()
    items = await run_in_threadpool(store.list_active, user_id)
    now_utc = datetime.now(timezone.utc)
    due = []
    for reminder in items:
        hit = _due_reminder_payload(reminder, now_utc, lookback_seconds=max(30, lookback_seconds))
        if hit:
            due.append(hit)
    return {"success": True, "now": now_utc.isoformat(), "reminders": due}


@app.post("/reminders/{reminder_id}/ack")
async def acknowledge_reminder(reminder_id: str, user_id: int):
    """Acknowledge a fired reminder. One-time reminders are marked inactive."""
    store = create_reminder_store()
    reminder = await run_in_threadpool(store.get, reminder_id, user_id)
    if not reminder:
        raise HTTPException(status_code=404, detail="Reminder not found.")
    if reminder.reminder_type == ReminderType.ONE_TIME:
        await run_in_threadpool(store.delete, reminder_id, user_id)
    return {"success": True}


@app.post("/reminders")
async def create_reminder(body: ReminderCreateBody):
    from datetime import datetime as dt
    from datetime import time as dt_time
    from uuid import uuid4

    from reminders.models import Reminder

    reminder = Reminder(
        id=str(uuid4()),
        user_id=body.user_id,
        title=body.title or body.task,
        task=body.task,
        reminder_type=body.reminder_type,
        scheduled_at=dt.fromisoformat(body.scheduled_at) if body.scheduled_at else None,
        time_of_day=dt_time.fromisoformat(body.time_of_day) if body.time_of_day else None,
        days_of_week=body.days_of_week,
        medication_name=body.medication_name,
        timezone=body.timezone,
    )
    store = create_reminder_store()
    try:
        saved = await run_in_threadpool(store.create, reminder)
        from reminders import responses

        return {
            "success": True,
            "reminder": saved.to_dict(),
            "message": responses.confirmation_message(saved, created=True),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.patch("/reminders/{reminder_id}")
async def update_reminder(reminder_id: str, user_id: int, body: ReminderUpdateBody):
    from datetime import datetime as dt
    from datetime import time as dt_time

    store = create_reminder_store()
    existing = await run_in_threadpool(store.get, reminder_id, user_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Reminder not found.")

    if body.task is not None:
        existing.task = body.task
    if body.title is not None:
        existing.title = body.title
    if body.reminder_type is not None:
        existing.reminder_type = body.reminder_type
    if body.scheduled_at is not None:
        existing.scheduled_at = dt.fromisoformat(body.scheduled_at)
    if body.time_of_day is not None:
        existing.time_of_day = dt_time.fromisoformat(body.time_of_day)
    if body.days_of_week is not None:
        existing.days_of_week = body.days_of_week
    if body.medication_name is not None:
        existing.medication_name = body.medication_name
    if body.timezone is not None:
        existing.timezone = body.timezone
    if body.is_active is not None:
        existing.is_active = body.is_active

    try:
        saved = await run_in_threadpool(store.update, existing)
        from reminders import responses

        return {
            "success": True,
            "reminder": saved.to_dict(),
            "message": responses.confirmation_message(saved, created=False),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/reminders/{reminder_id}")
async def delete_reminder(reminder_id: str, user_id: int):
    store = create_reminder_store()
    existing = await run_in_threadpool(store.get, reminder_id, user_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Reminder not found.")
    await run_in_threadpool(store.delete, reminder_id, user_id)
    from reminders import responses

    return {
        "success": True,
        "message": responses.delete_message(existing),
    }


@app.get("/emotion_state/{user_id}")
async def emotion_state(user_id: int):
    """Return the current smoothed emotional state for a user."""
    state = get_current_state(user_id)
    if not state:
        return {
            "available": False,
            "current_emotion": "Neutral",
            "confidence": 0,
            "trend": "Not enough history yet",
            "trend_direction": "emerging",
        }
    payload = state.to_api_dict()
    payload["available"] = True
    return payload


@app.post("/analyze_multimodal_emotion")
async def analyze_multimodal_emotion(payload: MultimodalEmotionRequest):
    """
    Multi-modal emotion fusion with rolling smoothing (last 10 interactions).
    Analyzes text sentiment, voice tone, speech speed/pauses, keywords, and history.
    """
    user_id = payload.user_id if payload.user_id is not None else 0
    history = []
    if user_id:
        history = get_session_state(user_id).get("history", [])

    observation = TurnObservation(
        transcript=(payload.transcript or "")[-1200:],
        voice_cues=payload.voice_cues,
        text_cues=payload.text_cues,
        face_cues=payload.face_cues + payload.gesture_cues,
        gesture_cues=payload.gesture_cues,
        heuristic_state=payload.heuristic_state,
        heuristic_confidence=payload.confidence,
        speech_speed_wpm=payload.speech_speed_wpm,
        pause_count=payload.pause_count,
        pause_ratio=payload.pause_ratio,
    )

    try:
        state = await run_in_threadpool(
            analyze_turn,
            user_id,
            observation,
            conversation_history=history,
        )
        result = state.to_api_dict()
        result["available"] = True

        use_llm_emotion = (
            bool(payload.image_data_url)
            or os.getenv("AIRA_EMOTION_USE_LLM", "false").strip().lower() in ("1", "true", "yes")
            or os.getenv("AIRA_LLM_EMOTION_ENABLED", "false").strip().lower() in ("1", "true", "yes")
        )
        if use_llm_emotion:
            llm_hint = await _llm_emotion_hint(payload)
            if llm_hint:
                text_emotion, text_confidence = _emotion_from_text_evidence(payload)
                if text_emotion and (
                    not llm_hint.get("audio_emotion")
                    or str(llm_hint.get("audio_emotion")).strip().lower() in {"neutral", "quiet", "calm", "speech"}
                    or text_confidence > _clean_confidence(llm_hint.get("audio_confidence"), 0)
                ):
                    llm_hint["audio_emotion"] = text_emotion
                    llm_hint["audio_confidence"] = text_confidence
                fused_hint = _fuse_emotion_hint(
                    llm_hint,
                    state.current_emotion,
                    int(result.get("confidence") or payload.confidence or 50),
                )
                result["llm_hint"] = fused_hint
                hint_emotion = fused_hint.get("fused_emotion") or fused_hint.get("emotion") or fused_hint.get("state")
                if hint_emotion:
                    result["current_emotion"] = str(hint_emotion)
                    result["emotion"] = str(hint_emotion)
                if fused_hint.get("confidence") is not None:
                    result["confidence"] = int(fused_hint["confidence"])
                if fused_hint.get("reason"):
                    result["message"] = str(fused_hint["reason"])
                if fused_hint.get("suggestion"):
                    result["check_in"] = str(fused_hint["suggestion"])
        return result
    except Exception as exc:
        print(f"[main] /analyze_multimodal_emotion failed: {exc}")
        traceback.print_exc()
        return {
            "available": False,
            "state": payload.heuristic_state,
            "current_emotion": payload.heuristic_state,
            "confidence": payload.confidence,
            "trend": "Analysis unavailable",
            "trend_direction": "emerging",
            "title": "Local multimodal read",
            "message": str(exc),
            "check_in": "Ask how they are feeling and use cues as supporting context only.",
        }


@app.post("/analyze_action")
async def analyze_action(payload: ActionDetectionRequest):
    """
    Cloud-friendly action detection from a browser camera frame.
    Returns a concise visible-action read with confidence and evidence.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not configured.")
    if not payload.image_data_url.startswith("data:image/"):
        raise HTTPException(status_code=400, detail="image_data_url must be a data:image URL.")

    client = OpenAI(api_key=api_key)
    model = os.getenv("AIRA_ACTION_VISION_MODEL", "gpt-4o")
    prompt = {
        "task": "Identify the visible human action in this single camera frame.",
        "context": payload.context or "",
        "rules": [
            "Return JSON only.",
            "Prefer plain actions like sitting, looking at screen, raising arm, walking away, writing, using phone, drinking, eating, lying down, hand near face, no person visible.",
            "If uncertain, say visible posture unclear and lower confidence.",
            "Do not infer private traits or emotions. Describe only visible action/posture.",
        ],
        "schema": {
            "action": "short action label",
            "confidence": "integer 0-100",
            "description": "one sentence visible description",
            "evidence": ["specific visible cue", "specific visible cue"],
            "suggestion": "short operational note for AIRA",
        },
    }
    try:
        response = await run_in_threadpool(
            client.chat.completions.create,
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a careful visual action detector. Return JSON only.",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": json.dumps(prompt)},
                        {"type": "image_url", "image_url": {"url": payload.image_data_url}},
                    ],
                },
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
            **completion_token_param(model, 180),
        )
        data = json.loads(response.choices[0].message.content or "{}")
        return {
            "available": True,
            "action": str(data.get("action") or "visible posture unclear"),
            "confidence": int(data.get("confidence") or 0),
            "description": str(data.get("description") or ""),
            "evidence": data.get("evidence") if isinstance(data.get("evidence"), list) else [],
            "suggestion": str(data.get("suggestion") or "Use this action cue as supporting context only."),
        }
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Action detection failed: {exc}") from exc


def _reminder_zone(timezone_name: str | None):
    name = timezone_name or os.getenv("AIRA_TIMEZONE", "Asia/Kolkata")
    try:
        return ZoneInfo(name)
    except Exception:
        if name in {"Asia/Kolkata", "Asia/Calcutta"}:
            return timezone(timedelta(hours=5, minutes=30))
        if name == "Asia/Singapore":
            return timezone(timedelta(hours=8))
        return timezone.utc


def _due_reminder_payload(reminder, now_utc: datetime, *, lookback_seconds: int = 90) -> dict | None:
    if not reminder.is_active:
        return None
    zone = _reminder_zone(reminder.timezone)
    now = now_utc.astimezone(zone)
    label = reminder.medication_name or reminder.task or reminder.title or "your reminder"
    message = (
        f"It's time to take {label}."
        if reminder.medication_name or reminder.reminder_type == ReminderType.MEDICATION
        else f"It's time to {label}."
    )

    if reminder.reminder_type == ReminderType.ONE_TIME and reminder.scheduled_at:
        scheduled = reminder.scheduled_at
        if scheduled.tzinfo is None:
            scheduled = scheduled.replace(tzinfo=zone)
        scheduled_local = scheduled.astimezone(zone)
        delta = (now - scheduled_local).total_seconds()
        if -15 <= delta <= max(lookback_seconds, 600):
            return {
                "id": reminder.id,
                "due_key": f"{reminder.id}:{scheduled_local.isoformat()}",
                "message": message,
                "task": reminder.task,
                "medication_name": reminder.medication_name,
                "reminder_type": reminder.reminder_type.value,
                "due_at": scheduled_local.isoformat(),
                "ack_required": True,
            }
        return None

    if not reminder.time_of_day:
        return None

    if reminder.reminder_type == ReminderType.WEEKLY and reminder.days_of_week:
        if now.weekday() not in reminder.days_of_week:
            return None

    due_at = now.replace(
        hour=reminder.time_of_day.hour,
        minute=reminder.time_of_day.minute,
        second=getattr(reminder.time_of_day, "second", 0),
        microsecond=0,
    )
    delta = (now - due_at).total_seconds()
    if -15 <= delta <= lookback_seconds:
        date_key = due_at.strftime("%Y-%m-%dT%H:%M")
        return {
            "id": reminder.id,
            "due_key": f"{reminder.id}:{date_key}",
            "message": message,
            "task": reminder.task,
            "medication_name": reminder.medication_name,
            "reminder_type": reminder.reminder_type.value,
            "due_at": due_at.isoformat(),
            "ack_required": False,
        }
    return None


def _observation_from_visual_context(
    *,
    transcript: str,
    visual_context: str | None,
) -> TurnObservation:
    obs = TurnObservation(
        transcript=transcript,
        heuristic_state="Neutral",
        heuristic_confidence=50,
    )
    if not visual_context:
        return obs

    try:
        data = json.loads(visual_context)
    except json.JSONDecodeError:
        return obs

    if isinstance(data, dict):
        obs.heuristic_state = str(data.get("heuristic_state") or data.get("state") or obs.heuristic_state)
        try:
            obs.heuristic_confidence = int(data.get("confidence") or obs.heuristic_confidence)
        except (TypeError, ValueError):
            pass
        obs.face_cues = list(data.get("face_cues") or [])
        obs.voice_cues = list(data.get("voice_cues") or [])
        obs.text_cues = list(data.get("text_cues") or [])
        if data.get("speech_speed_wpm") is not None:
            obs.speech_speed_wpm = float(data["speech_speed_wpm"])
        if data.get("pause_count") is not None:
            obs.pause_count = int(data["pause_count"])
        if data.get("pause_ratio") is not None:
            obs.pause_ratio = float(data["pause_ratio"])
    return obs


def _turn_observation_context(obs: TurnObservation) -> str:
    parts = [
        f"Visible/mic context: {obs.heuristic_state} ({obs.heuristic_confidence}% confidence)."
    ]
    if obs.face_cues:
        parts.append("Face cues: " + ", ".join(str(item) for item in obs.face_cues[:4]) + ".")
    if obs.voice_cues:
        parts.append("Voice cues: " + ", ".join(str(item) for item in obs.voice_cues[:4]) + ".")
    if obs.text_cues:
        parts.append("Text cues: " + ", ".join(str(item) for item in obs.text_cues[:3]) + ".")
    if obs.speech_speed_wpm:
        parts.append(f"Speech speed: {round(obs.speech_speed_wpm)} wpm.")
    if obs.pause_ratio is not None:
        parts.append(f"Pause ratio: {round(obs.pause_ratio * 100)}%.")
    return " ".join(parts)


def _clean_emotion_label(value: object, fallback: str = "Neutral") -> str:
    allowed = {
        "happy": "Happy",
        "sad": "Sad",
        "lonely": "Lonely",
        "anxious": "Anxious",
        "stressed": "Stressed",
        "angry": "Angry",
        "neutral": "Neutral",
        "excited": "Excited",
        "confused": "Confused",
        "quiet": "Neutral",
        "calm": "Neutral",
        "speech": "Neutral",
    }
    text = str(value or "").strip().lower()
    return allowed.get(text, fallback)


def _clean_confidence(value: object, fallback: int = 45) -> int:
    try:
        return max(1, min(100, int(float(value))))
    except (TypeError, ValueError):
        return fallback


def _emotion_from_text_evidence(payload: MultimodalEmotionRequest) -> tuple[str | None, int]:
    text = " ".join(
        [
            payload.transcript or "",
            " ".join(payload.text_cues or []),
            " ".join(payload.voice_cues or []),
        ]
    ).lower()
    if not text.strip():
        return None, 0
    patterns = [
        ("Angry", 82, ("angry", "mad", "furious", "annoyed", "irritated", "pissed")),
        ("Sad", 82, ("sad", "upset", "cry", "crying", "down", "depressed", "hurt")),
        ("Anxious", 80, ("anxious", "scared", "afraid", "worried", "panic", "nervous")),
        ("Stressed", 78, ("stressed", "stress", "overwhelmed", "tired", "exhausted", "pressure")),
        ("Happy", 80, ("happy", "good", "great", "glad", "nice", "better", "relaxed")),
        ("Excited", 78, ("excited", "amazing", "awesome", "can't wait", "pumped")),
        ("Confused", 75, ("confused", "lost", "don't understand", "unclear", "what is happening")),
        ("Lonely", 78, ("lonely", "alone", "miss", "isolated")),
    ]
    for label, confidence, keywords in patterns:
        if any(keyword in text for keyword in keywords):
            return label, confidence
    return None, 0


def _fuse_emotion_hint(llm_hint: dict, engine_emotion: str, engine_confidence: int) -> dict:
    """Deterministic fusion over visual, audio, and local engine emotion hints."""
    visual = _clean_emotion_label(
        llm_hint.get("visual_emotion") or llm_hint.get("face_emotion") or llm_hint.get("emotion"),
        fallback="Neutral",
    )
    audio = _clean_emotion_label(llm_hint.get("audio_emotion"), fallback="Neutral")
    engine = _clean_emotion_label(engine_emotion, fallback="Neutral")

    visual_conf = _clean_confidence(llm_hint.get("visual_confidence"), fallback=_clean_confidence(llm_hint.get("confidence"), 50))
    audio_conf = _clean_confidence(llm_hint.get("audio_confidence"), fallback=35)
    engine_conf = _clean_confidence(engine_confidence, fallback=45)

    scores: dict[str, float] = {}

    def add(label: str, confidence: int, weight: float) -> None:
        if label == "Neutral" and confidence < 65:
            weight *= 0.55
        scores[label] = scores.get(label, 0.0) + confidence * weight

    add(visual, visual_conf, 0.50)
    add(audio, audio_conf, 0.30)
    add(engine, engine_conf, 0.20)

    if visual == audio and visual != "Neutral":
        scores[visual] = scores.get(visual, 0.0) + 18
    if visual != "Neutral" and audio == "Neutral" and visual_conf >= 55:
        scores[visual] = scores.get(visual, 0.0) + 8
    if audio != "Neutral" and visual == "Neutral" and audio_conf >= 65:
        scores[audio] = scores.get(audio, 0.0) + 8

    fused = max(scores.items(), key=lambda item: item[1])[0] if scores else "Neutral"
    fused_score = scores.get(fused, 0.0)
    total = max(1.0, sum(scores.values()))
    confidence = max(15, min(95, round((fused_score / total) * 100)))
    if fused != "Neutral":
        confidence = max(confidence, min(90, round(max(visual_conf if visual == fused else 0, audio_conf if audio == fused else 0, engine_conf if engine == fused else 0) * 0.9)))

    reason = str(llm_hint.get("reason") or "").strip()
    fusion_reason = (
        f"Fusion used visual={visual} ({visual_conf}%), "
        f"audio={audio} ({audio_conf}%), engine={engine} ({engine_conf}%)."
    )
    if reason:
        reason = f"{reason} {fusion_reason}"
    else:
        reason = fusion_reason

    fused_hint = dict(llm_hint)
    fused_hint.update(
        {
            "visual_emotion": visual,
            "visual_confidence": visual_conf,
            "audio_emotion": audio,
            "audio_confidence": audio_conf,
            "fused_emotion": fused,
            "emotion": fused,
            "confidence": confidence,
            "reason": reason,
            "fusion_scores": {key: round(value, 2) for key, value in scores.items()},
        }
    )
    return fused_hint


async def _llm_emotion_hint(payload: MultimodalEmotionRequest) -> dict | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    allowed = "Happy, Sad, Lonely, Anxious, Stressed, Angry, Neutral, Excited, Confused"
    client = OpenAI(api_key=api_key)
    observations = {
        "heuristic_state": payload.heuristic_state,
        "heuristic_confidence": payload.confidence,
        "face_cues": payload.face_cues,
        "voice_cues": payload.voice_cues,
        "text_cues": payload.text_cues,
        "transcript": payload.transcript[-800:],
        "speech_speed_wpm": payload.speech_speed_wpm,
        "pause_ratio": payload.pause_ratio,
    }
    try:
        user_content: list[dict] = [
            {
                "type": "text",
                "text": (
                    "Return JSON with keys visual_emotion, visual_confidence, audio_emotion, "
                    "audio_confidence, fused_emotion, emotion, confidence, reason, suggestion. "
                    f"Allowed emotions: {allowed}. Analyze the visible facial expression, "
                    "posture, and supplied voice/text cues separately before fusing them. "
                    "Judge the current frame and recent speech only; do not keep the previous emotion unless the current evidence supports it. "
                    "Be sensitive to visible expression changes: "
                    "smile or bright eyes can be Happy/Excited, downturned mouth or withdrawn posture can be Sad, "
                    "furrowed brow or tense jaw can be Angry/Stressed, widened eyes can be Anxious/Confused/Excited depending on cues. "
                    "For audio, prioritize transcribed words and speaking pattern; use energy/pause cues only as support. "
                    "Use Neutral only when the face, words, and cues are genuinely neutral or unclear. "
                    "If evidence is mixed, choose the strongest current emotion and explain the conflict briefly in reason. "
                    "Make confidence an integer 1-100. emotion must equal fused_emotion. "
                    "Do not infer identity or private traits; describe visible cues only."
                ),
            },
            {"type": "text", "text": json.dumps(observations)},
        ]
        if payload.image_data_url:
            user_content.append({"type": "image_url", "image_url": {"url": payload.image_data_url}})
        model = os.getenv("AIRA_EMOTION_LLM_MODEL", os.getenv("AIRA_LLM_EMOTION_MODEL", "gpt-4o"))
        response = await run_in_threadpool(
            client.chat.completions.create,
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You infer a user's likely emotion for a companion app. "
                        "Return JSON only."
                    ),
                },
                {"role": "user", "content": user_content},
            ],
            response_format={"type": "json_object"},
            temperature=0.2,
            **completion_token_param(model, 260),
        )
        return json.loads(response.choices[0].message.content or "{}")
    except Exception:
        return None


@app.websocket("/realtime")
async def realtime_endpoint(websocket: WebSocket, user_id: int = 0):
    """
    WebSocket bridge for OpenAI Realtime API.
    Provides low-latency, voice-to-voice interaction with AIRA.
    """
    await websocket.accept()
    integration = OpenAIRealtimeIntegration(websocket, user_id=user_id)
    await integration.run()


# --- Serve built frontend (for demo) ---
_STATIC = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(_STATIC):
    app.mount("/static", StaticFiles(directory=_STATIC), name="static")

    @app.get("/")
    async def aira_demo_home():
        demo_page = os.path.join(_STATIC, "aira_demo.html")
        if os.path.exists(demo_page):
            return FileResponse(demo_page, headers={"Cache-Control": "no-store"})
        voice_page = os.path.join(_STATIC, "aira_voice.html")
        if os.path.exists(voice_page):
            return FileResponse(voice_page, headers={"Cache-Control": "no-store"})
        return FileResponse(os.path.join(_STATIC, "camera_test.html"), headers={"Cache-Control": "no-store"})

_DIST = os.path.join(os.path.dirname(__file__), "frontend", "dashboard", "dist")
if os.path.exists(_DIST):
    app.mount("/assets", StaticFiles(directory=os.path.join(_DIST, "assets")), name="assets")

    @app.get("/{full_path:path}")
    async def serve_frontend(full_path: str):
        return FileResponse(os.path.join(_DIST, "index.html"))


if __name__ == "__main__":
    import sys
    if "--preprocess" in sys.argv:
        run_preprocessing()
    else:
        run_companion()
