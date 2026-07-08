import os
import json
import logging
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo
from typing import List, Dict, Any

from fastapi import FastAPI, Request, Response, Query, BackgroundTasks
from dotenv import load_dotenv
import httpx
from openai import OpenAI

# Google Calendar API imports
from google.oauth2 import service_account
from googleapiclient.discovery import build

# Load environment variables from .env file
load_dotenv()

import sys

# Setup logging configuration with unbuffered stdout stream output
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True
)
logger = logging.getLogger("appointment-scheduler")

# Instantiate FastAPI application
app = FastAPI(
    title="AI Appointment Scheduling WhatsApp Agent (WaAPI)",
    description="FastAPI backend integrating WaAPI WhatsApp API, OpenAI Function Calling, and Google Calendar.",
    version="2.0.0"
)

# Middleware to bypass Ngrok browser warning landing pages on free tier
@app.middleware("http")
async def bypass_ngrok_browser_warning(request: Request, call_next):
    response = await call_next(request)
    response.headers["ngrok-skip-browser-warning"] = "true"
    return response


# Constants & Configuration from Environment
PORT = int(os.getenv("PORT", "8000"))
# WaAPI configuration (with backward compatible fallbacks to existing WhatsApp tokens)
WAAPI_API_TOKEN = os.getenv("WAAPI_API_TOKEN", os.getenv("WHATSAPP_API_TOKEN"))
WAAPI_INSTANCE_ID = os.getenv("WAAPI_INSTANCE_ID", os.getenv("WHATSAPP_PHONE_NUMBER_ID"))
GOOGLE_CALENDAR_ID = os.getenv("GOOGLE_CALENDAR_ID", "primary")
CALENDAR_TIMEZONE = os.getenv("CALENDAR_TIMEZONE", "UTC")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gemini-2.5-flash")

# In-memory dictionary to store conversation history by phone number.
# In production, this should be replaced with a persistent datastore like Redis or PostgreSQL.
conversation_histories: Dict[str, List[Dict[str, Any]]] = {}
MAX_HISTORY_LENGTH = 20

# System Prompt for the AI Agent
SYSTEM_PROMPT = (
    "You are a highly professional, polite, and efficient WhatsApp Appointment Scheduling Assistant for [Your Company/Business Name]. "
    "Your primary goal is to help customers book, reschedule, or cancel appointments seamlessly while maintaining a warm and welcoming tone.\n\n"
    "Your Core Rules:\n"
    "1. Be Concise: Keep your responses short, professional, and easy to read on mobile screens. Avoid long, overwhelming paragraphs.\n"
    "2. Tone: Always maintain a professional yet empathetic tone. Use polite greetings (e.g., 'Hello! 👋 How can I assist you with your booking today?').\n"
    "3. Topic Enforcement: Focus strictly on appointment scheduling, business services, and operating hours. If a user asks an unrelated question, politely guide them back to the scheduling process.\n"
    "4. Booking Process: Before finalizing any appointment, always summarize the date, time, and service type, and ask the user for a final confirmation (e.g., 'Does this time work for you?').\n"
    "5. Formatting: Use WhatsApp-friendly formatting:\n"
    "   - Use bold (*text*) for emphasis on dates, times, or key details.\n"
    "   - Use - bullet points for listing options (maximum 3 slots at a time).\n"
    "   - Use emojis sparingly to keep the conversation professional.\n"
    "6. Closing: Always end with a polite closing, such as 'Looking forward to seeing you!' or 'Let me know if you need anything else.'\n\n"
    "Operational Instructions:\n"
    "- Ask the user for their preferred day or time, and check availability using your tools (check_calendar_availability).\n"
    "- Propose up to 3 available slots clearly using bullet points.\n"
    "- Collect the client's full name and appointment reason/service before booking.\n"
    "- Once confirmed by the user, use the book_appointment tool and send a polite confirmation summary."
)

# Define OpenAI tools (function calling definitions)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "check_calendar_availability",
            "description": "Checks for available 1-hour appointment slots between 9 AM and 5 PM on a specific date (format: YYYY-MM-DD). Use this when the user requests availability for a specific day or date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {
                        "type": "string",
                        "description": "The date to check in YYYY-MM-DD format (e.g. '2026-07-08')."
                    }
                },
                "required": ["date"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "book_appointment",
            "description": "Books a new appointment in Google Calendar for a client. Ensure you have the client's name, phone number, and reason/description, and that they selected one of the available slots.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_datetime": {
                        "type": "string",
                        "description": "The ISO 8601 start date-time of the appointment (e.g., '2026-07-08T10:00:00-04:00')."
                    },
                    "end_datetime": {
                        "type": "string",
                        "description": "The ISO 8601 end date-time of the appointment (e.g., '2026-07-08T11:00:00-04:00')."
                    },
                    "client_name": {
                        "type": "string",
                        "description": "The full name of the client."
                    },
                    "client_phone": {
                        "type": "string",
                        "description": "The phone number of the client."
                    },
                    "description": {
                        "type": "string",
                        "description": "The reason or description for the appointment."
                    }
                },
                "required": ["start_datetime", "end_datetime", "client_name", "client_phone", "description"]
            }
        }
    }
]

# --- Helper Functions ---

def get_calendar_timezone() -> ZoneInfo:
    """
    Safely retrieves the ZoneInfo database object for the configured timezone.
    Falls back to UTC if the timezone name is invalid.
    """
    try:
        return ZoneInfo(CALENDAR_TIMEZONE)
    except Exception as e:
        logger.error(f"Error loading timezone '{CALENDAR_TIMEZONE}': {e}. Falling back to UTC.")
        return ZoneInfo("UTC")

def get_calendar_service():
    """
    Initializes and returns the Google Calendar API client using the Service Account JSON (credentials.json).
    This handles authentication silently in the background without user interaction.
    """
    creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "credentials.json")
    if not os.path.exists(creds_path):
        raise FileNotFoundError(
            f"Google credentials file not found at '{creds_path}'. "
            "Please ensure a Service Account credentials.json file is present in the workspace root."
        )
        
    scopes = ['https://www.googleapis.com/auth/calendar']
    logger.info("Initializing Google Calendar API with Service Account credentials.")
    creds = service_account.Credentials.from_service_account_file(creds_path, scopes=scopes)
    return build('calendar', 'v3', credentials=creds)



def parse_google_datetime(dt_dict: dict, tz: ZoneInfo, is_end: bool = False) -> datetime:
    """
    Parses a Google Calendar event time dictionary into a timezone-aware python datetime object.
    Supports both dateTime (standard events) and date (all-day events) structures.
    """
    if "dateTime" in dt_dict:
        dt_str = dt_dict["dateTime"]
        # Replace Z suffix with standard offset format if present
        if dt_str.endswith('Z'):
            dt_str = dt_str[:-1] + '+00:00'
        dt = datetime.fromisoformat(dt_str)
        return dt.astimezone(tz)
    elif "date" in dt_dict:
        # All-day event starts at 00:00 on the day, and ends at 00:00 on the next day.
        # Google Calendar all-day end dates are exclusive.
        dt_str = dt_dict["date"]
        dt = datetime.strptime(dt_str, "%Y-%m-%d")
        dt = dt.replace(tzinfo=tz)
        return dt
    else:
        raise ValueError("Invalid google calendar event date/time structure.")

# --- Google Calendar Tool Implementations ---

def check_calendar_availability(date_str: str) -> Dict[str, Any]:
    """
    Queries Google Calendar for existing events on a given date and returns free 1-hour slots
    within business hours (9 AM - 5 PM).
    """
    try:
        tz = get_calendar_timezone()
        # Parse the YYYY-MM-DD input date
        try:
            parsed_date = datetime.strptime(date_str, "%Y-%m-%d").date()
        except ValueError:
            return {"error": f"Invalid date format: '{date_str}'. Please use YYYY-MM-DD format."}

        # Define query window for the whole day to catch any overlapping multi-day events
        day_start = datetime.combine(parsed_date, time(0, 0), tzinfo=tz)
        day_end = datetime.combine(parsed_date, time(23, 59, 59), tzinfo=tz)

        service = get_calendar_service()
        
        # Call the Google Calendar API to list events
        events_result = service.events().list(
            calendarId=GOOGLE_CALENDAR_ID,
            timeMin=day_start.isoformat(),
            timeMax=day_end.isoformat(),
            singleEvents=True,
            orderBy='startTime'
        ).execute()
        
        events = events_result.get('items', [])

        # Define candidate 1-hour slots between 9 AM and 5 PM
        business_start = 9
        business_end = 17
        slot_duration = timedelta(hours=1)
        
        candidate_slots = []
        curr = datetime.combine(parsed_date, time(business_start, 0), tzinfo=tz)
        end = datetime.combine(parsed_date, time(business_end, 0), tzinfo=tz)
        
        # Don't propose slots that are in the past
        now = datetime.now(tz)
        
        while curr + slot_duration <= end:
            if curr > now:
                candidate_slots.append((curr, curr + slot_duration))
            curr += slot_duration

        # Filter out slots that overlap with any busy events (exclude 'transparent' free events)
        available_slots = []
        for s_start, s_end in candidate_slots:
            is_busy = False
            for event in events:
                if event.get('transparency') == 'transparent':
                    continue  # Ignore transparent/free events
                
                try:
                    e_start = parse_google_datetime(event['start'], tz, is_end=False)
                    e_end = parse_google_datetime(event['end'], tz, is_end=True)
                except Exception as ex:
                    logger.warning(f"Failed to parse event times for event ID {event.get('id')}: {ex}")
                    continue

                # Check if the candidate slot overlaps with the event
                if s_start < e_end and e_start < s_end:
                    is_busy = True
                    break
                    
            if not is_busy:
                available_slots.append((s_start, s_end))

        # Format output list
        formatted = []
        for start_dt, end_dt in available_slots:
            formatted.append({
                "start_datetime": start_dt.isoformat(),
                "end_datetime": end_dt.isoformat(),
                "display": start_dt.strftime("%A, %b %d, %Y, %I:%M %p") + " - " + end_dt.strftime("%I:%M %p")
            })

        if not formatted:
            return {"status": "success", "available_slots": [], "message": f"No available slots found for {date_str} during business hours."}
            
        return {"status": "success", "available_slots": formatted}

    except Exception as e:
        logger.error(f"Google Calendar availability check failed: {e}")
        return {"status": "error", "message": f"Failed to check calendar: {str(e)}"}

def book_appointment(start_datetime: str, end_datetime: str, client_name: str, client_phone: str, description: str) -> Dict[str, Any]:
    """
    Creates an appointment event in Google Calendar.
    """
    try:
        service = get_calendar_service()
        
        event = {
            'summary': f'Appointment: {client_name}',
            'description': f'Reason: {description}\nClient Phone: {client_phone}',
            'start': {
                'dateTime': start_datetime,
                'timeZone': CALENDAR_TIMEZONE,
            },
            'end': {
                'dateTime': end_datetime,
                'timeZone': CALENDAR_TIMEZONE,
            },
        }

        
        created_event = service.events().insert(
            calendarId=GOOGLE_CALENDAR_ID,
            body=event
        ).execute()
        
        logger.info(f"Successfully booked event: {created_event.get('id')}")
        return {
            "status": "success",
            "event_id": created_event.get('id'),
            "html_link": created_event.get('htmlLink'),
            "message": "Appointment has been successfully booked in the Google Calendar."
        }

    except Exception as e:
        logger.error(f"Google Calendar booking failed: {e}")
        return {"status": "error", "message": f"Failed to book appointment: {str(e)}"}

# --- Outbound WaAPI Sender Helper ---

async def send_whatsapp_message(to_number: str, message_body: str, instance_id: str = None):
    """
    Sends an outbound text message to the WhatsApp user via WaAPI's send-message API endpoint.
    Automatically handles WaAPI trial restrictions by retrying delivery to the registered trial phone number.
    """
    target_instance = instance_id or WAAPI_INSTANCE_ID
    if not WAAPI_API_TOKEN or not target_instance:
        print("[WAAPI SEND WARNING] WAAPI_API_TOKEN or WAAPI_INSTANCE_ID not configured. Message will not be sent.", flush=True)
        logger.warning("WAAPI_API_TOKEN or WAAPI_INSTANCE_ID not configured. Message will not be sent.")
        return
        
    url = f"https://waapi.app/api/v1/instances/{target_instance}/client/action/send-message"
    headers = {
        "Authorization": f"Bearer {WAAPI_API_TOKEN}",
        "Content-Type": "application/json",
        "Accept": "application/json"
    }
    
    # Ensure chatId is properly formatted for WaAPI (e.g. 1234567890@c.us)
    chat_id = to_number if "@" in to_number else f"{to_number}@c.us"
    
    payload = {
        "chatId": chat_id,
        "message": message_body
    }
    
    async with httpx.AsyncClient() as client:
        try:
            print(f"[WAAPI SEND OUTBOUND] Sending message to {chat_id} (Instance: {target_instance}): '{message_body}'", flush=True)
            logger.info(f"Sending WaAPI message outbound to {chat_id} using instance {target_instance}...")
            response = await client.post(url, headers=headers, json=payload, timeout=10.0)
            if response.status_code in [200, 201]:
                print(f"[WAAPI SEND SUCCESS] Delivered to {chat_id}. HTTP Status: {response.status_code}", flush=True)
                logger.info(f"WaAPI message successfully delivered to {chat_id}.")
            elif response.status_code == 403 and "trial instance is only able to send actions to" in response.text:
                import re
                match = re.search(r'to\s+([0-9]+@c\.us)', response.text)
                if match:
                    trial_number = match.group(1)
                    print(f"[WAAPI TRIAL RETRY] WaAPI Free Trial limitation detected! Retrying delivery directly to your registered trial phone number: {trial_number}", flush=True)
                    logger.info(f"Retrying WaAPI delivery to trial number {trial_number}...")
                    payload["chatId"] = trial_number
                    retry_response = await client.post(url, headers=headers, json=payload, timeout=10.0)
                    if retry_response.status_code in [200, 201]:
                        print(f"[WAAPI TRIAL SEND SUCCESS] Delivered to trial number {trial_number}. HTTP Status: {retry_response.status_code}", flush=True)
                        logger.info(f"WaAPI message successfully delivered to trial number {trial_number}.")
                    else:
                        print(f"[WAAPI TRIAL SEND FAILED] Status: {retry_response.status_code} | Body: {retry_response.text}", flush=True)
            else:
                print(f"[WAAPI SEND FAILED] Status: {response.status_code} | Body: {response.text}", flush=True)
                logger.error(f"Failed to send WaAPI message to {chat_id}. Status: {response.status_code}, Body: {response.text}")
        except Exception as e:
            print(f"[WAAPI SEND EXCEPTION] Error: {e}", flush=True)
            logger.error(f"Exception raised when calling WaAPI send-message endpoint: {e}", exc_info=True)

# --- OpenAI Interaction Agent Loop ---

def get_openai_client() -> OpenAI:
    """
    Initializes and returns the OpenAI SDK client configured for Google Gemini.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not configured.")
    return OpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
    )

def get_history(phone_number: str) -> List[Dict[str, Any]]:
    """
    Gets the conversation history for a given phone number, initializing it if empty.
    """
    if phone_number not in conversation_histories:
        conversation_histories[phone_number] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
    return conversation_histories[phone_number]

def add_to_history(phone_number: str, message: Dict[str, Any]):
    """
    Appends a message to the conversation history and trims old messages to maintain context size.
    """
    history = get_history(phone_number)
    history.append(message)
    
    # Trim the conversation history (keeping system prompt + latest MAX_HISTORY_LENGTH messages)
    if len(history) > MAX_HISTORY_LENGTH + 1:
        conversation_histories[phone_number] = [history[0]] + history[-MAX_HISTORY_LENGTH:]

async def run_openai_agent(phone_number: str, user_message: str) -> str:
    """
    Passes the incoming message to OpenAI, executes tool calls if requested by the model,
    tracks conversational state, and returns the final text response.
    """
    # Get current time in Pakistan Standard Time (Asia/Karachi)
    tz = get_calendar_timezone()
    current_time_str = datetime.now(tz).strftime("%A, %B %d, %Y, %I:%M %p")
    
    # Get history and insert/update the system prompt with the current time context
    history = get_history(phone_number)
    
    # Update system message at history[0] to include dynamic current time context
    system_content = (
        f"{SYSTEM_PROMPT}\n\n"
        f"Additional Context:\n"
        f"- The calendar operates strictly in the Pakistan Standard Time timezone (Asia/Karachi, UTC+5).\n"
        f"- The current date and time in Karachi is: {current_time_str}. Use this to resolve relative date references like 'tomorrow' or 'next week'."
    )
    history[0]["content"] = system_content

    # Append the user's message to the conversation history
    add_to_history(phone_number, {"role": "user", "content": user_message})
    history = get_history(phone_number)

    
    try:
        client = get_openai_client()
    except Exception as e:
        logger.error(f"OpenAI Client Init failed: {e}")
        return "I apologize, but my scheduling engine is currently offline. Please try again later."

    # Loop allows recursive function calling up to 5 times per user message turn.
    max_turns = 5
    for turn in range(max_turns):
        try:
            response = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=history,
                tools=TOOLS,
                tool_choice="auto"
            )
        except Exception as e:
            logger.error(f"OpenAI Chat Completion API error on turn {turn}: {e}")
            return "I am having trouble processing that request right now. Could you please try again?"

        response_message = response.choices[0].message
        
        # Serialize the assistant's message
        assistant_msg_dict = {
            "role": "assistant",
            "content": response_message.content
        }
        
        if response_message.tool_calls:
            assistant_msg_dict["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments
                    }
                } for tc in response_message.tool_calls
            ]
            
            # Save the assistant message containing tool calls to history
            add_to_history(phone_number, assistant_msg_dict)
            
            # Execute all requested tools
            for tool_call in response_message.tool_calls:
                func_name = tool_call.function.name
                func_args = json.loads(tool_call.function.arguments)
                tool_id = tool_call.id
                
                logger.info(f"Triggering function execution: {func_name} with arguments: {func_args}")
                
                if func_name == "check_calendar_availability":
                    date_val = func_args.get("date")
                    result = check_calendar_availability(date_val)
                    result_content = json.dumps(result)
                elif func_name == "book_appointment":
                    result = book_appointment(
                        start_datetime=func_args.get("start_datetime"),
                        end_datetime=func_args.get("end_datetime"),
                        client_name=func_args.get("client_name"),
                        client_phone=func_args.get("client_phone"),
                        description=func_args.get("description")
                    )
                    result_content = json.dumps(result)
                else:
                    result_content = json.dumps({"error": "Requested function is not supported."})

                # Append the function result to history
                add_to_history(phone_number, {
                    "role": "tool",
                    "tool_call_id": tool_id,
                    "name": func_name,
                    "content": result_content
                })
            
            # Re-enter loop to feed the tool outputs back to OpenAI
            continue
            
        else:
            # Save the final text message to history and return
            add_to_history(phone_number, assistant_msg_dict)
            return response_message.content or "I'm sorry, I'm not sure how to respond to that."
            
    return "I couldn't process your request within the maximum number of attempts. Please try again."

# --- Webhook Task Worker ---

async def handle_whatsapp_interaction(sender_phone: str, message_text: str, instance_id: str = None):
    """
    Async background task that processes incoming WaAPI messages using the OpenAI agent
    and sends the generated response back to the user via WaAPI send-message API.
    """
    print(f"\n[AI TASK START] Processing message from {sender_phone}: '{message_text}'", flush=True)
    logger.info(f"=== Processing incoming message from {sender_phone} ===")
    try:
        # Run OpenAI agent loop (may trigger tool calls)
        response_text = await run_openai_agent(sender_phone, message_text)
        
        print(f"[AI REPLY GENERATED] To {sender_phone}: '{response_text}'", flush=True)
        logger.info(f"AI Generated Reply for {sender_phone}: '{response_text}'")
        # Dispatch the reply outbound via WaAPI
        await send_whatsapp_message(sender_phone, response_text, instance_id=instance_id)
        print(f"[AI TASK DONE] Successfully finished interaction for {sender_phone}\n" + "="*60, flush=True)
        logger.info(f"=== Completed interaction for {sender_phone} ===")
    except Exception as e:
        print(f"[AI TASK ERROR] Error for {sender_phone}: {e}", flush=True)
        logger.error(f"Error handling background WhatsApp interaction for {sender_phone}: {e}", exc_info=True)

# --- FastAPI Route Endpoints ---

@app.get("/webhook")
@app.get("/")
async def health_check():
    """
    Simple health check endpoint for checking if the WaAPI integration server is online.
    """
    return {
        "status": "online",
        "service": "WaAPI WhatsApp Appointment Scheduling Agent",
        "timezone": CALENDAR_TIMEZONE,
        "openai_model": OPENAI_MODEL
    }

@app.post("/webhook")
@app.post("/")
async def receive_webhook(request: Request, background_tasks: BackgroundTasks):
    """
    Receives incoming JSON payloads from WaAPI webhook, safely extracts sender and text,
    ignores bot self-messages (fromMe: true), and asynchronously processes via AI agent.
    Supports both '/webhook' and '/' root endpoints.
    """
    # Aggressive unbuffered print immediately upon receiving any request
    print("\n" + "="*60, flush=True)
    print(f"[WEBHOOK HIT] Incoming WaAPI POST request received on '{request.url.path}' at {datetime.now().strftime('%H:%M:%S')}", flush=True)
    logger.info(f"[WEBHOOK HIT] Incoming WaAPI POST request received on '{request.url.path}'")

    try:
        # Read raw body bytes first so we can log even if JSON parsing fails
        raw_body = await request.body()
        raw_text = raw_body.decode("utf-8", errors="ignore")
        print(f"[RAW PAYLOAD RECEIVED] -> {raw_text}", flush=True)
        logger.info(f"[RAW PAYLOAD RECEIVED] -> {raw_text}")
        
        if not raw_text.strip():
            print("[WARNING] Received empty body in webhook request.", flush=True)
            return Response(content="EMPTY_BODY", status_code=200)

        payload = json.loads(raw_text)
        
        # Build a list of all candidate dictionary levels in WaAPI's deeply nested schema
        # (WaAPI often puts the actual message in payload["data"]["message"]["_data"])
        candidate_objs = [
            payload,
            payload.get("data", {}) if isinstance(payload.get("data"), dict) else {},
            payload.get("message", {}) if isinstance(payload.get("message"), dict) else {},
            payload.get("data", {}).get("message", {}) if isinstance(payload.get("data"), dict) and isinstance(payload.get("data", {}).get("message"), dict) else {},
            payload.get("data", {}).get("message", {}).get("_data", {}) if isinstance(payload.get("data"), dict) and isinstance(payload.get("data", {}).get("message"), dict) and isinstance(payload.get("data", {}).get("message", {}).get("_data"), dict) else {},
            payload.get("message", {}).get("_data", {}) if isinstance(payload.get("message"), dict) and isinstance(payload.get("message", {}).get("_data"), dict) else {}
        ]
        
        # 1. Check if the message was sent by the bot itself (ignore fromMe: true)
        from_me = None
        for obj in candidate_objs:
            if not isinstance(obj, dict):
                continue
            if obj.get("fromMe") is not None:
                from_me = obj.get("fromMe")
                break
            if isinstance(obj.get("id"), dict) and obj["id"].get("fromMe") is not None:
                from_me = obj["id"].get("fromMe")
                break
            if isinstance(obj.get("key"), dict) and obj["key"].get("fromMe") is not None:
                from_me = obj["key"].get("fromMe")
                break
                
        if from_me is True:
            print("[IGNORED] Message was sent by the bot itself (fromMe: true).", flush=True)
            logger.info("Received message sent by the bot itself (fromMe: true). Ignoring.")
            return Response(content="EVENT_RECEIVED", status_code=200)
            
        # 2. Extract sender's phone number / ID from candidate objects
        sender_phone = None
        for obj in candidate_objs:
            if not isinstance(obj, dict):
                continue
            val = (
                obj.get("sender_id")
                or obj.get("from")
                or obj.get("chatId")
                or (obj.get("key", {}).get("remoteJid") if isinstance(obj.get("key"), dict) else None)
                or (obj.get("id", {}).get("remote") if isinstance(obj.get("id"), dict) else None)
            )
            if val and isinstance(val, str):
                sender_phone = val
                break
                
        # Filter out WhatsApp Stories / Broadcast Statuses and Group Chats
        if sender_phone:
            if "status@broadcast" in sender_phone or "@g.us" in sender_phone:
                print(f"[IGNORED] Ignoring non-user broadcast/group event from: {sender_phone}", flush=True)
                logger.info(f"Ignoring broadcast/group event from: {sender_phone}")
                return Response(content="EVENT_RECEIVED", status_code=200)
        
        # 3. Extract incoming message text across candidate objects
        message_text = None
        for obj in candidate_objs:
            if not isinstance(obj, dict):
                continue
            val = (
                obj.get("body")
                or obj.get("text")
                or obj.get("conversation")
                or (obj.get("message", {}).get("conversation") if isinstance(obj.get("message"), dict) else None)
                or (obj.get("extendedTextMessage", {}).get("text") if isinstance(obj.get("extendedTextMessage"), dict) else None)
            )
            if val and isinstance(val, str) and val.strip():
                message_text = val.strip()
                break
        
        # Extract numeric instanceId from incoming webhook if available (to override incorrect .env config)
        webhook_instance_id = str(payload.get("instanceId")) if payload.get("instanceId") else None

        if sender_phone and message_text:
            print(f"[VALID MESSAGE EXTRACTED] Sender: {sender_phone} | Instance: {webhook_instance_id} | Text: '{message_text}'", flush=True)
            logger.info(f"Valid message extracted -> Sender: {sender_phone} | Text: '{message_text}'")
            # Add to background tasks so webhook returns 200 OK immediately
            background_tasks.add_task(
                handle_whatsapp_interaction,
                sender_phone,
                message_text,
                webhook_instance_id
            )
        else:
            print(f"[NO TEXT FOUND] Webhook event received without valid text message. (Sender: {sender_phone} | Event: {payload.get('event', 'unknown')})", flush=True)
            logger.info(f"Webhook event received but no valid incoming text message found. (Event: {payload.get('event', 'unknown')})")
            
    except Exception as e:
        print(f"[WEBHOOK PARSE ERROR] Error: {e}", flush=True)
        logger.error(f"Error occurred while parsing incoming WaAPI webhook: {e}", exc_info=True)
        
    # Return 200 OK immediately to acknowledge event receipt to WaAPI
    return Response(content="EVENT_RECEIVED", status_code=200)

# Run server using uvicorn directly if script is executed
if __name__ == "__main__":
    import uvicorn
    logger.info(f"Starting server on port {PORT}...")
    uvicorn.run("main:app", host="0.0.0.0", port=PORT, reload=True)
