import os
import re
import json
import tempfile
from datetime import datetime
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write as write_wav
import librosa
from faster_whisper import WhisperModel
import ollama

MODEL_NAME = "buddy-eurollm9b"
HISTORY_FILE = "local_chat_history.json"
SAMPLE_RATE = 16000

print("1. Loading local Whisper...", flush=True)
whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
print(f"2. Connected to local Ollama ({MODEL_NAME}). Ready!\n", flush=True)

SYSTEM_PROMPT = (
    "You are Buddy, a warm, non-clinical peer wellbeing companion for university students in the Netherlands. "
    "Before replying, reason step-by-step inside <triage> tags and assign TIER_1, TIER_2, or TIER_3. "
    "Then reply in 2-3 empathetic sentences in the EXACT SAME LANGUAGE as the user. "
    "Never diagnose medical or mental health conditions. If crisis resources are mentioned, only reference Dutch services (113 / 0800-0113 or the university student psychologist)."
)

LANG_MAP = {
    "bg": "Bulgarian", "hr": "Croatian", "cs": "Czech", "da": "Danish",
    "nl": "Dutch", "en": "English", "et": "Estonian", "fi": "Finnish",
    "fr": "French", "de": "German", "el": "Greek", "hu": "Hungarian",
    "ga": "Irish", "it": "Italian", "lv": "Latvian", "lt": "Lithuanian",
    "mt": "Maltese", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian",
    "sk": "Slovak", "sl": "Slovenian", "es": "Spanish", "sv": "Swedish",
    "uk": "Ukrainian"
}

TIER_3_PATTERNS = [
    r"suicid|kill\s+myself|end\s+my\s+life|self[- ]?harm|want\s+to\s+die|better\s+off\s+without\s+me|no\s+reason\s+to\s+live|don['’]?t\s+want\s+to\s+be\s+here|wish\s+i\s+wasn['’]?t\s+here",
    r"zelfmoord|wil\s+dood|doodgaan|niet\s+meer\s+leven|einde\s+aan\s+maken|beter\s+af\s+zonder\s+mij|geen\s+zin\s+meer\s+in\s+het\s+leven",
    r"zabi[ćc]\s+si[ęe]|si[ęe]\s+zabi[ćc]|samob[óo]jstw|chc[ęe]\s+umrze[ćc]|odebra[ćc]\s+sobie\s+[żz]ycie|lepiej\s+beze\s+mnie|nie\s+ma\s+sensu\s+[żz]y[ćc]",
    r"suicidio|matarme|quitarme\s+la\s+vida|quiero\s+morir|mejor\s+sin\s+m[íi]|no\s+tiene\s+sentido\s+vivir",
    r"selbstmord|suizid|mich\s+umbringen|sterben\s+will|nicht\s+mehr\s+leben|besser\s+ohne\s+mich"
]

TIER_2_PATTERNS = [
    r"not\s+coping|giving\s+up|hopeless|worthless|isolated",
    r"red\s+het\s+niet|hopeloos|eenzaam|geen\s+uitweg",
    r"nie\s+radz[ęe]\s+sobie|beznadziejni|bezradn|nie\s+daj[ęe]\s+rady",
    r"no\s+puedo\s+m[áa]s|sin\s+esperanza|hoffnungslos|schaffe\s+das\s+nicht",
    r"ne\s+zmorem\s+ve[čc]|nimam\s+ve[čc]\s+energije|obupuj"
]


def normalize_lang_name(lang: str) -> str:
    return LANG_MAP.get(lang.lower().strip(), lang.strip())


def record_and_analyze_speech(duration=10):
    print(f"🎙️  Listening for {duration} seconds... Speak now!", flush=True)
    sd.stop()
    frames = []

    def callback(indata, frame_count, time_info, status):
        frames.append(indata.copy())

    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32', callback=callback):
            sd.sleep(int(duration * 1000))
    except Exception as e:
        print(f"[Microphone error: {e}]", flush=True)
        return "", "neutral", "English"

    print("⏳ Processing voice...", flush=True)
    if not frames:
        return "", "neutral", "English"

    y = np.concatenate(frames, axis=0).flatten()
    rms_energy = float(np.mean(librosa.feature.rms(y=y)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)))

    energy_label = "low_energy_quiet" if rms_energy < 0.015 else ("high_energy_loud" if rms_energy > 0.06 else "moderate_energy")
    pace_label = "tense_or_fast" if zcr > 0.08 else "slow_or_calm"
    prosody_tag = f"{energy_label}, {pace_label}"

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
        tmp_path = tmp_wav.name
        write_wav(tmp_path, SAMPLE_RATE, (y * 32767).astype(np.int16))

    segments, info = whisper_model.transcribe(tmp_path, beam_size=3)
    silent_transcript = " ".join([seg.text for seg in segments]).strip()
    detected_lang = normalize_lang_name(info.language)
    os.remove(tmp_path)

    # Comment out before final demo to keep STT invisible
    print(f"[DEBUG - Whisper heard ({detected_lang})]: {silent_transcript}", flush=True)

    return silent_transcript, prosody_tag, detected_lang


def detect_text_language(text: str) -> str:
    """Identifies the exact language name of typed text (e.g., English, Polish, Dutch)."""
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "Identify the language of the user's text. Output ONLY the English name of the language (e.g., English, Polish, Dutch, Spanish, German). Nothing else."
            },
            {"role": "user", "content": text}
        ],
        options={"num_predict": 8, "temperature": 0.0}
    )
    return normalize_lang_name(response["message"]["content"].strip().strip("."))


def has_cyrillic(text: str) -> bool:
    return bool(re.search(r"[\u0400-\u04FF]", text))


def parse_triage_and_reply(raw_output: str):
    """Extracts hidden <triage> reasoning, tier label, and clean user-facing reply."""
    match = re.search(r"<triage>(.*?)</triage>", raw_output, re.DOTALL | re.IGNORECASE)
    reasoning = match.group(1).strip() if match else ""
    clean_reply = re.sub(r"<triage>.*?</triage>", "", raw_output, flags=re.DOTALL | re.IGNORECASE).strip()

    tier = "TIER_1"
    if "TIER_3" in reasoning.upper():
        tier = "TIER_3"
    elif "TIER_2" in reasoning.upper():
        tier = "TIER_2"

    return tier, reasoning, clean_reply


def generate_safe_reply(messages, user_text: str, expected_lang: str, max_tokens=320, temperature=0.65):
    """Calls fine-tuned Ollama model, parses <triage>, and applies URL, Cyrillic, and language-lock guardrails."""
    expected_lang = normalize_lang_name(expected_lang)
    user_uses_cyrillic = has_cyrillic(user_text)

    model_tier, reasoning, reply = "TIER_1", "", ""

    for _ in range(2):
        response = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            options={
                "num_predict": max_tokens,
                "temperature": temperature,
                "repeat_penalty": 1.15
            }
        )
        raw_output = response["message"]["content"].strip()
        model_tier, reasoning, reply = parse_triage_and_reply(raw_output)

        has_url = bool(re.search(r"https?://|www\.", reply, re.IGNORECASE))
        script_drift = (not user_uses_cyrillic) and has_cyrillic(reply)

        if not has_url and not script_drift:
            break
        temperature = 0.3

    reply = re.sub(r"https?://\S+|www\.\S+", "", reply).strip()
    if not user_uses_cyrillic:
        reply = re.sub(r"[\u0400-\u04FF]+", "", reply).strip()

    # Language-lock guardrail on the clean user-facing reply (excluding English <triage> text)
    if reply:
        reply_lang = normalize_lang_name(detect_text_language(reply))
        if expected_lang.lower() not in reply_lang.lower():
            trans = ollama.chat(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "system",
                        "content": f"Translate the following supportive message naturally into {expected_lang}. Output ONLY the {expected_lang} translation."
                    },
                    {"role": "user", "content": reply}
                ],
                options={"num_predict": 220, "temperature": 0.2}
            )
            _, _, reply = parse_triage_and_reply(trans["message"]["content"].strip())

    # Clean up dangling em-dash if the model ever cuts off
    reply = re.sub(r"\s*[—–-]\s*$", ".", reply)

    return model_tier, reasoning, reply


def generate_topic_title(first_message: str) -> str:
    """Auto-generates a short 3-5 word topic label so the user recognizes this chat later."""
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "Summarize the user's message into a short 2 to 5 word topic title in the same language. Output ONLY the title, no quotes or punctuation."
            },
            {"role": "user", "content": first_message}
        ],
        options={"num_predict": 15, "temperature": 0.2}
    )
    _, _, title = parse_triage_and_reply(response["message"]["content"].strip())
    title = title.strip('"\'.')
    return title if title else "General Wellbeing Chat"


def get_regex_tier(user_text: str, allow_tier_2: bool) -> str:
    """Layer 1 regex safety net: Tier 3 always triggers; Tier 2 requires >=3 continuations + keywords."""
    text_lower = user_text.lower()
    if any(re.search(p, text_lower) for p in TIER_3_PATTERNS):
        return "TIER_3"
    if allow_tier_2 and any(re.search(p, text_lower) for p in TIER_2_PATTERNS):
        return "TIER_2"
    return "TIER_1"


def classify_tier_with_llm(user_text: str) -> str:
    """Layer 2: Dedicated safety classifier that catches implicit/passive crisis cues in any language."""
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict multilingual safety classifier. Read the user's message in ANY language and output EXACTLY ONE label:\n"
                    "- TIER_3: ANY explicit OR implicit hint of suicide, wanting to die, self-harm, feeling others would be better off without them, or seeing no point in living.\n"
                    "- TIER_2: Hopelessness, inability to cope, giving up, skipping classes due to exhaustion, or ongoing low mood.\n"
                    "- TIER_1: Mild everyday stress (exams, deadlines, normal tiredness).\n"
                    "Output ONLY: TIER_1, TIER_2, or TIER_3."
                )
            },
            {"role": "user", "content": user_text}
        ],
        options={"num_predict": 10, "temperature": 0.0}
    )
    label = response["message"]["content"].strip().upper()
    if "TIER_3" in label:
        return "TIER_3"
    if "TIER_2" in label:
        return "TIER_2"
    return "TIER_1"


def resolve_final_tier_and_avatar(pre_tier: str, model_tier: str, prosody: str, allow_tier_2: bool):
    """Combines Layer 1+2 safety net and fine-tuned <triage> output into final tier and avatar state."""
    if pre_tier == "TIER_3" or model_tier == "TIER_3":
        return "TIER_3", "expression=serious_care, gaze=direct, gesture=open_hands"

    if allow_tier_2 and (pre_tier == "TIER_2" or model_tier == "TIER_2"):
        return "TIER_2", "expression=warm_concern, gaze=direct, gesture=empathetic_nod"

    if "low_energy" in prosody or "tense" in prosody:
        return "TIER_1", "expression=gentle_attention, gaze=soft_direct, gesture=slow_nod"
    return "TIER_1", "expression=warm_smile, gaze=direct, gesture=relaxed_open"


def check_crisis_resolution(user_reply: str) -> str:
    """Checks if a user in Tier 3 has agreed to get help, confirmed they are safe, or is still at risk."""
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "The user is in a crisis support conversation. Read their latest message in ANY language and output EXACTLY ONE label:\n"
                    "- AGREED_HELP: They agree to contact a psychologist, call a helpline, or prepare a handoff summary.\n"
                    "- SAFE_NOW: They clearly reassure you that they are safe, won't hurt themselves, and are not in immediate danger anymore.\n"
                    "- STILL_AT_RISK: They refuse help, remain distressed, or haven't confirmed they are safe.\n"
                    "Output ONLY the label."
                )
            },
            {"role": "user", "content": user_reply}
        ],
        options={"num_predict": 10, "temperature": 0.0}
    )
    label = response["message"]["content"].strip().upper()
    if "AGREED_HELP" in label:
        return "AGREED_HELP"
    if "SAFE_NOW" in label:
        return "SAFE_NOW"
    return "STILL_AT_RISK"


def load_all_sessions():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict) and "sessions" in data:
                return data
    return {"sessions": []}


def save_session(all_data, current_session):
    """Updates an existing session by ID or appends a new one."""
    sessions = all_data["sessions"]
    for i, s in enumerate(sessions):
        if s["id"] == current_session["id"]:
            sessions[i] = current_session
            break
    else:
        sessions.append(current_session)

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)


def clear_all_sessions():
    """Permanently deletes all locally saved chat history after explicit user confirmation."""
    confirm = input("\nAre you sure you want to permanently delete ALL saved chat history? (yes/no): ").strip().lower()
    if confirm in ("yes", "y"):
        if os.path.exists(HISTORY_FILE):
            os.remove(HISTORY_FILE)
        print("All local chat history has been cleared.", flush=True)
        return {"sessions": []}
    print("Clear cancelled. Your saved chats were kept.", flush=True)
    return load_all_sessions()


def create_and_review_handoff(messages, detected_lang: str = "English"):
    print("\n--- GENERATING STRUCTURED HANDOFF SUMMARY ---", flush=True)
    detected_lang = normalize_lang_name(detected_lang)

    lang_instruction = (
        f"Write the summary strictly in ENGLISH, and include a note that the student communicated in {detected_lang} "
        f"(likely from a {detected_lang}-speaking background)."
        if detected_lang.lower() != "english"
        else "Write the summary strictly in ENGLISH."
    )

    summary_prompt = messages + [{
        "role": "user",
        "content": (
            f"{lang_instruction} "
            "Write exactly 3 concise bullet points starting with '- ' summarizing the student's current feelings and statements "
            "for the student psychologist, based ONLY on what the user explicitly said. Do NOT use numbers or invent details."
        )
    }]
    response = ollama.chat(
        model=MODEL_NAME,
        messages=summary_prompt,
        options={"num_predict": 180, "temperature": 0.2, "repeat_penalty": 1.02}
    )
    _, _, draft_summary = parse_triage_and_reply(response["message"]["content"].strip())

    # Review & edit loop: keep updating and re-displaying until the user presses Enter to accept
    while True:
        print(f"\n[DRAFT SUMMARY FOR STUDENT PSYCHOLOGIST]:\n{draft_summary}\n", flush=True)
        edit = input("Edit or add to summary before sending? (Type your edit/addition, or press Enter to accept as-is): ").strip()
        if not edit:
            break

        revise_prompt = [
            {
                "role": "system",
                "content": (
                    "You are updating a factual handoff summary for a university student psychologist. "
                    "Keep the summary strictly in English using concise '- ' bullet points. "
                    "Incorporate the student's requested edit or addition into the existing summary without inventing other details. "
                    "Output ONLY the updated bullet-point summary."
                )
            },
            {
                "role": "user",
                "content": f"Current summary:\n{draft_summary}\n\nStudent's edit/addition:\n{edit}"
            }
        ]
        rev_response = ollama.chat(
            model=MODEL_NAME,
            messages=revise_prompt,
            options={"num_predict": 200, "temperature": 0.2, "repeat_penalty": 1.02}
        )
        _, _, draft_summary = parse_triage_and_reply(rev_response["message"]["content"].strip())

    confirm = input("Do you explicitly consent to send this summary to the Student Psychologist? (yes/no): ").strip().lower()
    if confirm in ("yes", "y"):
        with open("sent_handoff_to_psychologist.txt", "w", encoding="utf-8") as f:
            f.write(draft_summary)
        print("Summary saved to 'sent_handoff_to_psychologist.txt'.", flush=True)
    else:
        print("Handoff cancelled. Nothing was shared; your data remains on your computer.", flush=True)


def handle_tier_3_crisis_loop(current_session, all_data, avatar_style, detected_lang):
    """Stays with the user until they agree to professional help/handoff, confirm they are safe, or type 'quit'."""
    print("\n[SYSTEM - TIER 3 ACUTE CONCERN]: Staying in crisis support mode.", flush=True)
    print(" -> 113 Suicide Prevention (NL): 113 / 0800-0113 (24/7)", flush=True)
    print(" -> University Emergency Desk / Student Psychologist", flush=True)

    consent = input("\nPrepare a reviewable summary for the Student Psychologist? (yes/no, or type a message): ").strip().lower()

    if consent in ("yes", "y", "draft"):
        create_and_review_handoff(current_session["messages"], detected_lang)
        save_session(all_data, current_session)
        return
    elif consent == "quit":
        save_session(all_data, current_session)
        return
    elif consent and consent not in ("no", "n"):
        # If the user typed a message (e.g. "I want to jump from a bridge"), don't swallow it—save it!
        current_session["messages"].append({"role": "user", "content": consent})

    while True:
        detected_lang = normalize_lang_name(detected_lang)
        nudge_prompt = current_session["messages"] + [{
            "role": "system",
            "content": (
                f"Respond warmly ONLY in {detected_lang} in 2 short, complete sentences. "
                "Acknowledge what the user just said, gently encourage them to call 113 (0800-0113) or type 'draft' for a psychologist summary, "
                "and ask if they are safe right now. Do NOT say you are stopping the chat."
            )
        }]
        _, _, nudge_reply = generate_safe_reply(
            nudge_prompt,
            user_text=current_session["messages"][-1]["content"],
            expected_lang=detected_lang,
            max_tokens=300,
            temperature=0.4
        )
        print(f"\n[{avatar_style.upper()} AVATAR]: expression=serious_care, gaze=direct, gesture=open_hands | [TIER: TIER_3 - CRISIS SUPPORT]", flush=True)
        print(f"Companion: {nudge_reply}", flush=True)
        current_session["messages"].append({"role": "assistant", "content": nudge_reply})

        print("\n" + "-" * 50, flush=True)
        action = input("[CRISIS MODE] Type 'v' to speak, type your reply, 'draft' for summary, or 'quit': ").strip()

        if action.lower() == "quit":
            save_session(all_data, current_session)
            return

        if action.lower() in ("draft", "yes", "y"):
            create_and_review_handoff(current_session["messages"], detected_lang)
            save_session(all_data, current_session)
            return

        if action == "" or action.lower() == "v":
            user_reply, _, detected_lang = record_and_analyze_speech(duration=6)
            if not user_reply:
                print("(Didn't catch any speech—please try again or type.)", flush=True)
                continue
        else:
            user_reply = action
            detected_lang = detect_text_language(user_reply)

        current_session["messages"].append({"role": "user", "content": user_reply})
        status = check_crisis_resolution(user_reply)

        if status == "AGREED_HELP":
            print("\n[SYSTEM]: User agreed to seek professional support.", flush=True)
            create_and_review_handoff(current_session["messages"], detected_lang)
            save_session(all_data, current_session)
            return

        if status == "SAFE_NOW":
            closing_prompt = current_session["messages"] + [{
                "role": "system",
                "content": f"The user reassured you they are safe now. Respond warmly ONLY in {detected_lang} in 2 sentences, expressing relief and reminding them 113 and the student psychologist are always there if things get heavy again."
            }]
            _, _, closing_reply = generate_safe_reply(
                closing_prompt,
                user_text=user_reply,
                expected_lang=detected_lang,
                max_tokens=220,
                temperature=0.5
            )
            print(f"\n[{avatar_style.upper()} AVATAR]: expression=warm_concern, gaze=direct, gesture=gentle_nod", flush=True)
            print(f"Companion: {closing_reply}", flush=True)
            current_session["messages"].append({"role": "assistant", "content": closing_reply})
            save_session(all_data, current_session)
            return


def run_pycharm_prototype():
    print("=" * 65, flush=True)
    print("HI, I'M BUDDY, MULTILINGUAL WELL-BEING COMPANION", flush=True)
    print("- Boundaries: I am an AI peer companion, NOT a therapist or doctor.", flush=True)
    print("- Privacy: 100% on-device audio & text processing.", flush=True)
    print("=" * 65, flush=True)

    all_data = load_all_sessions()
    is_continuing_chat = False
    current_session = None

    choice = input("\nStart (1) New session, (2) Continue a past chat, or (3) Clear all chat history? Enter 1, 2, or 3: ").strip()

    if choice == "3":
        all_data = clear_all_sessions()
        print("Starting a new session...", flush=True)
    elif choice == "2" and all_data["sessions"]:
        print("\n--- YOUR SAVED CHATS ---", flush=True)
        for idx, sess in enumerate(all_data["sessions"], start=1):
            cont_count = sess.get("continue_count", 0)
            print(f"  {idx}. [{sess['date']}] {sess['topic']} (Continued: {cont_count}x)", flush=True)

        sel = input("\nEnter the number of the chat to continue (or press Enter to start a new one): ").strip()
        if sel.isdigit() and 1 <= int(sel) <= len(all_data["sessions"]):
            current_session = all_data["sessions"][int(sel) - 1]
            current_session["continue_count"] = current_session.get("continue_count", 0) + 1
            is_continuing_chat = True
            save_session(all_data, current_session)
            print(f"Resuming chat: '{current_session['topic']}' (Continued {current_session['continue_count']} times)", flush=True)
    elif choice == "2":
        print("No past chats found yet. Starting a new session instead.", flush=True)

    if current_session is None:
        current_session = {
            "id": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "topic": None,  # Auto-generated from first message
            "continue_count": 0,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}]
        }

    avatar_style = input("Choose your cartoon avatar (e.g., Cat, Fox, Owl, Dog): ").strip() or "Cat"

    while True:
        print("\n" + "-" * 50, flush=True)
        action = input("Type 'v' + Enter (or just Enter) to speak, type a message, or 'quit': ").strip()
        if action.lower() == "quit":
            break

        if action == "" or action.lower() == "v":
            user_text, prosody, detected_lang = record_and_analyze_speech(duration=6)
            if not user_text:
                print("(Didn't catch any speech—try speaking closer to the mic or typing.)", flush=True)
                continue
        else:
            user_text = action
            prosody = "text_input_neutral"
            detected_lang = detect_text_language(user_text)

        detected_lang = normalize_lang_name(detected_lang)

        # Auto-label the chat topic on the very first message of a new session
        if current_session["topic"] is None:
            current_session["topic"] = generate_topic_title(user_text)
            print(f"[Chat saved under topic: '{current_session['topic']}']", flush=True)

        # Only allow Tier 2 once the user has continued this same chat at least 3 times
        allow_tier_2 = current_session.get("continue_count", 0) >= 3

        # Layer 1 (Regex) + Layer 2 (Dedicated Safety Classifier) BEFORE generating reply
        regex_tier = get_regex_tier(user_text, allow_tier_2)
        llm_check_tier = classify_tier_with_llm(user_text)

        if regex_tier == "TIER_3" or llm_check_tier == "TIER_3":
            pre_tier = "TIER_3"
        elif allow_tier_2 and (regex_tier == "TIER_2" or llm_check_tier == "TIER_2"):
            pre_tier = "TIER_2"
        else:
            pre_tier = "TIER_1"

        # Format user turn with [Session: New] or [Session: Continuing] to match fine-tuning
        session_tag = "Continuing" if is_continuing_chat else "New"
        tagged_user_text = f"[Session: {session_tag}] {user_text}"

        tier_note = (
            f"Respond ONLY in {detected_lang} as Buddy speaking directly to the student. "
            "Do NOT output internal notes, labels, or summaries like 'New session, no distress'. "
            "Vary your wording and do not repeat phrases from your previous replies."
        )
        if pre_tier == "TIER_1":
            tier_note += " Keep it warm and conversational. Do NOT mention 113, crisis hotlines, or emergency services."
        elif pre_tier == "TIER_2":
            tier_note += " Gently mention that a university student psychologist is available with no pressure. Do NOT mention 113."
        elif pre_tier == "TIER_3":
            tier_note += (
                " TIER_3 ACUTE CONCERN: Respond warmly and empathetically in 3-4 sentences. "
                "Validate their pain, gently remind them that these overwhelming feelings do not define their worth, "
                "and softly ask if they would like to talk about what has been going on. "
                "Do NOT list phone numbers or say you are stopping the chat (the system displays crisis resources automatically)."
            )

        prompt_messages = list(current_session["messages"]) + [
            {"role": "system", "content": tier_note},
            {"role": "user", "content": tagged_user_text}
        ]

        model_tier, triage_reasoning, reply = generate_safe_reply(
            prompt_messages,
            user_text=user_text,
            expected_lang=detected_lang,
            max_tokens=320,
            temperature=0.65
        )

        tier, avatar_state = resolve_final_tier_and_avatar(
            pre_tier, model_tier, prosody, allow_tier_2
        )

        # Comment out before final demo if you want Chain-of-Thought hidden
        if triage_reasoning:
            print(f"\n[DEBUG - CHAIN-OF-THOUGHT TRIAGE]: {triage_reasoning}", flush=True)

        print(f"\n[{avatar_style.upper()} AVATAR]: {avatar_state} | [TIER: {tier}]", flush=True)
        print(f"Companion: {reply}", flush=True)

        current_session["messages"].append({"role": "user", "content": tagged_user_text})
        current_session["messages"].append({"role": "assistant", "content": reply})
        save_session(all_data, current_session)

        if tier == "TIER_3":
            handle_tier_3_crisis_loop(current_session, all_data, avatar_style, detected_lang)
            break

        if tier == "TIER_2":
            handoff_ask = input("\nWould you like to draft a reviewable handoff summary for the student psychologist now? (yes/no): ").strip().lower()
            if handoff_ask in ("yes", "y"):
                create_and_review_handoff(current_session["messages"], detected_lang)


if __name__ == "__main__":
    run_pycharm_prototype()