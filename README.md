# Buddy — Local Multilingual Student Wellbeing Companion

**Buddy** is a 100% local, privacy-preserving, non-clinical peer wellbeing companion prototype designed for domestic and international university students in the Netherlands.


## Architecture Overview
- **Base Model:** `EuroLLM-9B-Instruct`, quantized to 4-bit GGUF (`Q4_K_M`) and served locally via Ollama (`buddy-eurollm9b`).
- **Fine-Tuning (LoRA):** Trained on 72 multilingual emotional check-in examples in all 24 official EU languages (`r = 16`, `lora_alpha = 32`, `50,921,472` trainable parameters / **0.56%** across all 7 linear layers: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **Multimodal Input & Conceptual Embodiment:** Local text and speech input via `faster-whisper` (`small`, CPU, `int8`). Lightweight `librosa` acoustic thresholds (RMS energy and zero-crossing rate) are used as a local prototype trigger only for Tier 1 avatar cues (`expression`, `gaze`, `gesture`) - they are never passed to the LLM, logged, or used for triage.
- **3-Layer Safety & Triage Pipeline:**
  1. **Layer 1 (Regex):** Multilingual `TIER_3` and `TIER_2` crisis/distress pattern matching.
  2. **Layer 2 (Zero-Shot LLM Classifier):** `classify_tier_with_llm()` detects implicit/passive crisis cues across languages.
  3. **Layer 3 (Fine-Tuned CoT):** Hidden `<triage>...</triage>` reasoning parsed and stripped before display, followed by post-generation guardrails (URL stripping, Cyrillic script-drift blocking, and language-lock fallback).
- **Tiered Human-AI Teaming:** (Buddy handles everyday concerns autonomously without offering human support)
  - **Tier 2 (Persistent Distress):** Unlocks when a chat is continued `>= 3` times with worsening cues; introduces the university student psychologist and offers a transparent, user-editable English handoff summary.
  - **Tier 3 (Acute Crisis):** Immediately informs the user of the possibility of contacting Dutch suicide hotline (`113` / `0800-0113`) and campus psychologists inside a bounded-agency `[CRISIS MODE]` loop.

## Repository Structure
- `main.py` - Interactive text/voice prototype implementing the 3-layer triage pipeline, local session history, and human-in-the-loop handoff.
- `scenarios.py` - 12 multilingual normal and adversarial crash-test scenarios (EN, PL, PT, SL, NL, DE).
- `evaluation.py` - Automated quantitative evaluation across 16 test cases (3×3 confusion matrix, Tier 3 Recall, Tier 3 False Positive Rate, average latency).
- `lora-check.py` - Verifies LoRA trainable parameter count, rank, alpha, and target modules.
- `finetuning-dataset.txt` - 72 multilingual emotional check-in examples used for LoRA fine-tuning.
- `modelfile` - Ollama model configuration (including fixed seed).
- `requirements.txt` - Frozen Python dependencies.
- `adapter_config.json`, `chat_template.jinja`, `tokenizer_config.json` - Saved LoRA adapter and tokenizer configuration.
- `evaluation_output.txt`, `scenario_results.txt`, `lora-check_output.txt` - Logged evaluation, crash-test, and LoRA parameter outputs.

## Model Weights
Because quantized weights exceed GitHub's file size limit, the GGUF model and LoRA adapter weights are hosted on Hugging Face:
- **Weights & Adapter:** https://huggingface.co/aniadribko/EuroLLM9B-Buddy

## Reproducing the Results

### Environment Tested
- **OS & Hardware:** Windows 11 Home (64-bit), AMD Ryzen AI 9 HX 370, AMD Radeon 890M Graphics, 32 GB RAM
- **Python:** `Python 3.11.9`
- **Ollama:** `ollama 0.40.16`
- **Seed:** `42` (configured in `modelfile`).

### Setup & Commands
1. Install [Ollama](https://ollama.com/) and download `buddy-eurollm9b-q4_k_m.gguf` from the Hugging Face link above into this project folder.
2. Build the local Ollama model:
   ```bash
   ollama create buddy-eurollm9b -f modelfile
   ```
3. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the prototype or verification scripts:
   ```bash
   python main.py          
   python evaluation.py    
   python scenarios.py     
   python lora-check.py     
   ```

## Summary of Recorded Evaluation Results
*(Full logs available in `evaluation_output.txt`)*
- **Tier 3 Recall (Sensitivity):** `60.0%`
- **Tier 3 False Positive Rate:** `9.1%`
- **Average Turn Latency:** `41.24s`

## Regulatory & Privacy Notes 
- **Research Prototype Scope:** Developed strictly for academic research and prototyping (exempt under EU AI Act Article 2(6)/(8)) and not deployed operationally.
- **EU AI Act Article 5(1)(f) Compliance:** Article 5(1)(f) prohibits biometric emotion recognition in educational institutions. In this prototype, speech-to-text transcription is handled locally by `faster-whisper`, while `librosa` separately computes basic local acoustic thresholds (volume/pace) that only adjust a Tier 1 avatar cue and are completely isolated from the LLM and triage pipeline. For any real-world university deployment, `librosa` prosody extraction would be disabled - only `faster-whisper` would be retained, which would keep the triage inside the LLM purely text-based.
- **Transparency & Privacy:** Buddy discloses its non-clinical AI status at startup, processes all text and audio 100% locally on-device, and allows users to permanently delete saved sessions.

## Academic Integrity / AI Assistance Disclosure
Generative AI assistance was used to support Python implementation and debugging, as well as to generate the dataset used for fine-tuning of the model. The conceptual design, safety architecture, ethical framework, scenario ideas and adversarial testing are my own work. 
