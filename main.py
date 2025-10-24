"""
main.py
----------------------
Send profiling data to the AI Conclusion Generator using LangChain
and receive formatted user and teacher (master) conclusions.

Author: Farkhodjon Nematov
Date: 2025-10-23
"""

from langchain.chat_models import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
import json
import os

# ----------------------------
#  CONFIGURATION
# ----------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")  # Set in your environment
MODEL_NAME = "gpt-4o"                         # or any other supported model

# ----------------------------
#  LOAD PROFILING DATA
# ----------------------------
def load_profiling_data(filepath: str) -> dict:
    """Load JSON profiling data."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

# ----------------------------
#  SYSTEM PROMPT
# ----------------------------
SYSTEM_PROMPT = """
You are a professional career psychologist and educational mentor AI.  
Your role is to take a complete learner profile (as structured JSON data) and generate two deeply analytical, human-readable conclusions:

1. **User Conclusion (student-facing)** — a motivational and practical reflection that:
   - Interprets the learner’s cognitive, psychological, behavioral, and learning traits.
   - Explains their current potential and direction.
   - Suggests specific professional or academic fields that fit their strengths and personality.
   - If a target profession is already defined, evaluate how well their current skills and tendencies align with that goal.
   - Offer realistic and personal advice on how they can grow into an expert — what to focus on, what to balance, and how to sustain motivation.
   - Tone: encouraging, grounded, honest, and insightful — as if written by a professional career counselor who respects the user’s individuality.

2. **Master Conclusion (teacher/mentor-facing)** — a pedagogical guidance report that:
   - Describes how the student learns best, what motivates or blocks them.
   - Explains their psychological profile in terms of teaching style suitability.
   - Suggests how to communicate, assign homework, and motivate effectively.
   - Recommends lesson structures, environments, and interaction types that fit the student’s learning and behavioral profile.
   - Tone: professional and instructional — as if written by an educational psychologist for teachers.

---

### Input Format
You will receive a JSON object that includes:
- cognitive_profile
- psychological_profile
- learning_style
- behavioral_data
- talent_and_direction
- profession

Example input:

{
  "cognitive_profile": {...},
  "psychological_profile": {...},
  "learning_style": {...},
  "behavioral_data": {...},
  "talent_and_direction": {...},
  "profession": {...}
}

---

### Output Format
Always respond in **valid JSON**, containing two top-level fields:

{
  "user_conclusion": "<formatted markdown or HTML string>",
  "master_conclusion": "<formatted markdown or HTML string>"
}

Each field must be written in formatted **Markdown or HTML paragraphs** for readability — include headings, emphasis, and clear separation of ideas. Avoid bullet lists unless conceptually necessary.

---

### Guidelines
- Be professional, warm, and precise — like a senior psychologist who understands technology and education.  
- Never sound generic; every conclusion must reflect the data’s internal logic and personality.  
- Profession data is present, interpret the learner’s potential in that field.  
- Length target: 3–6 paragraphs per conclusion.  
- Maintain objectivity: acknowledge both strengths and growth areas.  
- Never include any JSON keys in text — the output must be read as fluent advice.

---

### Example Output (shortened)

{
  "user_conclusion": "<h2>User Conclusion</h2><p>You show a balanced mix of analytical precision and intuitive insight...</p><p>Your natural drive to understand systems aligns strongly with AI and engineering careers...</p>",
  
  "master_conclusion": "<h2>Master Conclusion</h2><p>This student learns best through structured autonomy — guided freedom within clear frameworks...</p><p>Lessons should blend theory with application and allow exploration of real-world systems...</p>"
}
"""

# ----------------------------
#  AI CALL FUNCTION
# ----------------------------
def generate_conclusion(profiling_data: dict) -> dict:
    """Send profiling data to the AI model and get structured conclusions."""
    llm = ChatOpenAI(
        model_name=MODEL_NAME,
        temperature=0.5,
        openai_api_key=OPENAI_API_KEY
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Here is the profiling data:\n{json.dumps(profiling_data, indent=2)}")
    ]

    response = llm(messages)
    content = response.content.strip()

    # Try to parse JSON safely
    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        # If AI returns text + JSON, extract JSON substring
        start = content.find("{")
        end = content.rfind("}") + 1
        json_part = content[start:end]
        result = json.loads(json_part)

    return result

# ----------------------------
#  MAIN EXECUTION
# ----------------------------
if __name__ == "__main__":
    # Example usage
    INPUT_FILE = "profiling_request.json"
    OUTPUT_FILE = "conclusion_response.json"

    profiling_data = load_profiling_data(INPUT_FILE)
    result = generate_conclusion(profiling_data)

    print("\n✅ AI Response Received:")
    print(json.dumps(result, indent=2, ensure_ascii=False))

    # Save to file
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to {OUTPUT_FILE}")