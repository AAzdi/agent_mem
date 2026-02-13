from __future__ import annotations

import os
import json

from dotenv import load_dotenv

from agent.agent import MindfulnessAgent
from mem_agent.config import DEFAULT_SETTINGS


def main() -> None:
    load_dotenv()

    user_id = os.getenv("USER_ID", "demo_user")
    responder_mode = os.getenv("RESPONDER", "openai")  # openai|naive

    agent = MindfulnessAgent(settings=DEFAULT_SETTINGS, responder=responder_mode)

    verbose_status = "ON" if DEFAULT_SETTINGS.verbose else "OFF"
    print(f"Mem-Agent Demo. user_id={user_id} responder={responder_mode}")
    print(f"Verbose mode: {verbose_status} (set VERBOSE=1 to enable detailed logging)")
    print("Commands: :dump, :reset, :consolidate, :exit")

    while True:
        msg = input("\nYou> ").strip()
        if not msg:
            continue
        if msg == ":exit":
            break
        if msg == ":dump":
            dump_data = agent.debug_dump(user_id)
            # Use a custom JSON encoder to handle datetime objects
            print(json.dumps(dump_data, ensure_ascii=False, indent=2, default=str))
            continue
        if msg == ":reset":
            agent.memory.reset_user(user_id)
            print("(reset ok)")
            continue
        if msg == ":consolidate":
            print("(consolidating memories...)")
            agent._maybe_start_consolidation(user_id)
            agent._turn_counter[user_id] = 0
            # Wait for completion
            import time
            time.sleep(2)  # Give it time to finish
            print("(consolidation triggered)")
            continue

        reply = agent.chat(user_id, msg)
        print("\nAgent>", reply)


if __name__ == "__main__":
    main()
