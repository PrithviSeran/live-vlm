"""Answer key for the conversation the loop builds, from Qwen4's own code: the instructions, the tools, a turn of the
model's with a thought, words and three calls, the results of those calls, and what the user says after.

    .venv/bin/python reference/make_live.py

The instructions and the tools are read from the engine's own source, so there is one place where they are written.
"""

import json
import re
from pathlib import Path

from make_tokens import ENGINE, OUT, official_tokenizer


def from_source():
    prompt = (ENGINE / "src" / "prompt.rs").read_text()
    told = re.search(r'pub const INSTRUCTIONS: &str = "\\\n(.*?)";', prompt, re.S).group(1).replace('\\"', '"')
    effort = re.search(r'pub const EFFORT: &str = "Reasoning effort is set to (\w+)\.";', prompt).group(1)
    action = (ENGINE / "src" / "action.rs").read_text()
    table = action[action.index("pub const TOOLS"):action.index("];", action.index("pub const TOOLS"))]
    # How each kind of parameter is told to the model: read from `Kind::schema`, which is JSON already.
    kinds = {kind: json.loads(schema) for kind, schema in re.findall(r'Kind::(\w+) => r#"(.*?)"#,', action)}
    tools = []
    for name, about, parameters in re.findall(r'Tool\s*\{\s*name:\s*"(\w+)",\s*about:\s*"((?:\\.|[^"\\])*)",\s*params:\s*&\[(.*?)\]', table):
        about = about.replace('\\"', '"')
        keys = re.findall(r'\("(\w+)", Kind::(\w+)\)', parameters)
        tools.append({"type": "function", "function": {"name": name, "description": about, "parameters": {
            "type": "object", "properties": {k: kinds[kind] for k, kind in keys}, "required": [k for k, _ in keys]}}})
    return told, effort, tools


def main():
    tok, _ = official_tokenizer()
    told, effort, tools = from_source()
    call = lambda name, **arguments: {"type": "function", "function": {"name": name, "arguments": arguments}}
    messages = [
        {"role": "system", "content": told},
        {"role": "user", "content": "Turn on Dark Mode."},
        {"role": "assistant", "reasoning_content": "Open the menu first.", "content": "Opening the menu.",
         "tool_calls": [call("click", coordinate=[112, 980]), call("type", text="hello there"), call("key", keys=["cmd", "s"])]},
        {"role": "tool", "content": ""},
        {"role": "tool", "content": "Not carried out: the user said no"},
        {"role": "tool", "content": "Not carried out: the user said no"},
        {"role": "user", "content": "Heard: Make it blue."},
        {"role": "assistant", "content": "Which one?"},
        {"role": "user", "content": "The one on the left.\nHeard: Thank you."},
        {"role": "assistant", "content": "Done."},
    ]
    how = dict(tools=tools, add_generation_prompt=False, reasoning_effort=effort)
    ids = tok.apply_chat_template(messages, tokenize=True, **how)
    text = tok.apply_chat_template(messages, tokenize=False, **how)
    # Where the model starts writing: the official code opens its turn with a thought that it may close at once.
    opener = tok.apply_chat_template(messages[:2], tokenize=False, tools=tools, add_generation_prompt=True, reasoning_effort=effort)
    (OUT / "live.json").write_text(json.dumps(dict(messages=messages, tools=tools, ids=ids, text=text, opener=opener[-40:])))
    print(text)
    print(len(ids), "tokens; a turn of the model's opens with", repr(opener[-30:]))


if __name__ == "__main__":
    main()
