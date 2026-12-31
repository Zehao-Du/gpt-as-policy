"""Map HexaShell's conversation and tool calls to Codex CLI structured output."""

import base64
import copy
import json
import time

from hexashell.runtime.llm import GatewayError, Reply, TOO_LONG

from ..tools.codex_transport import CodexTransport, output_json


def object_schema(**fields):
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


def schema_for(tools, summary):
    text = {"type": "string"}
    if summary:
        return object_schema(text=text)
    variants = []
    for item in tools:
        fn = item["function"]
        variants.append(object_schema(name={"type": "string", "enum": [fn["name"]]},
                                      arguments=object_schema(**fn["parameters"]["properties"])))
    return object_schema(text=text, calls={"type": "array", "items": {"anyOf": variants}})


class CodexGateway(CodexTransport):
    """Episode owns history, including pruning and summaries. Never duplicate it via resume."""

    def __init__(self, args, log):
        super().__init__(args.codex_home, model=args.codex_model, timeout=args.gpt_timeout,
                         reasoning_effort=args.gpt_reasoning_effort,
                         http_proxy=args.codex_http_proxy, all_proxy=args.codex_all_proxy)
        self.log = log
        self.request_limit = args.gpt_timeout

    def settings(self):
        return {"transport": "codex exec", "model": self.model or "CODEX_HOME default",
                "reasoning_effort": self.reasoning_effort}

    def close(self):
        pass

    def _command(self, directory):
        return super()._command(directory) + ["--ephemeral", "--disable", "shell_tool",
                                              "-c", 'web_search="disabled"']

    @staticmethod
    def _prepare(body, directory):
        schema = directory / "schema.json"
        schema.write_text(json.dumps(schema_for(body["tools"], body["summary"])))
        messages = copy.deepcopy(body["messages"])
        paths = []
        for message in messages:
            if not isinstance(message.get("content"), list):
                continue
            for part in message["content"]:
                if part["type"] != "image_url":
                    continue
                url = part["image_url"]["url"]
                prefix, data = url.split(",", 1)
                if prefix != "data:image/jpeg;base64":
                    raise ValueError("Expected a HexaShell JPEG")
                path = directory / f"frame-{len(paths)+1}.jpg"
                path.write_bytes(base64.b64decode(data, validate=True))
                paths.append(path)
                part.clear()
                part.update(type="attachment", index=len(paths))
        instruction = ("Summarize as requested in text. Do not call tools." if body["summary"] else
                       "Respond as the next assistant. Return text and ordered calls for the host. "
                       "The python tool runs in a persistent remote kernel. Do not run it locally.")
        prompt = (instruction + " Never invoke native Codex tools. Attachments are numbered from 1.\n"
                  + json.dumps({"tools": body["tools"], "messages": messages}, ensure_ascii=False))
        return schema, paths, prompt

    def ask(self, messages, tools, *, deadline=None, stop=None, tool_choice="auto"):
        start = time.monotonic()
        self.timeout = min(self.request_limit, deadline-start) if deadline else self.request_limit
        if self.timeout <= 0 or (stop and stop()):
            raise GatewayError("Episode ended", "time" if self.timeout <= 0 else "stopped")
        summary = tool_choice == "none"
        try:
            response = self.request(dict(messages=messages, tools=tools, summary=summary))
            answer = output_json(response)
            calls = []
            for item in answer.get("calls", []):
                name, args = item["name"], item["arguments"]
                if summary or name not in ("python", "finish") or not isinstance(args, dict):
                    raise ValueError("Invalid tool call")
                calls.append({"type": "function", "function": {"name": name,
                              "arguments": json.dumps(args)}})
            text = answer["text"]
            if not isinstance(text, str):
                raise ValueError("Invalid response text")
        except TimeoutError as exc:
            raise GatewayError(str(exc), "time") from exc
        except (RuntimeError, ValueError, KeyError, TypeError, OSError) as exc:
            raise GatewayError(str(exc), "context" if TOO_LONG.search(str(exc)) else "failing") from exc
        tokens = response.get("usage", {})
        usage = {k: tokens.get(v, 0) for k, v in (("prompt", "input_tokens"),
                 ("completion", "output_tokens"), ("cached", "cached_input_tokens"),
                 ("reasoning", "reasoning_output_tokens"))}
        self.log({"kind": "codex", "thread": response.get("codex_thread_id"), "usage": usage})
        return Reply(text=text, calls=calls, finish_reason="tool_calls" if calls else "stop",
                     usage=usage, seconds=time.monotonic()-start)
