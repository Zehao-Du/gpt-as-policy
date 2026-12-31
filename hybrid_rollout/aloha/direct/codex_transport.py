"""Format one direct decision for the shared Codex CLI transport."""

import base64
import json
import re

from ..tools.codex_transport import CodexTransport as BaseTransport


IMAGE_URL = re.compile(r"^data:image/(jpeg|png);base64,(.+)$", re.DOTALL)


class CodexTransport(BaseTransport):
    @staticmethod
    def _prepare(body, directory):
        schema = body["text"]["format"]["schema"]
        schema_path = directory / "output_schema.json"
        schema_path.write_text(json.dumps(schema), encoding="utf-8")
        image_paths = []
        text_parts = []
        for message in body["input"]:
            if message.get("role") != "user":
                raise ValueError("Codex transport expects user input only")
            for part in message["content"]:
                if part["type"] == "input_text":
                    text_parts.append(part["text"])
                elif part["type"] == "input_image":
                    match = IMAGE_URL.fullmatch(part["image_url"])
                    if match is None:
                        raise ValueError("Codex transport expects inline JPEG or PNG images")
                    image_path = directory / f"image_{len(image_paths) + 1:02d}.{match[1]}"
                    image_path.write_bytes(base64.b64decode(match[2], validate=True))
                    image_paths.append(image_path)
                else:
                    raise ValueError(f"Unsupported Codex input part: {part['type']}")
        prompt = (
            "You are making one ALOHA robot policy decision. Use the attached images "
            "in their given order. If image_manifest is present, its 1-based image_index "
            "maps every attachment and distinguishes CURRENT observations from PAST reference "
            "demonstrations. Otherwise use images_per_observation in the observation JSON. "
            "Make the next decision from current observations, using any reference only as "
            "an example. Analyze only the provided inputs. Do not use "
            "tools, run commands, access files, or control hardware. Return only "
            "the JSON object required by the output schema.\n\n"
            f"INSTRUCTIONS\n{body['instructions']}\n\n"
            "OBSERVATION JSON\n" + "\n".join(text_parts)
        )
        return schema_path, image_paths, prompt
