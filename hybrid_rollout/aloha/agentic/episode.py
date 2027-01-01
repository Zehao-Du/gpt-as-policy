"""Use HexaShell's PiPER session with local SDK and Codex adapters."""

import logging
from pathlib import Path

from hexashell.real.urai.session import UraiSession
from hexashell.runtime.episode import Episode, Settings

from .gateway import CodexGateway
from .tools import SDKClient, SDKHost


class AlohaSession(UraiSession):
    bench = "aloha"
    proxy = "hexashell.real.aloha_proxy"

    def __init__(self, controller, estimator):
        args = controller.args
        super().__init__("", args.prompt, task_name=args.task_type, step_limit=args.step_limit,
                         speed_m_s=args.tcp_speed)
        self.controller = controller
        self.estimator = estimator

    def prompt_folder(self):
        return str(Path(__file__).resolve().parent / "prompts")

    def card(self, settings):
        card, metadata = super().card(settings)
        if self.controller.dual and self.info["task_name"] == "paper_fold_half":
            guide = Path(self.prompt_folder()) / "tasks" / "paper_fold_half.md"
            card += "\n" + guide.read_text(encoding="utf-8")
        return card, metadata

    def codex_gateway(self, settings, log):
        return CodexGateway(self.controller.args, log)

    def open(self, settings, rec, attach):
        self.rec = rec
        self.client = SDKClient(self.controller, self.estimator)
        self.host = SDKHost(self.client, self.instruction, task_name=self.info["task_name"],
                            step_limit=self.step_limit, speed_m_s=self.speed_m_s, log=rec.event,
                            attach=attach, record_state=rec.state)
        rec.state({"step": 0, "arms": self.host.arms})

    def over_text(self):
        if self.client and self.client.failure:
            return "SDK execution stopped: " + self.client.failure
        return super().over_text()

    def report(self, finish):
        report = super().report(finish)
        if self.client and self.client.failure:
            report["sdk_failure"] = self.client.failure
        return report

    def timing_note(self):
        return "The SDK runs in real time. Each motion costs ceil(actual elapsed seconds / 0.04) steps."


def run_episode(controller, estimator):
    args = controller.args
    settings = Settings(api="codex", model=args.codex_model or "CODEX_HOME default", reasoning_effort=args.gpt_reasoning_effort,
                        max_turns=args.steps, budget_s=args.budget_s, script=args.script,
                        request_timeout_s=args.gpt_timeout, context_window=args.context_window,
                        compact_limit=args.compact_limit, images_max=args.images_max,
                        images_low=args.images_low, images_bytes_max=args.images_bytes_max)
    episode = Episode(AlohaSession(controller, estimator), settings, Path(args.ui_trace_dir) / "agentic")
    logging.info("HexaShell records: %s", episode.rec.dir)
    episode.run()
    if episode.session.client and episode.session.client.failure:
        raise RuntimeError(episode.session.over_text())
    if episode.end in ("error", "gateway_error"):
        raise RuntimeError(f"HexaShell {episode.end}: {episode.errors}")
    logging.info("HexaShell ended: %s %s", episode.end, episode.finish)
    return episode
