from dataclasses import replace

from .session import Session


class LiveFlow:
    def __init__(self, settings, debounce):
        self.session = Session(replace(settings, debounce_seconds=debounce))
        self.previous = None

    def defer_reply(self, event, now):
        # Restore this turn if the window changed before the text was written.
        self.session.count -= 1
        self.session.pending = event.original.splitlines()
        self.session.due = now + self.session.settings.debounce_seconds

    def observe(self, rows, direction, now, on_customer=lambda _: None):
        keys = tuple((row.key, row.text) for row in rows)
        previous, self.previous = self.previous, keys
        if previous is None or keys == previous:
            return None
        overlap = 0
        if previous:
            for n in range(min(len(previous), len(keys)), 0, -1):
                if previous[-n:] == keys[:n]:
                    overlap = n
                    break
            if not overlap or overlap == len(keys):
                return self.session.handoff("聊天列表发生变化，请回到最底部重新开始")

        # Assess the whole visible batch before releasing a reply.
        for row in rows[overlap:]:
            side = direction(row)
            if side is None:
                return self.session.handoff("看到了新内容，但无法确认消息方向或原文", row.text)
            if side == "own" and self.session.pending:
                return self.session.handoff("检测到聊天窗口已出现己方回复，本轮交给人工")
            if side == "client":
                on_customer(row.text)
                event = self.session.receive(row.text, now)
                if event:
                    return event
        return None
