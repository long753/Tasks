"""Episode progress shared by static and dynamic LIBERO evaluation."""

from tqdm import tqdm


class EvalProgress(tqdm):
    def __init__(self, total: int, desc: str, done: int = 0, successes: int = 0):
        super().__init__(
            total=total,
            initial=done,
            desc=desc,
            dynamic_ncols=True,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]",
        )
        self.successes = successes

    def start_episode(self, task: str):
        self.task = task
        rate = f"{self.successes / self.n:.1%}" if self.n else "--"
        self.set_postfix_str(f"{task} SR={rate}")

    def finish_episode(self, success: int):
        self.successes += success
        self.set_postfix_str(f"{self.task} SR={self.successes / (self.n + 1):.1%}", refresh=False)
        self.update()
