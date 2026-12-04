import logging


class Agent:
    """Base class for the agents. Gives every log line a coloured [name] prefix."""

    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"
    BG_BLACK = "\033[40m"
    RESET = "\033[0m"

    name: str = ""
    color: str = WHITE

    def log(self, message: str):
        logging.info("%s[%s] %s%s", self.BG_BLACK + self.color, self.name, message, self.RESET)
