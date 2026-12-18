"""Console input helpers shared by the interactive scripts: numbered menus and values with defaults."""


def choose(title: str, options: list[str], default: int = 1) -> str:
    """Numbered menu, returns the chosen option. Enter keeps the default."""
    print(f"\n{title}")
    for i, option in enumerate(options, 1):
        print(f"  {i}. {option}{'  (default)' if i == default else ''}")
    while True:
        answer = input(f"> [{default}] ").strip()
        if not answer:
            return options[default - 1]
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        print(f"  enter a number from 1 to {len(options)}")


def ask_value(title: str, default, cast=int, check=lambda v: True, hint: str = ""):
    """Ask for a number (or text with cast=str). Enter keeps the default."""
    while True:
        answer = input(f"{title} [{default}]: ").strip()
        if not answer:
            return default
        try:
            value = cast(answer)
        except ValueError:
            print(f"  not a valid value{', ' + hint if hint else ''}")
            continue
        if check(value):
            return value
        print(f"  out of range{', ' + hint if hint else ''}")


def confirm(title: str, yes: str = "start", no: str = "cancel") -> bool:
    return choose(title, [yes, no]) == yes
