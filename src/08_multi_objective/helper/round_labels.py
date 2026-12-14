"""Display names for the Confirmation Rounds. Archive keys stay unchanged."""

CONFIRMATION_IDS = {1: "ROUND_023", 2: "ROUND_024"}
_NUMBERS = {int(key.removeprefix("ROUND_")): n for n, key in CONFIRMATION_IDS.items()}


def is_confirmation(decisions):
    return bool(decisions) and all(
        d.get("selection") == "fixed_confirmation" for d in decisions.values()
    )


def confirmation_span(rounds):
    """Accept numeric batch numbers or archive IDs from reporting tables."""
    numbers = sorted({_NUMBERS[int(str(r).removeprefix("ROUND_"))] for r in rounds})
    if len(numbers) == 1:
        return f"Confirmation Round {numbers[0]}"
    return "Confirmation Rounds " + " and ".join(map(str, numbers))


def round_tick(number, fixed, *, compact=False):
    if fixed and number in _NUMBERS:
        n = _NUMBERS[number]
        return f"CR{n}" if compact else f"Confirmation Round {n}"
    return f"R{number}"
