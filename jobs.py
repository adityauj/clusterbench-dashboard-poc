"""The job-id exclusion box: reading what the reader typed, and applying it.

A module of its own rather than more of filters.py, for the reason stats.py
and pairs.py are modules: the parse is arithmetic over a string and the filter
is arithmetic over a frame, and neither needs a script context to be
exercised. filters.py owns the widget; this owns what the widget means.

Nothing here is a SQL predicate. The exclusion is applied to the frame
db.get_rows returns rather than inside the query, which is what makes the
excluded-row count the difference between two frame lengths instead of a
second counting query, and what keeps the query cache keyed on the filters
that decide which rows exist rather than on which of them the reader is
currently ignoring.
"""
import re

# One id, or two separated by a hyphen. Deliberately narrow: an en dash, a
# half-written range and a stray letter all fail it and are named back to the
# reader, because the alternative -- skipping what cannot be read -- draws a
# chart that is filtered, but not the way the box says it is.
TOKEN = re.compile(r"^(\d+)(?:\s*-\s*(\d+))?$")

# Appended to every parse error, because the reader's next question after
# "what is wrong with my input" is "so what am I looking at".
BLOCKED = " Charts unchanged until it's fixed."


def parse(text):
    """The exclusion box as ranges, or as the reason it could not be read.

    Returns (ranges, error). `ranges` is a sorted tuple of inclusive (lo, hi)
    pairs with overlaps and adjacencies merged; a lone id arrives as (n, n),
    so one shape reaches exclude() and there is no second path for it.
    `error` is None, or a complete sentence naming the first token that failed
    -- left to right, so it names the one the reader's eye reaches first.

    An error discards the whole list rather than the offending token. Half an
    exclusion is worse than none: the reader believes the box, and the chart
    is filtered some other way.

    Empty tokens are the one leniency. A doubled or trailing comma cannot
    hide a row, and blocking a reader mid-edit over one would be friction
    that protects nothing.
    """
    ranges = []
    for token in (text or "").split(","):
        token = token.strip()
        if not token:
            continue
        match = TOKEN.match(token)
        if match is None:
            return (), f'Can\'t read "{token}" as a job id or range.' + BLOCKED
        lower = int(match.group(1))
        upper = int(match.group(2)) if match.group(2) is not None else lower
        if lower < 1:
            return (), f'"{token}" is not a job id — ids start at 1.' + BLOCKED
        if upper < lower:
            return (), (
                f'"{token}" counts down — write the lower id first.' + BLOCKED
            )
        ranges.append((lower, upper))
    return _merge(ranges), None


def _merge(ranges):
    """Overlapping and adjacent ranges folded into the fewest that cover them.

    Adjacent as well as overlapping: 2100-2150 beside 2151-2200 is one batch
    however it was typed, and leaving it as two would make the count of
    excluded *jobs* depend on where the reader happened to put a comma.
    """
    merged = []
    for lower, upper in sorted(ranges):
        if merged and lower <= merged[-1][1] + 1:
            previous_lower, previous_upper = merged[-1]
            merged[-1] = (previous_lower, max(previous_upper, upper))
        else:
            merged.append((lower, upper))
    return tuple(merged)
