"""Score exported passages using MultiHop-RAG's substring-based evaluation rules."""


def compact(s):
    return s.replace(" ", "").replace("\n", "")


def official(passages, facts):
    """Match the authors' evaluator, including their nonstandard MAP definition."""
    if not facts:
        raise ValueError("null queries are evaluated separately")
    wanted = [compact(s) for s in facts]
    found = set()
    first = 0
    score = 0.0
    for rank, line in enumerate(passages[:10], 1):
        content = compact(line)
        hits = {f for f in wanted if f in content}
        if hits and not first:
            first = rank
        score += len(hits - found) / rank
        found.update(hits)
    return (
        float(0 < first <= 4),
        float(first > 0),
        1 / first if first else 0.0,
        score / min(len(wanted), 10),
    )
