# Standard library
import re


def split_into_lines(text):
    """Split a lyric into its non-empty lines, collapsing extra spaces inside each line."""
    lines = (re.sub(r"\s+", " ", line).strip() for line in str(text).splitlines())
    return [line for line in lines if re.search(r"[A-Za-z]", line)]


def vader_line_scores(lines, analyzer, threshold=0.05):
    """Score every line of a song with VADER.

    Returns the mean compound score of the lines and the share of lines that are
    positive (compound >= threshold) or negative (compound <= -threshold).
    Songs without lines get 0 for every value.
    """
    if not lines:
        return {"mean_compound": 0.0, "positive_share": 0.0, "negative_share": 0.0}

    compounds = [analyzer.polarity_scores(line)["compound"] for line in lines]
    n_lines = len(compounds)
    return {
        "mean_compound": sum(compounds) / n_lines,
        "positive_share": sum(c >= threshold for c in compounds) / n_lines,
        "negative_share": sum(c <= -threshold for c in compounds) / n_lines,
    }


SECTION_TAG_LINE = re.compile(r"^\s*\[([^\]\n]{1,80})\]\s*$")


def section_line_scores(raw_lyrics, analyzer, sections=("chorus", "verse")):
    """Mean VADER compound score of the lines under each section tag of a raw lyric.

    A line such as "[Chorus]" or "[Verse 2: Artist]" opens a section; the lines that
    follow belong to it until the next tag. Pre- and post-choruses are ignored.
    Returns {section: mean compound}, with NaN for sections the song does not have.
    """
    scores = {section: [] for section in sections}
    current = None
    for line in str(raw_lyrics).splitlines():
        tag = SECTION_TAG_LINE.match(line)
        if tag:
            label = tag.group(1).lower().split(":")[0].strip()
            current = None
            if not label.startswith(("pre", "post")):
                current = next((section for section in sections if section in label), None)
            continue
        if current and re.search(r"[A-Za-z]", line):
            scores[current].append(analyzer.polarity_scores(line.strip())["compound"])
    return {section: (sum(v) / len(v) if v else float("nan")) for section, v in scores.items()}
