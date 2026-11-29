import re


def terms(text):
    return [term[:128] for term in re.findall(r"\w+", text.casefold())]


def passages(text):
    words = text.split()
    for start in range(0, len(words), 80):
        yield " ".join(words[start:start + 100])
        if start + 100 >= len(words):
            break
