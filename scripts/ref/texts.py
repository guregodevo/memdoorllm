"""texts.py: the texts TestADescribedModelReadsTextsAsVLLM scores (MEMDOORLLM_REF_NLL), shared by vllm_nll.py and
recorded_nll.py, and how they are tokenized: each as the chat template opens a user's message around it, so memdoorllm
reads the ids vLLM read. A reference tool for a GPU host, not part of memdoorllm."""

TEXTS = {
    "prose": "The river rises in the hills to the north of the town and runs south through farmland for about forty "
             "miles before it reaches the sea. In the spring the water is high and fast, and the old stone bridge near "
             "the market has been closed more than once when the current carried branches against its arches. Most of "
             "the year, though, the river is calm. Children fish from the banks in the summer, and in the autumn the "
             "fields on either side are full of people bringing in the harvest.",
    "code": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number, iteratively.\"\"\"\n    a, b = 0, 1\n"
            "    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n\ndef is_prime(n):\n"
            "    if n < 2:\n        return False\n    for d in range(2, int(n ** 0.5) + 1):\n        if n % d == 0:\n"
            "            return False\n    return True\n",
    "facts": "Water boils at 100 degrees Celsius at sea level. The Earth orbits the Sun once a year, and the Moon "
             "orbits the Earth about once a month. Paris is the capital of France, Berlin the capital of Germany, and "
             "Madrid the capital of Spain. A triangle's angles add up to 180 degrees.",
    "long": " ".join(f"Paragraph {i}: the river rises in the hills north of town {i} and runs south for {i + 40} miles "
                     "through farmland, past a stone bridge and a market held every Saturday." for i in range(30)),
}


def encode(tok, text):
    """The ids of text as the chat template opens a user's message around it, and where the text's own begin."""
    mark = "\u2063MARK\u2063"
    full = tok.apply_chat_template([{"role": "user", "content": mark}], tokenize=False, add_generation_prompt=False)
    opening = full[:full.index(mark)]
    return tok.encode(opening + text, add_special_tokens=False), len(tok.encode(opening, add_special_tokens=False))
