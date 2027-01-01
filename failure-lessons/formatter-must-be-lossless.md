# Failure Lesson: The formatter deleted comments and rewrote expressions (FL-033)

## What happened
`funnelscript fmt` rebuilt each file from the lexer's token values and joined them with regex clean-ups. The lexer discards comments, so every `//` and `#` comment was deleted on the first run. The same regexes glued every `<` to its neighbours, so `when (value < 3)` became `when(value<3)`, and author line breaks inside long expressions were joined into one line. The idempotency tests passed, because running the formatter twice on its own output is stable even when the first run lost text.

## Incorrect assumption
An idempotent formatter is a safe formatter.

## Guard
The formatter now re-emits each token from its exact source span, scans the text between tokens for comments and blank lines, and decides `<`/`>` spacing from type context (`Pool<int>` versus `v < 3`). `tests/test_formatter.py` asserts on every repository source that the token stream and the comment count are unchanged, in addition to idempotency. Any new formatter rule must keep both assertions green (issue #41).
