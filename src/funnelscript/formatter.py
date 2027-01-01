"""Source code formatter for FunnelScript DSL and World declarations.

Research: docs/meta-ontology/02_IMPLEMENTATION_ROADMAP.md

Contract:
- Idempotent: format_funnelscript(format_funnelscript(s)) == format_funnelscript(s).
- Lossless: every token is re-emitted from its exact source text, and every comment
  survives. At most one blank line is kept between statements.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from funnelscript.tokens import Lexer, Token, TokenType

MAX_WIDTH = 100
INDENT = "  "

_GLUE_AFTER = {TokenType.LPAREN, TokenType.LBRACKET, TokenType.DOT, TokenType.DOTDOT}
_GLUE_BEFORE = {
    TokenType.RPAREN,
    TokenType.RBRACKET,
    TokenType.COMMA,
    TokenType.SEMICOLON,
    TokenType.COLON,
    TokenType.DOT,
    TokenType.DOTDOT,
}
_UNARY_CONTEXT = {
    TokenType.LPAREN,
    TokenType.LBRACKET,
    TokenType.COMMA,
    TokenType.ASSIGN,
    TokenType.COLON,
    TokenType.PLUS,
    TokenType.MINUS,
    TokenType.STAR,
    TokenType.SLASH,
    TokenType.GT,
    TokenType.LT,
    TokenType.GTE,
    TokenType.LTE,
    TokenType.EQ,
    TokenType.NEQ,
    TokenType.ARROW,
    TokenType.FAT_ARROW,
}
_UNARY_WORDS = {"after", "return"}
_TYPE_END = {TokenType.ASSIGN, TokenType.SEMICOLON, TokenType.LBRACE}


@dataclass
class _Trivia:
    """Comments and blank lines found in the source between two tokens.

    `items` keeps source order: a comment string, or "" for a blank line.
    """

    trailing: str | None = None
    items: list[str] = field(default_factory=list)


def _comment_start(line: str) -> int:
    found = [index for index in (line.find("//"), line.find("#")) if index >= 0]
    return min(found) if found else -1


def _scan_trivia(gap: str, after_token: bool) -> _Trivia:
    """Collect comments and blank lines from the raw text between two tokens."""
    trivia = _Trivia()
    segments = gap.split("\n")
    last = len(segments) - 1
    for position, segment in enumerate(segments):
        start = _comment_start(segment)
        if start >= 0:
            comment = segment[start:].rstrip()
            if position == 0 and after_token:
                trivia.trailing = comment
            else:
                trivia.items.append(comment)
        elif 0 < position < last and not segment.strip():
            if not trivia.items or trivia.items[-1] != "":
                trivia.items.append("")
    return trivia


class _SourceIndex:
    """Maps a token's 1-based line/column span onto absolute source offsets."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.line_starts = [0]
        for index, char in enumerate(source):
            if char == "\n":
                self.line_starts.append(index + 1)

    def offset(self, line: int, column: int) -> int:
        return self.line_starts[line - 1] + column - 1

    def text(self, token: Token) -> str:
        span = token.span
        if span is None:
            return str(token.value)
        start = self.offset(span.start_line, span.start_col)
        return self.source[start : self.offset(span.end_line, span.end_col)]

    def token_start(self, token: Token) -> int:
        if token.type == TokenType.EOF or token.span is None:
            return len(self.source)
        return self.offset(token.span.start_line, token.span.start_col)

    def token_end(self, token: Token) -> int:
        assert token.span is not None
        return self.offset(token.span.end_line, token.span.end_col)


class _Writer:
    """Accumulates formatted lines while tracking indentation and the open line."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.parts: list[str] = []
        self.depth = 0
        self.extra = 0

    def flush(self) -> None:
        if self.parts:
            indent = INDENT * (self.depth + self.extra)
            self.lines.append(indent + "".join(self.parts).rstrip())
            self.parts = []
        self.extra = 0

    def comment_line(self, comment: str) -> None:
        self.flush()
        self.lines.append(INDENT * self.depth + comment)

    def blank(self) -> None:
        self.flush()
        if self.lines and self.lines[-1] != "" and not self.lines[-1].endswith("{"):
            self.lines.append("")

    def trailing(self, comment: str) -> None:
        if self.parts:
            self.parts.append("  " + comment)
            self.flush()
        elif self.lines:
            self.lines[-1] = f"{self.lines[-1]}  {comment}"


def _is_unary_minus(prev: Token | None, prev_text: str) -> bool:
    if prev is None:
        return True
    return prev.type in _UNARY_CONTEXT or prev_text in _UNARY_WORDS


def _is_generic_bracket(prev: Token | None, tok: Token, state: _FormatState) -> bool:
    """True when `<`/`>` delimit type arguments (`Pool<int>`) rather than compare."""
    if not state.in_type:
        return False
    if tok.type == TokenType.LT:
        return prev is not None and prev.type == TokenType.IDENTIFIER
    return tok.type == TokenType.GT and state.type_depth > 0


def _space_before(prev: Token | None, prev_text: str, tok: Token, state: _FormatState) -> bool:
    """Decide whether a separating space precedes `tok` on the current line."""
    if prev is None or tok.type in _GLUE_BEFORE or prev.type in _GLUE_AFTER:
        return False
    if state.unary_pending:
        return False
    if tok.type == TokenType.LPAREN:
        return prev.type != TokenType.IDENTIFIER or prev_text in state.keyword_calls
    if _is_generic_bracket(prev, tok, state):
        return False
    return not (state.type_depth and prev.type == TokenType.LT)


@dataclass
class _FormatState:
    in_type: bool = False
    type_depth: int = 0
    unary_pending: bool = False
    inline_braces: int = 0
    paren_depth: int = 0
    keyword_calls: frozenset[str] = frozenset({"when", "delay", "branch", "on"})


def _update_type_context(state: _FormatState, prev: Token | None, tok: Token) -> None:
    """Track whether `<`/`>` are generic brackets (type position) or comparisons."""
    if tok.type == TokenType.COLON:
        state.in_type = True
        return
    if not state.in_type:
        return
    if tok.type == TokenType.LT and prev is not None and prev.type == TokenType.IDENTIFIER:
        state.type_depth += 1
    elif tok.type == TokenType.GT and state.type_depth:
        state.type_depth -= 1
    elif state.type_depth == 0 and (
        tok.type in _TYPE_END or tok.type in (TokenType.COMMA, TokenType.RPAREN)
    ):
        state.in_type = False


class _Formatter:
    def __init__(self, source: str, tokens: list[Token]) -> None:
        self.index = _SourceIndex(source)
        self.tokens = tokens
        self.out = _Writer()
        self.state = _FormatState()
        self.in_import = False

    def run(self) -> str:
        prev: Token | None = None
        cursor = 0
        for position, tok in enumerate(self.tokens):
            gap = self.index.source[cursor : self.index.token_start(tok)]
            self._emit_trivia(_scan_trivia(gap, prev is not None))
            if tok.type == TokenType.EOF:
                break
            if "\n" in gap and self.out.parts and self._breakable(tok):
                self._break_continuation(tok)
            self._emit_token(prev, tok, self.tokens[position + 1])
            cursor = self.index.token_end(tok)
            prev = tok
        self.out.flush()
        while self.out.lines and self.out.lines[-1] == "":
            self.out.lines.pop()
        return "\n".join(self.out.lines) + "\n" if self.out.lines else ""

    def _emit_trivia(self, trivia: _Trivia) -> None:
        if trivia.trailing:
            self.out.trailing(trivia.trailing)
        for item in trivia.items:
            if item:
                self.out.comment_line(item)
            elif self.out.lines or self.out.parts:
                self.out.blank()

    def _emit_token(self, prev: Token | None, tok: Token, nxt: Token) -> None:
        text = self.index.text(tok)
        prev_text = self.index.text(prev) if prev is not None else ""
        if tok.type == TokenType.IDENTIFIER and text == "import" and not self.out.parts:
            self.in_import = True
        if tok.type == TokenType.LBRACE and not self.in_import:
            self._open_block()
            return
        if tok.type == TokenType.RBRACE and not self.state.inline_braces:
            self._close_block(nxt)
            return
        self._emit_inline(prev, prev_text, tok, text)

    def _emit_inline(self, prev: Token | None, prev_text: str, tok: Token, text: str) -> None:
        if self.out.parts and _space_before(prev, prev_text, tok, self.state):
            self.out.parts.append(" ")
        _update_type_context(self.state, prev, tok)
        self._track_parens(tok)
        self.state.unary_pending = tok.type == TokenType.MINUS and _is_unary_minus(prev, prev_text)
        if tok.type == TokenType.LBRACE:
            self.state.inline_braces += 1
        elif tok.type == TokenType.RBRACE:
            self.state.inline_braces -= 1
        self.out.parts.append(text)
        if tok.type == TokenType.SEMICOLON:
            self._end_statement()

    def _track_parens(self, tok: Token) -> None:
        if tok.type in (TokenType.LPAREN, TokenType.LBRACKET):
            self.state.paren_depth += 1
        elif tok.type in (TokenType.RPAREN, TokenType.RBRACKET):
            self.state.paren_depth = max(0, self.state.paren_depth - 1)

    def _breakable(self, tok: Token) -> bool:
        if tok.type == TokenType.LBRACE:
            return False
        return tok.type != TokenType.RBRACE or self.state.inline_braces > 0

    def _break_continuation(self, tok: Token) -> None:
        """Keep an author's line break inside a statement, indented by open brackets."""
        self.out.flush()
        closes = tok.type in (TokenType.RPAREN, TokenType.RBRACKET, TokenType.RBRACE)
        closes_paren = tok.type in (TokenType.RPAREN, TokenType.RBRACKET)
        open_brackets = self.state.paren_depth - (1 if closes_paren else 0)
        self.out.extra = open_brackets if open_brackets > 0 else (0 if closes else 1)

    def _end_statement(self) -> None:
        if self.in_import:
            self._wrap_import()
        self.in_import = False
        self.state.in_type = False
        self.state.type_depth = 0
        self.state.paren_depth = 0
        self.out.flush()

    def _wrap_import(self) -> None:
        line = "".join(self.out.parts)
        if len(INDENT * self.out.depth + line) <= MAX_WIDTH or "{" not in line:
            return
        head, _, rest = line.partition("{")
        names = [name.strip() for name in rest.rsplit("}", 1)[0].split(",")]
        self.out.parts = [head.rstrip() + " {"]
        self.out.flush()
        self.out.depth += 1
        for position, name in enumerate(names):
            self.out.parts = [name + ("," if position < len(names) - 1 else "")]
            self.out.flush()
        self.out.depth -= 1
        self.out.parts = ["};"]

    def _open_block(self) -> None:
        if self.out.parts:
            self.out.parts.append(" ")
        self.out.parts.append("{")
        self.out.flush()
        self.out.depth += 1
        self.state.in_type = False

    def _close_block(self, nxt: Token) -> None:
        self.out.flush()
        while self.out.lines and self.out.lines[-1] == "":
            self.out.lines.pop()
        self.out.depth = max(0, self.out.depth - 1)
        self.out.parts.append("}")
        if nxt.type == TokenType.SEMICOLON:
            return
        if nxt.type == TokenType.ELSE:
            return
        self.out.flush()


def format_funnelscript(source: str) -> str:
    """Format FunnelScript source with 2-space indentation, keeping comments and literals."""
    if not source.strip():
        return ""
    tokens = Lexer(source).tokenize()
    if not tokens or tokens[-1].type != TokenType.EOF:
        return source
    return _Formatter(source, tokens).run()
