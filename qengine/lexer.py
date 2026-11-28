"""Tokenizer for the supported SQL subset."""

from __future__ import annotations

from dataclasses import dataclass

KEYWORDS = {
    "SELECT", "DISTINCT", "FROM", "WHERE", "GROUP", "BY", "HAVING", "ORDER", "ASC", "DESC",
    "LIMIT", "OFFSET", "AS", "AND", "OR", "NOT", "NULL", "TRUE", "FALSE", "IS", "IN",
    "BETWEEN", "LIKE", "CASE", "WHEN", "THEN", "ELSE", "END", "JOIN", "INNER", "LEFT",
    "OUTER", "ON", "CAST", "TIMESTAMP", "EXPLAIN", "NULLS", "FIRST", "LAST",
}

SYMBOLS = ["<>", "!=", "<=", ">=", "//", "||", "=", "<", ">", "+", "-", "*", "/", "%",
           "(", ")", ",", ".", ";"]


class SQLSyntaxError(ValueError):
    """Raised for malformed SQL, with the character offset of the problem."""

    def __init__(self, msg: str, pos: int = -1):
        super().__init__(f"{msg} (at offset {pos})" if pos >= 0 else msg)
        self.pos = pos


@dataclass(frozen=True)
class Token:
    kind: str  # KW, IDENT, INT, FLOAT, STR, SYM, EOF
    value: str
    pos: int


def tokenize(sql: str) -> list[Token]:
    """Split SQL text into tokens. Keywords are upper-cased, identifiers lower-cased
    unless double-quoted."""
    toks: list[Token] = []
    i, n = 0, len(sql)
    while i < n:
        c = sql[i]
        if c.isspace():
            i += 1
            continue
        if sql.startswith("--", i):
            j = sql.find("\n", i)
            i = n if j < 0 else j + 1
            continue
        if c.isdigit() or (c == "." and i + 1 < n and sql[i + 1].isdigit()):
            j = i
            seen_dot = seen_exp = False
            while j < n:
                ch = sql[j]
                if ch.isdigit():
                    j += 1
                elif ch == "." and not seen_dot and not seen_exp:
                    seen_dot = True
                    j += 1
                elif ch in "eE" and not seen_exp and j + 1 < n and (
                    sql[j + 1].isdigit() or (sql[j + 1] in "+-" and j + 2 < n and sql[j + 2].isdigit())
                ):
                    seen_exp = True
                    j += 2
                else:
                    break
            text = sql[i:j]
            toks.append(Token("FLOAT" if (seen_dot or seen_exp) else "INT", text, i))
            i = j
            continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (sql[j].isalnum() or sql[j] == "_"):
                j += 1
            word = sql[i:j]
            if word.upper() in KEYWORDS:
                toks.append(Token("KW", word.upper(), i))
            else:
                toks.append(Token("IDENT", word.lower(), i))
            i = j
            continue
        if c == "'":
            j, buf = i + 1, []
            while True:
                if j >= n:
                    raise SQLSyntaxError("unterminated string literal", i)
                if sql[j] == "'":
                    if j + 1 < n and sql[j + 1] == "'":
                        buf.append("'")
                        j += 2
                        continue
                    break
                buf.append(sql[j])
                j += 1
            toks.append(Token("STR", "".join(buf), i))
            i = j + 1
            continue
        if c == '"':
            j = sql.find('"', i + 1)
            if j < 0:
                raise SQLSyntaxError("unterminated quoted identifier", i)
            toks.append(Token("IDENT", sql[i + 1:j], i))
            i = j + 1
            continue
        for s in SYMBOLS:
            if sql.startswith(s, i):
                toks.append(Token("SYM", s, i))
                i += len(s)
                break
        else:
            raise SQLSyntaxError(f"unexpected character {c!r}", i)
    toks.append(Token("EOF", "", n))
    return toks
