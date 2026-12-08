//! Full Clausewitz v1.20 Lexer with exact `(file_id, line)` source spans.
//!
//! Handles all HOI4 script operators (`=`, `<`, `>`, `<=`, `>=`, `!=`, `==`, `?=` fallback),
//! quoted strings (including escaped `\"` and multi-line strings), `#` comments outside quotes,
//! and bare tokens (`@const`, `var:x`, `event_target:y`, `ROOT.my_var`, `token:z`, UTF-8 identifiers).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct Span {
    pub file_id: u16,
    pub line: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Op {
    Eq,
    Lt,
    Gt,
    Le,
    Ge,
    Ne,
    /// Bare scalar element inside a value list `{ a b c }` (no operator).
    Bare,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokKind {
    LBrace,
    RBrace,
    Op(Op),
    Str(String),
    Ident(String),
}

#[derive(Debug, Clone)]
pub struct Token {
    pub kind: TokKind,
    pub span: Span,
}

pub fn tokenize(text: &str, file_id: u16) -> (Vec<Token>, Vec<(Span, String)>) {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut line = 1u32;
    let mut toks = Vec::with_capacity(n / 6);
    let mut errors = Vec::new();

    while i < n {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\r' | b';' => {
                i += 1;
            }
            b'\n' => {
                line += 1;
                i += 1;
            }
            b'#' => {
                // Skip comment until end of line
                while i < n && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'{' => {
                toks.push(Token {
                    kind: TokKind::LBrace,
                    span: Span { file_id, line },
                });
                i += 1;
            }
            b'}' => {
                toks.push(Token {
                    kind: TokKind::RBrace,
                    span: Span { file_id, line },
                });
                i += 1;
            }
            b'=' => {
                let sp = Span { file_id, line };
                if i + 1 < n && bytes[i + 1] == b'=' {
                    i += 2;
                } else {
                    i += 1;
                }
                toks.push(Token {
                    kind: TokKind::Op(Op::Eq),
                    span: sp,
                });
            }
            b'<' => {
                let sp = Span { file_id, line };
                if i + 1 < n && bytes[i + 1] == b'=' {
                    i += 2;
                    toks.push(Token {
                        kind: TokKind::Op(Op::Le),
                        span: sp,
                    });
                } else {
                    i += 1;
                    toks.push(Token {
                        kind: TokKind::Op(Op::Lt),
                        span: sp,
                    });
                }
            }
            b'>' => {
                let sp = Span { file_id, line };
                if i + 1 < n && bytes[i + 1] == b'=' {
                    i += 2;
                    toks.push(Token {
                        kind: TokKind::Op(Op::Ge),
                        span: sp,
                    });
                } else {
                    i += 1;
                    toks.push(Token {
                        kind: TokKind::Op(Op::Gt),
                        span: sp,
                    });
                }
            }
            b'!' if i + 1 < n && bytes[i + 1] == b'=' => {
                toks.push(Token {
                    kind: TokKind::Op(Op::Ne),
                    span: Span { file_id, line },
                });
                i += 2;
            }
            b'"' => {
                let start_line = line;
                i += 1; // skip opening quote
                let mut s = String::new();
                let mut closed = false;
                while i < n {
                    let ch = bytes[i];
                    if ch == b'\\' && i + 1 < n && (bytes[i + 1] == b'"' || bytes[i + 1] == b'\\') {
                        s.push(bytes[i + 1] as char);
                        i += 2;
                        continue;
                    }
                    if ch == b'"' {
                        i += 1;
                        closed = true;
                        break;
                    }
                    if ch == b'\n' {
                        line += 1;
                    }
                    // Decode UTF-8 char cleanly
                    let slice = &text[i..];
                    if let Some(c) = slice.chars().next() {
                        s.push(c);
                        i += c.len_utf8();
                    } else {
                        i += 1;
                    }
                }
                if !closed {
                    errors.push((
                        Span {
                            file_id,
                            line: start_line,
                        },
                        "unterminated quoted string".to_string(),
                    ));
                }
                toks.push(Token {
                    kind: TokKind::Str(s),
                    span: Span {
                        file_id,
                        line: start_line,
                    },
                });
            }
            _ => {
                // Bare identifier / number / path / @const / date / [scripted expr]
                let start = i;
                let start_line = line;
                // Handle Clausewitz inline math `@[ ... ]` cleanly if present
                if b == b'@' && i + 1 < n && bytes[i + 1] == b'[' {
                    let mut bdepth = 0i32;
                    while i < n {
                        if bytes[i] == b'[' {
                            bdepth += 1;
                        } else if bytes[i] == b']' {
                            bdepth -= 1;
                            if bdepth <= 0 {
                                i += 1;
                                break;
                            }
                        } else if bytes[i] == b'\n' {
                            line += 1;
                        }
                        i += 1;
                    }
                    toks.push(Token {
                        kind: TokKind::Ident(text[start..i].to_string()),
                        span: Span {
                            file_id,
                            line: start_line,
                        },
                    });
                    continue;
                }
                while i < n {
                    let c = bytes[i];
                    if matches!(
                        c,
                        b' ' | b'\t' | b'\r' | b'\n' | b'{' | b'}' | b'=' | b'<' | b'>' | b'#' | b'"' | b';'
                    ) {
                        break;
                    }
                    if c == b'!' && i + 1 < n && bytes[i + 1] == b'=' {
                        break;
                    }
                    i += 1;
                }
                let raw = &text[start..i];
                if !raw.is_empty() {
                    toks.push(Token {
                        kind: TokKind::Ident(raw.to_string()),
                        span: Span {
                            file_id,
                            line: start_line,
                        },
                    });
                } else {
                    // Safety progress
                    i += 1;
                }
            }
        }
    }

    (toks, errors)
}
