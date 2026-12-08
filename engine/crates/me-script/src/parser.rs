//! Ordered Recursive-Descent Clausewitz AST Parser.
//!
//! Key Clausewitz properties honored losslessly:
//! - Duplicate keys (`prerequisite`, `modifier`, `if`, `option`, ...) stay ordered in `Vec<Stmt>`.
//! - `@const = value` file-local constants are recorded & substituted into subsequent scalar values
//!   (and `common/script_constants` global constants can be injected prior to parsing).
//! - Tagged blocks (`color = rgb { 10 20 30 }`, `color = hsv { ... }`) are preserved as `Val::TaggedBlock`.
//! - Anonymous blocks inside blocks (e.g. `available = { { ... } }` or color lists `{ { 1 2 3 } }`) are preserved.
//! - Every `Stmt` carries its exact `Span { file_id, line }` for mandatory coverage auditing.

use crate::lexer::{tokenize, Op, Span, TokKind, Token};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Val {
    Scalar(String),
    Block(Vec<Stmt>),
    TaggedBlock(String, Vec<Stmt>),
    Bare,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stmt {
    pub key: String,
    pub op: Op,
    pub val: Val,
    pub span: Span,
}

impl Stmt {
    #[inline]
    pub fn as_scalar(&self) -> Option<&str> {
        match &self.val {
            Val::Scalar(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_block(&self) -> Option<&[Stmt]> {
        match &self.val {
            Val::Block(v) | Val::TaggedBlock(_, v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_f32(&self) -> Option<f32> {
        self.as_scalar()?.parse::<f32>().ok()
    }

    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        self.as_scalar()?.parse::<i64>().ok()
    }

    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match self.as_scalar()? {
            "yes" | "YES" | "true" | "TRUE" => Some(true),
            "no" | "NO" | "false" | "FALSE" => Some(false),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParseError {
    pub span: Span,
    pub message: String,
}

#[derive(Debug, Clone)]
pub struct ParsedFile {
    pub file_id: u16,
    pub stmts: Vec<Stmt>,
    pub local_consts: HashMap<String, String>,
    pub errors: Vec<ParseError>,
}

pub fn parse_str(
    text: &str,
    file_id: u16,
    global_consts: Option<&HashMap<String, String>>,
) -> ParsedFile {
    let (toks, lex_errs) = tokenize(text, file_id);
    let mut errors: Vec<ParseError> = lex_errs
        .into_iter()
        .map(|(span, message)| ParseError { span, message })
        .collect();
    let mut local_consts: HashMap<String, String> = HashMap::new();
    let mut pos = 0usize;
    let stmts = parse_stmts(
        &toks,
        &mut pos,
        false,
        0,
        &mut local_consts,
        global_consts,
        &mut errors,
    );
    ParsedFile {
        file_id,
        stmts,
        local_consts,
        errors,
    }
}

fn resolve_const(
    raw: &str,
    local_consts: &HashMap<String, String>,
    global_consts: Option<&HashMap<String, String>>,
) -> String {
    if let Some(v) = raw.strip_prefix('@') {
        if raw.starts_with("@[") && raw.ends_with(']') {
            // Simple inline arithmetic evaluator for `@[ expr ]` (e.g. `@[ 1 + 2 ]` or `@[ @x + 1 ]`)
            let inner = &raw[2..raw.len() - 1];
            if let Some(num) = eval_inline_math(inner, local_consts, global_consts) {
                return format_num(num);
            }
            return raw.to_string();
        }
        if let Some(found) = local_consts.get(raw).or_else(|| local_consts.get(v)) {
            return found.clone();
        }
        if let Some(gc) = global_consts {
            if let Some(found) = gc.get(raw).or_else(|| gc.get(v)) {
                return found.clone();
            }
        }
    }
    raw.to_string()
}

fn format_num(v: f64) -> String {
    if (v - v.round()).abs() < 1e-6 {
        format!("{}", v.round() as i64)
    } else {
        format!("{:.4}", v)
    }
}

fn eval_inline_math(
    expr: &str,
    local_consts: &HashMap<String, String>,
    global_consts: Option<&HashMap<String, String>>,
) -> Option<f64> {
    // Tokenize +, -, *, /, (, ), numbers, @ident
    let mut tokens: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in expr.chars() {
        if ch.is_whitespace() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
        } else if matches!(ch, '+' | '-' | '*' | '/' | '(' | ')') {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            tokens.push(ch.to_string());
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    let mut idx = 0usize;
    fn parse_add(
        t: &[String],
        i: &mut usize,
        lc: &HashMap<String, String>,
        gc: Option<&HashMap<String, String>>,
    ) -> Option<f64> {
        let mut lhs = parse_mul(t, i, lc, gc)?;
        while *i < t.len() {
            match t[*i].as_str() {
                "+" => {
                    *i += 1;
                    lhs += parse_mul(t, i, lc, gc)?;
                }
                "-" => {
                    *i += 1;
                    lhs -= parse_mul(t, i, lc, gc)?;
                }
                _ => break,
            }
        }
        Some(lhs)
    }
    fn parse_mul(
        t: &[String],
        i: &mut usize,
        lc: &HashMap<String, String>,
        gc: Option<&HashMap<String, String>>,
    ) -> Option<f64> {
        let mut lhs = parse_atom(t, i, lc, gc)?;
        while *i < t.len() {
            match t[*i].as_str() {
                "*" => {
                    *i += 1;
                    lhs *= parse_atom(t, i, lc, gc)?;
                }
                "/" => {
                    *i += 1;
                    let r = parse_atom(t, i, lc, gc)?;
                    if r.abs() < 1e-12 {
                        return None;
                    }
                    lhs /= r;
                }
                _ => break,
            }
        }
        Some(lhs)
    }
    fn parse_atom(
        t: &[String],
        i: &mut usize,
        lc: &HashMap<String, String>,
        gc: Option<&HashMap<String, String>>,
    ) -> Option<f64> {
        if *i >= t.len() {
            return None;
        }
        if t[*i] == "-" {
            *i += 1;
            return Some(-parse_atom(t, i, lc, gc)?);
        }
        if t[*i] == "+" {
            *i += 1;
            return parse_atom(t, i, lc, gc);
        }
        if t[*i] == "(" {
            *i += 1;
            let v = parse_add(t, i, lc, gc)?;
            if *i < t.len() && t[*i] == ")" {
                *i += 1;
            }
            return Some(v);
        }
        let tok = &t[*i];
        *i += 1;
        if let Ok(v) = tok.parse::<f64>() {
            return Some(v);
        }
        let lookup = lc
            .get(tok)
            .or_else(|| tok.strip_prefix('@').and_then(|s| lc.get(s)))
            .or_else(|| gc.and_then(|g| g.get(tok)))
            .or_else(|| tok.strip_prefix('@').and_then(|s| gc.and_then(|g| g.get(s))))?;
        lookup.parse::<f64>().ok()
    }
    parse_add(&tokens, &mut idx, local_consts, global_consts)
}

fn parse_stmts(
    toks: &[Token],
    pos: &mut usize,
    expect_rbrace: bool,
    depth: u32,
    local_consts: &mut HashMap<String, String>,
    global_consts: Option<&HashMap<String, String>>,
    errors: &mut Vec<ParseError>,
) -> Vec<Stmt> {
    let mut out = Vec::new();
    while *pos < toks.len() {
        let tok = &toks[*pos];
        match &tok.kind {
            TokKind::RBrace => {
                if expect_rbrace {
                    *pos += 1;
                    return out;
                } else {
                    // Occasional PDX stray closing brace at top-level — log error & advance
                    errors.push(ParseError {
                        span: tok.span,
                        message: "unexpected stray '}' at top level".to_string(),
                    });
                    *pos += 1;
                    continue;
                }
            }
            TokKind::LBrace => {
                // Anonymous nested block inside a list (e.g., `{ { 1 2 } { 3 4 } }`)
                let sp = tok.span;
                *pos += 1;
                let kids = parse_stmts(toks, pos, true, depth + 1, local_consts, global_consts, errors);
                out.push(Stmt {
                    key: String::new(),
                    op: Op::Bare,
                    val: Val::Block(kids),
                    span: sp,
                });
            }
            TokKind::Ident(k) | TokKind::Str(k) => {
                let key = k.clone();
                let sp = tok.span;
                *pos += 1;

                // Check if next token is an operator (`=`, `<`, `>`, `<=`, `>=`, `!=`)
                if let Some(TokKind::Op(op)) = toks.get(*pos).map(|t| &t.kind) {
                    let op = *op;
                    *pos += 1;
                    match toks.get(*pos).map(|t| &t.kind) {
                        Some(TokKind::LBrace) => {
                            *pos += 1;
                            let kids = parse_stmts(
                                toks,
                                pos,
                                true,
                                depth + 1,
                                local_consts,
                                global_consts,
                                errors,
                            );
                            out.push(Stmt {
                                key,
                                op,
                                val: Val::Block(kids),
                                span: sp,
                            });
                        }
                        Some(TokKind::Ident(v)) | Some(TokKind::Str(v)) => {
                            let val_str = v.clone();
                            *pos += 1;
                            // Check tagged block (`rgb { ... }`, `hsv { ... }`, `HSV { ... }`)
                            if matches!(toks.get(*pos).map(|t| &t.kind), Some(TokKind::LBrace)) {
                                *pos += 1;
                                let kids = parse_stmts(
                                    toks,
                                    pos,
                                    true,
                                    depth + 1,
                                    local_consts,
                                    global_consts,
                                    errors,
                                );
                                out.push(Stmt {
                                    key,
                                    op,
                                    val: Val::TaggedBlock(val_str, kids),
                                    span: sp,
                                });
                            } else {
                                let resolved = resolve_const(&val_str, local_consts, global_consts);
                                // Record `@local_const = value` definitions!
                                if key.starts_with('@') && op == Op::Eq {
                                    local_consts.insert(key.clone(), resolved.clone());
                                }
                                out.push(Stmt {
                                    key,
                                    op,
                                    val: Val::Scalar(resolved),
                                    span: sp,
                                });
                            }
                        }
                        Some(TokKind::RBrace) | None => {
                            errors.push(ParseError {
                                span: sp,
                                message: format!("missing value after '{}'", key),
                            });
                        }
                        Some(TokKind::Op(op2)) => {
                            errors.push(ParseError {
                                span: sp,
                                message: format!("unexpected operator {:?} after '{}'", op2, key),
                            });
                            *pos += 1;
                        }
                    }
                } else {
                    // Bare list element (e.g. `{ 101 102 103 }` or `{ GER ITA }`)
                    let resolved = resolve_const(&key, local_consts, global_consts);
                    out.push(Stmt {
                        key: resolved,
                        op: Op::Bare,
                        val: Val::Bare,
                        span: sp,
                    });
                }
            }
            TokKind::Op(op) => {
                errors.push(ParseError {
                    span: tok.span,
                    message: format!("unexpected stray operator {:?}", op),
                });
                *pos += 1;
            }
        }
    }
    if expect_rbrace {
        let sp = toks.last().map(|t| t.span).unwrap_or_default();
        errors.push(ParseError {
            span: sp,
            message: format!("unclosed block (missing '}}' at depth {})", depth),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clausewitz_parser_operators_consts_and_duplicates() {
        let src = r#"
            @base_cost = 5
            @double_cost = @[ @base_cost * 2 ]
            focus_tree = {
                id = test_tree
                focus = {
                    id = GER_test
                    cost = @double_cost
                    prerequisite = { focus = A focus = B }
                    prerequisite = { focus = C }
                    available = {
                        num_of_factories >= 50
                        has_stability <= 0.85
                        tag != SOV
                        check_variable = { var = my_var value > 10 }
                    }
                    color = rgb { 120 80 40 }
                    completion_reward = {
                        add_ideas = { idea_1 idea_2 }
                    }
                }
            }
        "#;
        let pf = parse_str(src, 0, None);
        assert!(pf.errors.is_empty(), "errors: {:?}", pf.errors);
        assert_eq!(pf.local_consts.get("@double_cost").map(|s| s.as_str()), Some("10"));
        let ft = pf.stmts.iter().find(|s| s.key == "focus_tree").unwrap();
        let focus = ft.as_block().unwrap().iter().find(|s| s.key == "focus").unwrap();
        let fkids = focus.as_block().unwrap();
        assert_eq!(fkids.iter().filter(|s| s.key == "prerequisite").count(), 2);
        let cost = fkids.iter().find(|s| s.key == "cost").unwrap();
        assert_eq!(cost.as_scalar(), Some("10"));
        let avail = fkids.iter().find(|s| s.key == "available").unwrap().as_block().unwrap();
        assert_eq!(avail[0].op, Op::Ge);
        assert_eq!(avail[1].op, Op::Le);
        assert_eq!(avail[2].op, Op::Ne);
    }
}
