//! Small things every route module needs, written once.

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::http::StatusCode;
use serde_json::{Value, json};

use crate::media::{ApiError, problem};

/// Seconds since 1970 with the fraction, like Python's `time.time()`.
pub fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// A file's modification time as Python's `stat().st_mtime` computes it (seconds + nanoseconds × 1e-9, so the float
/// is the same to the last bit and sorting or comparing with Python's values agrees).
pub fn mtime(meta: &std::fs::Metadata) -> f64 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        meta.mtime() as f64 + meta.mtime_nsec() as f64 * 1e-9
    }
    #[cfg(not(unix))]
    {
        meta.modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    }
}

/// `n` random lowercase hex characters (Python's `uuid.uuid4().hex[:n]`).
pub fn random_id(n: usize) -> String {
    let mut s = crate::random_hex(n.div_ceil(2)).unwrap_or_else(|_| format!("{:0n$x}", now().to_bits()));
    s.truncate(n);
    s
}

/// Restricts a settings file to this user. Unix needs the 0600 mode for that; Windows files inherit the account's own
/// ACLs, so there is no mode to set and `std::fs::Permissions` cannot be built there at all.
pub fn make_private(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Ok(())
    }
}

/// Writes `text` to `path` through a temporary file renamed over it, so a crash while saving never leaves half a file.
pub fn write_atomic(path: &Path, text: &[u8]) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)
}

/// JSON as Python's `json.dumps(value, indent=2)` (ensure_ascii on) writes it: like `pretty`, every character beyond
/// ASCII as `\\uXXXX` (two of them, a surrogate pair, above U+FFFF).
pub fn pretty_ascii(value: &Value) -> Vec<u8> {
    let text = String::from_utf8(pretty(value)).unwrap_or_default();
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch.is_ascii() {
            out.push(ch);
        } else {
            let mut units = [0u16; 2];
            for u in ch.encode_utf16(&mut units) {
                out.push_str(&format!("\\u{u:04x}"));
            }
        }
    }
    out.into_bytes()
}

/// JSON as Python's `json.dumps(value, ensure_ascii=False, indent=2)` lays it out.
pub fn pretty(value: &Value) -> Vec<u8> {
    serde_json::to_vec_pretty(value).unwrap_or_else(|_| b"null".to_vec())
}

/// A request body parsed as FastAPI does for a model: no body -> 422 "Field required", broken JSON -> 422
/// "json_invalid".
pub fn body_json(body: &[u8]) -> Result<Value, ApiError> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Err(ApiError::invalid(vec![problem("missing", json!(["body"]), "Field required", Value::Null)]));
    }
    // json.loads of bytes reads a UTF-8 byte order mark as such.
    let body = body.strip_prefix(b"\xef\xbb\xbf").unwrap_or(body);
    serde_json::from_slice::<Value>(body).map_err(|e| {
        let text = String::from_utf8_lossy(body);
        let (pos, msg) = py_json_error(&text).unwrap_or((e.column(), "Expecting value"));
        let mut p = problem("json_invalid", json!(["body", pos]), "JSON decode error", json!({}));
        p["ctx"] = json!({ "error": msg });
        ApiError::invalid(vec![p])
    })
}

/// Where and why Python's `json.loads` refuses `text`: (character position, message), the same words and places as
/// CPython's C scanner ("Expecting value", "Expecting ',' delimiter", "Unterminated string starting at", "Extra
/// data" ...). None when Python would accept it.
pub fn py_json_error(text: &str) -> Option<(usize, &'static str)> {
    struct Scan {
        c: Vec<char>,
        i: usize,
    }
    type Fail = (usize, &'static str);
    impl Scan {
        fn at(&self, k: usize) -> Option<char> {
            self.c.get(k).copied()
        }
        fn ws(&mut self) {
            while matches!(self.at(self.i), Some(' ' | '\t' | '\n' | '\r')) {
                self.i += 1;
            }
        }
        fn word(&self, w: &str) -> bool {
            w.chars().enumerate().all(|(k, ch)| self.at(self.i + k) == Some(ch))
        }
        fn hex4(&self, from: usize) -> bool {
            (from..from + 4).all(|k| self.at(k).is_some_and(|c| c.is_ascii_hexdigit()))
        }
        fn string(&mut self) -> Result<(), Fail> {
            let begin = self.i;
            self.i += 1;
            loop {
                let Some(ch) = self.at(self.i) else { return Err((begin, "Unterminated string starting at")) };
                match ch {
                    '"' => {
                        self.i += 1;
                        return Ok(());
                    }
                    '\\' => {
                        let Some(esc) = self.at(self.i + 1) else { return Err((begin, "Unterminated string starting at")) };
                        if esc == 'u' {
                            let next = self.i + 2;
                            // Fewer than four characters left is a bad escape; four that end the text parse, and the
                            // missing closing quote is reported next.
                            if next + 4 > self.c.len() || !self.hex4(next) {
                                return Err((next - 1, "Invalid \\uXXXX escape"));
                            }
                            let code = u32::from_str_radix(&self.c[next..next + 4].iter().collect::<String>(), 16).unwrap_or(0);
                            self.i = next + 4;
                            if (0xd800..0xdc00).contains(&code) && self.at(self.i) == Some('\\') && self.at(self.i + 1) == Some('u') && self.i + 6 < self.c.len() {
                                if !self.hex4(self.i + 2) {
                                    return Err((self.i + 1, "Invalid \\uXXXX escape"));
                                }
                                let low = u32::from_str_radix(&self.c[self.i + 2..self.i + 6].iter().collect::<String>(), 16).unwrap_or(0);
                                if (0xdc00..0xe000).contains(&low) {
                                    self.i += 6;
                                }
                            }
                        } else if "\"\\/bfnrt".contains(esc) {
                            self.i += 2;
                        } else {
                            return Err((self.i, "Invalid \\escape"));
                        }
                    }
                    c if (c as u32) < 0x20 => return Err((self.i, "Invalid control character at")),
                    _ => self.i += 1,
                }
            }
        }
        fn number(&mut self) -> Result<(), Fail> {
            let start = self.i;
            let digit = |c: Option<char>| c.is_some_and(|c| c.is_ascii_digit());
            if self.at(self.i) == Some('-') {
                self.i += 1;
                if self.i >= self.c.len() {
                    return Err((start, "Expecting value"));
                }
            }
            match self.at(self.i) {
                Some('1'..='9') => {
                    self.i += 1;
                    while digit(self.at(self.i)) {
                        self.i += 1;
                    }
                }
                Some('0') => self.i += 1,
                _ => return Err((start, "Expecting value")),
            }
            if self.at(self.i) == Some('.') && digit(self.at(self.i + 1)) {
                self.i += 2;
                while digit(self.at(self.i)) {
                    self.i += 1;
                }
            }
            if matches!(self.at(self.i), Some('e' | 'E')) && self.i + 1 < self.c.len() {
                let e_start = self.i;
                self.i += 1;
                if matches!(self.at(self.i), Some('-' | '+')) && self.i + 1 < self.c.len() {
                    self.i += 1;
                }
                while digit(self.at(self.i)) {
                    self.i += 1;
                }
                if !digit(self.at(self.i - 1)) {
                    self.i = e_start;
                }
            }
            Ok(())
        }
        fn value(&mut self) -> Result<(), Fail> {
            match self.at(self.i) {
                Some('"') => self.string(),
                Some('{') => self.object(),
                Some('[') => self.array(),
                Some('n') if self.word("null") => {
                    self.i += 4;
                    Ok(())
                }
                Some('t') if self.word("true") => {
                    self.i += 4;
                    Ok(())
                }
                Some('f') if self.word("false") => {
                    self.i += 5;
                    Ok(())
                }
                Some('N') if self.word("NaN") => {
                    self.i += 3;
                    Ok(())
                }
                Some('I') if self.word("Infinity") => {
                    self.i += 8;
                    Ok(())
                }
                Some('-') if self.word("-Infinity") => {
                    self.i += 9;
                    Ok(())
                }
                Some(_) => self.number(),
                None => Err((self.i, "Expecting value")),
            }
        }
        fn object(&mut self) -> Result<(), Fail> {
            self.i += 1;
            self.ws();
            if self.at(self.i) == Some('}') {
                self.i += 1;
                return Ok(());
            }
            loop {
                if self.at(self.i) != Some('"') {
                    return Err((self.i, "Expecting property name enclosed in double quotes"));
                }
                self.string()?;
                self.ws();
                if self.at(self.i) != Some(':') {
                    return Err((self.i, "Expecting ':' delimiter"));
                }
                self.i += 1;
                self.ws();
                self.value()?;
                self.ws();
                match self.at(self.i) {
                    Some('}') => {
                        self.i += 1;
                        return Ok(());
                    }
                    Some(',') => {}
                    _ => return Err((self.i, "Expecting ',' delimiter")),
                }
                let comma = self.i;
                self.i += 1;
                self.ws();
                if self.at(self.i) == Some('}') {
                    return Err((comma, "Illegal trailing comma before end of object"));
                }
            }
        }
        fn array(&mut self) -> Result<(), Fail> {
            self.i += 1;
            self.ws();
            if self.at(self.i) == Some(']') {
                self.i += 1;
                return Ok(());
            }
            loop {
                self.value()?;
                self.ws();
                match self.at(self.i) {
                    Some(']') => {
                        self.i += 1;
                        return Ok(());
                    }
                    Some(',') => {}
                    _ => return Err((self.i, "Expecting ',' delimiter")),
                }
                let comma = self.i;
                self.i += 1;
                self.ws();
                if self.at(self.i) == Some(']') {
                    return Err((comma, "Illegal trailing comma before end of array"));
                }
            }
        }
    }
    let mut s = Scan { c: text.chars().collect(), i: 0 };
    s.ws();
    if let Err(e) = s.value() {
        return Some(e);
    }
    s.ws();
    (s.i != s.c.len()).then_some((s.i, "Extra data"))
}

/// FastAPI's 422 for a required body field that is missing.
pub fn missing_field(field: &str, body: &Value) -> ApiError {
    ApiError::invalid(vec![problem("missing", json!(["body", field]), "Field required", body.clone())])
}

/// A plain `{"detail": msg}` error.
pub fn err(code: StatusCode, msg: impl Into<String>) -> ApiError {
    ApiError::new(code, msg)
}

/// Python's `str(value)` for JSON values: text as is, `True`/`False`, `None`, and Python's number formatting
/// (a float always shows a decimal point: 5.0).
pub fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Null => "None".into(),
        Value::Number(n) => py_number(n),
        other => py_repr(other),
    }
}

/// Python's `repr()` of a JSON value: `['a', 1, None]`, `{'k': True}`; text quoted the way Python quotes it.
pub fn py_repr(v: &Value) -> String {
    match v {
        Value::String(s) => py_repr_str(s),
        Value::Array(items) => format!("[{}]", items.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(m) => format!("{{{}}}", m.iter().map(|(k, x)| format!("{}: {}", py_repr_str(k), py_repr(x))).collect::<Vec<_>>().join(", ")),
        other => py_str(other),
    }
}

fn py_number(n: &serde_json::Number) -> String {
    if n.is_f64() { py_float_str(n.as_f64().unwrap_or(0.0)) } else { n.to_string() }
}

/// Python's name for the type of a JSON value (for its error messages).
pub fn py_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Python's `float(v)`, with Python's error text for what it refuses.
pub fn py_to_float(v: &Value) -> Result<f64, String> {
    match v {
        Value::String(s) => py_float(v).ok_or_else(|| format!("could not convert string to float: {}", py_repr_str(s))),
        Value::Number(_) | Value::Bool(_) => py_float(v).ok_or_else(|| "could not convert to float".into()),
        other => Err(format!("float() argument must be a string or a real number, not '{}'", py_type_name(other))),
    }
}

/// Python's `int(v)`: whole numbers and booleans as they are, floats cut toward zero, text only when it is a whole
/// number (`int("1.5")` fails), with Python's error texts.
pub fn py_to_int(v: &Value) -> Result<i64, String> {
    match v {
        Value::Bool(b) => Ok(i64::from(*b)),
        Value::Number(n) => match n.as_i64() {
            Some(i) => Ok(i),
            None => {
                let f = n.as_f64().unwrap_or(0.0);
                if f.is_nan() {
                    Err("cannot convert float NaN to integer".into())
                } else if f.is_infinite() {
                    Err("cannot convert float infinity to integer".into())
                } else {
                    Ok(f.trunc() as i64)
                }
            }
        },
        Value::String(s) => {
            let t = s.trim();
            let digits = t.strip_prefix(['+', '-']).unwrap_or(t);
            let ok = !digits.is_empty() && !digits.starts_with('_') && !digits.ends_with('_') && !digits.contains("__") && digits.chars().all(|c| c.is_ascii_digit() || c == '_');
            ok.then(|| t.replace('_', "").parse::<i64>().ok()).flatten().ok_or_else(|| format!("invalid literal for int() with base 10: {}", py_repr_str(s)))
        }
        other => Err(format!("int() argument must be a string, a bytes-like object or a real number, not '{}'", py_type_name(other))),
    }
}

/// Python's `repr(str)`: single quotes unless the text holds a `'` and no `"`, with backslash escapes.
pub fn py_repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python's `repr(list_of_str)`, as it shows inside "Command '[...]' returned non-zero exit status 1."
pub fn py_repr_list(items: &[String]) -> String {
    format!("[{}]", items.iter().map(|s| py_repr_str(s)).collect::<Vec<_>>().join(", "))
}

/// Python's `format(x, "g")`: six significant digits, trailing zeros dropped, the exponent form below 1e-4 and from
/// 1e6 up (`3.0` -> "3", `0.00001` -> "1e-05", `1234567.0` -> "1.23457e+06").
pub fn py_format_g(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.into();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0" } else { "0" }.into();
    }
    let sci = format!("{x:.5e}");
    let (mantissa, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let trim = |s: &str| -> String {
        if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_owned() } else { s.to_owned() }
    };
    if (-4..6).contains(&exp) {
        trim(&format!("{x:.*}", (5 - exp).max(0) as usize))
    } else {
        format!("{}e{}{:02}", trim(mantissa), if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

/// Python's `max(a, b)`: `b` only when it is strictly larger, so NaN and -0.0 come out as they did in Python.
pub fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Python's `min(a, b)`: `b` only when it is strictly smaller.
pub fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// Python's `max(lo, min(hi, x))`, the clamp the studio's Python used everywhere (NaN gives `hi`).
pub fn py_clamp(x: f64, lo: f64, hi: f64) -> f64 {
    py_max(lo, py_min(hi, x))
}

/// Python's `str(float)` / `repr(float)`: the shortest digits that read back the same, with `.0` on whole numbers and
/// the exponent form (`1e-05`, `1.5e+16`) below 1e-4 and from 1e16 up.
pub fn py_float_str(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf" } else { "-inf" }.into();
    }
    let a = f.abs();
    if a == 0.0 || (1e-4..1e16).contains(&a) {
        let s = f.to_string();
        return if s.contains('.') { s } else { format!("{s}.0") };
    }
    let e = format!("{f:e}");
    let (mantissa, exp) = e.split_once('e').unwrap_or((&e, "0"));
    let (sign, digits) = exp.strip_prefix('-').map_or(("+", exp), |d| ("-", d));
    format!("{mantissa}e{sign}{digits:0>2}")
}

/// Python's `float(value)` for JSON values (numbers, booleans, numeric text); None when Python would raise.
pub fn py_float(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        Value::String(s) => {
            let t = s.trim().replace('_', "");
            match t.to_ascii_lowercase().as_str() {
                "inf" | "+inf" | "infinity" | "+infinity" => Some(f64::INFINITY),
                "-inf" | "-infinity" => Some(f64::NEG_INFINITY),
                "nan" | "+nan" | "-nan" => Some(f64::NAN),
                _ => t.parse().ok(),
            }
        }
        _ => None,
    }
}

/// Python's `round(x, digits)`: the decimal nearest to the exact binary value, ties to even, read back as a float
/// (Rust's `{:.N}` formatting rounds the same way, so this agrees with Python to the last bit).
pub fn py_round(x: f64, digits: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.digits$}").parse().unwrap_or(x)
}

/// Python's `round(x)` to a whole number (ties to even), as an integer.
pub fn py_round_int(x: f64) -> i64 {
    format!("{x:.0}").parse::<f64>().unwrap_or(x) as i64
}

/// Python's float `divmod(a, b)` (CPython's float_divmod), so `a // b` and `a % b` agree with Python to the last bit,
/// also where a plain `floor(a / b)` rounds the other way.
pub fn py_divmod(a: f64, b: f64) -> (f64, f64) {
    let mut m = a % b; // C fmod
    let mut div = (a - m) / b;
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) {
            m += b;
            div -= 1.0;
        }
    } else {
        m = 0.0_f64.copysign(b);
    }
    let floordiv = if div != 0.0 {
        let f = div.floor();
        if div - f > 0.5 { f + 1.0 } else { f }
    } else {
        0.0_f64.copysign(a / b)
    };
    (floordiv, m)
}

/// Python's built-in `sum()` of floats. Since Python 3.12 it adds with Neumaier compensation (CPython builtin_sum_impl),
/// so it can differ from plain left-to-right addition in the last bit; layout code that must match Python uses this.
pub fn py_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut total, mut c) = (0.0f64, 0.0f64);
    for x in values {
        let t = total + x;
        if total.abs() >= x.abs() {
            c += (total - t) + x;
        } else {
            c += (x - t) + total;
        }
        total = t;
    }
    if c != 0.0 && c.is_finite() { total + c } else { total }
}

/// Python's `bool(value)`.
pub fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_conversions() {
        assert_eq!(py_str(&json!(5)), "5");
        assert_eq!(py_str(&json!(5.0)), "5.0");
        assert_eq!(py_str(&json!(true)), "True");
        for (x, want) in [(3.0, "3"), (1.5, "1.5"), (0.00001, "1e-05"), (1234567.0, "1.23457e+06"), (10.0, "10"), (0.1234567, "0.123457"), (999999.5, "1e+06")] {
            assert_eq!(py_format_g(x), want, "{x}");
        }
        // Python: json.loads on each of these, the JSONDecodeError's pos and msg.
        let cases: [(&str, (usize, &str)); 10] = [
            ("not json", (0, "Expecting value")),
            ("{\"a\": 1,}", (7, "Illegal trailing comma before end of object")),
            ("[1, 2", (5, "Expecting ',' delimiter")),
            ("{\"a\" 1}", (5, "Expecting ':' delimiter")),
            ("{a: 1}", (1, "Expecting property name enclosed in double quotes")),
            ("\"abc", (0, "Unterminated string starting at")),
            ("[1] x", (4, "Extra data")),
            ("01", (1, "Extra data")),
            ("\"a\\qb\"", (2, "Invalid \\escape")),
            ("{\"k\": tru}", (6, "Expecting value")),
        ];
        for (text, want) in cases {
            assert_eq!(py_json_error(text), Some(want), "{text}");
        }
        assert_eq!(py_json_error("{\"a\": [1, 2.5e3, null, \"x\\u00e9\"]}"), None);
        assert_eq!(String::from_utf8(pretty_ascii(&json!({"a": "سلام 😀"}))).unwrap(), "{\n  \"a\": \"\\u0633\\u0644\\u0627\\u0645 \\ud83d\\ude00\"\n}");
        assert_eq!(py_repr_str("a'b"), "\"a'b\"");
        assert_eq!(py_str(&json!(["a", 1, null, {"k": true, "f": 2.0}])), "['a', 1, None, {'k': True, 'f': 2.0}]");
        assert_eq!(py_repr_str("a'b\"c\\"), "'a\\'b\"c\\\\'");
        assert_eq!(py_to_int(&json!("1_6")), Ok(16));
        assert_eq!(py_to_int(&json!(" 1.5")), Err("invalid literal for int() with base 10: ' 1.5'".into()));
        assert_eq!(py_to_int(&json!(-2.7)), Ok(-2));
        assert_eq!(py_to_float(&json!(null)), Err("float() argument must be a string or a real number, not 'NoneType'".into()));
        // Python: str(1e-05), str(1.5e16), str(0.0001), str(-0.0), str(123456789.25)
        let reprs = [(1e-5, "1e-05"), (1.5e16, "1.5e+16"), (0.0001, "0.0001"), (-0.0, "-0.0"), (123456789.25, "123456789.25"), (2.5e-7, "2.5e-07")];
        for (f, want) in reprs {
            assert_eq!(py_float_str(f), want);
        }
        assert_eq!(py_float(&json!(" 1_000.5 ")), Some(1000.5));
        assert_eq!(py_float(&json!("abc")), None);
        assert_eq!(py_float(&json!(false)), Some(0.0));
        assert!(!py_truthy(&json!("")) && py_truthy(&json!([0])) && !py_truthy(&json!(0.0)));
        assert_eq!(random_id(10).len(), 10);
        // Python: round(0.0625, 3) == 0.062, round(2.675, 2) == 2.67, round(1.0005, 3) == 1.0
        assert_eq!(py_round(0.0625, 3), 0.062);
        assert_eq!(py_round(2.675, 2), 2.67);
        assert_eq!(py_round(1.0005, 3), 1.0);
        assert_eq!((py_round_int(0.5), py_round_int(1.5), py_round_int(2.5), py_round_int(-0.5)), (0, 2, 2, 0));
        // Python: divmod(7.5, 2) == (3.0, 1.5); divmod(-7.5, 2) == (-4.0, 0.5); divmod(3599.999, 60) == (59.0, 59.998999999999796)
        assert_eq!(py_divmod(7.5, 2.0), (3.0, 1.5));
        // Python 3.14: sum([0.1] * 10) == 1.0 (plain addition gives 0.9999999999999999); sum([1e100, 1.0, -1e100, 1.0]) == 2.0
        assert_eq!(py_sum([0.1; 10]), 1.0);
        assert_eq!(py_sum([1e100, 1.0, -1e100, 1.0]), 2.0);
        assert_eq!(py_divmod(-7.5, 2.0), (-4.0, 0.5));
        assert_eq!(py_divmod(3599.999, 60.0), (59.0, 59.998999999999796));
    }
}
