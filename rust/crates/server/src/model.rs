//! Request bodies checked and converted the way FastAPI/pydantic did, so a ported route accepts exactly what the Python
//! route accepted, turns it into the same values, and refuses the rest with the same 422 answer.
//!
//! Pydantic's lax rules (checked against pydantic 2 in the studio's Python): a float field takes numbers, booleans and
//! numeric text ("1.5", " 2 ", "1_0", "nan"); an int field takes whole numbers, whole floats (90.0) and numeric text
//! ("9.0"), but not 90.5; a bool field takes true/false, 0/1 and the words yes/no, on/off, t/f, y/n; a str field takes text
//! only; `null` is refused unless the field is optional. Every problem is reported, each with its place (`loc`).
//!
//! ```text
//! let v = model::check(&body, &[f("trim_start", Kind::Float, json!(0.0)), f("video_path", Kind::Str, REQUIRED)])?;
//! ```

use serde_json::{Map, Value, json};

use crate::media::{ApiError, problem};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Float,
    Int,
    Bool,
    Str,
    OptStr,
    OptFloat,
    /// Optional[Dict[str, float]]
    OptDictFloat,
    /// Optional[Dict[str, Any]]
    OptDictAny,
    /// List[Dict[str, Any]]
    ListDictAny,
    /// List[Dict[str, float]]
    ListDictFloat,
    /// List[List[float]]
    ListListFloat,
    /// Dict[str, Any] (required)
    DictAny,
    /// List[Dict[str, Any]] that is required
    ListDictAnyRequired,
    /// Optional[int]
    OptInt,
    /// Optional[bool]
    OptBool,
    /// Optional[Dict[str, str]]
    OptDictStr,
    /// List[str]
    ListStr,
}

/// A field: name, kind, default (`Value::Null` with `required: true` means it must be given).
pub struct Field {
    pub name: &'static str,
    pub kind: Kind,
    pub default: Value,
    pub required: bool,
}

pub fn f(name: &'static str, kind: Kind, default: Value) -> Field {
    Field { name, kind, default, required: false }
}

pub fn req(name: &'static str, kind: Kind) -> Field {
    Field { name, kind, default: Value::Null, required: true }
}

/// Python float() of text as pydantic reads it (spaces trimmed, `_` between digits, nan/inf words).
fn text_float(s: &str) -> Option<f64> {
    let t = s.trim();
    let lower = t.to_ascii_lowercase();
    match lower.as_str() {
        "nan" | "+nan" | "-nan" => return Some(f64::NAN),
        "inf" | "+inf" | "infinity" | "+infinity" => return Some(f64::INFINITY),
        "-inf" | "-infinity" => return Some(f64::NEG_INFINITY),
        _ => {}
    }
    if t.starts_with('_') || t.ends_with('_') || t.contains("__") {
        return None;
    }
    t.replace('_', "").parse().ok()
}

fn as_float(v: &Value, loc: Value, problems: &mut Vec<Value>) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        Value::String(s) => text_float(s).or_else(|| {
            problems.push(problem("float_parsing", loc, "Input should be a valid number, unable to parse string as a number", v.clone()));
            None
        }),
        _ => {
            problems.push(problem("float_type", loc, "Input should be a valid number", v.clone()));
            None
        }
    }
}

fn as_int(v: &Value, loc: Value, problems: &mut Vec<Value>) -> Option<i64> {
    let whole = |x: f64, problems: &mut Vec<Value>| {
        if x.fract() == 0.0 && x.is_finite() {
            Some(x as i64)
        } else {
            problems.push(problem("int_from_float", loc.clone(), "Input should be a valid integer, got a number with a fractional part", v.clone()));
            None
        }
    };
    match v {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().and_then(|x| whole(x, problems))),
        Value::Bool(b) => Some(i64::from(*b)),
        Value::String(s) => match s.trim().parse::<i64>() {
            Ok(i) => Some(i),
            Err(_) => match text_float(s) {
                Some(x) if x.fract() == 0.0 && x.is_finite() => Some(x as i64),
                Some(_) => whole(0.5, problems),
                None => {
                    problems.push(problem("int_parsing", loc, "Input should be a valid integer, unable to parse string as an integer", v.clone()));
                    None
                }
            },
        },
        _ => {
            problems.push(problem("int_type", loc, "Input should be a valid integer", v.clone()));
            None
        }
    }
}

fn as_bool(v: &Value, loc: Value, problems: &mut Vec<Value>) -> Option<bool> {
    let parsed = match v {
        Value::Bool(b) => Some(*b),
        Value::Number(n) => n.as_f64().filter(|x| *x == 0.0 || *x == 1.0).map(|x| x == 1.0),
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "f" | "false" | "n" | "no" => Some(false),
            "1" | "on" | "t" | "true" | "y" | "yes" => Some(true),
            _ => None,
        },
        Value::Null => {
            problems.push(problem("bool_type", loc, "Input should be a valid boolean", v.clone()));
            return None;
        }
        _ => None,
    };
    if parsed.is_none() {
        problems.push(problem("bool_parsing", loc, "Input should be a valid boolean, unable to interpret input", v.clone()));
    }
    parsed
}

fn dict_float(v: &Value, loc: &[Value], problems: &mut Vec<Value>) -> Option<Value> {
    let Some(m) = v.as_object() else {
        problems.push(problem("dict_type", Value::Array(loc.to_vec()), "Input should be a valid dictionary", v.clone()));
        return None;
    };
    let mut out = Map::new();
    let mut ok = true;
    for (k, x) in m {
        let mut l = loc.to_vec();
        l.push(json!(k));
        match as_float(x, Value::Array(l), problems) {
            Some(n) => {
                out.insert(k.clone(), json!(n));
            }
            None => ok = false,
        }
    }
    ok.then_some(Value::Object(out))
}

fn list(v: &Value, loc: &[Value], problems: &mut Vec<Value>) -> Option<Vec<Value>> {
    match v.as_array() {
        Some(a) => Some(a.clone()),
        None => {
            problems.push(problem("list_type", Value::Array(loc.to_vec()), "Input should be a valid list", v.clone()));
            None
        }
    }
}

fn one(kind: Kind, v: &Value, loc: Vec<Value>, problems: &mut Vec<Value>) -> Option<Value> {
    let l = Value::Array(loc.clone());
    match kind {
        Kind::Float => as_float(v, l, problems).map(|x| json!(x)),
        Kind::OptFloat => {
            if v.is_null() {
                Some(Value::Null)
            } else {
                as_float(v, l, problems).map(|x| json!(x))
            }
        }
        Kind::Int => as_int(v, l, problems).map(|x| json!(x)),
        Kind::OptInt => {
            if v.is_null() {
                Some(Value::Null)
            } else {
                as_int(v, l, problems).map(|x| json!(x))
            }
        }
        Kind::OptBool => {
            if v.is_null() {
                Some(Value::Null)
            } else {
                as_bool(v, l, problems).map(|x| json!(x))
            }
        }
        Kind::OptDictStr => match v {
            Value::Null => Some(Value::Null),
            Value::Object(m) => {
                let mut ok = true;
                for (k, x) in m {
                    if !x.is_string() {
                        let mut lk = loc.clone();
                        lk.push(json!(k));
                        problems.push(problem("string_type", Value::Array(lk), "Input should be a valid string", x.clone()));
                        ok = false;
                    }
                }
                ok.then(|| v.clone())
            }
            _ => {
                problems.push(problem("dict_type", l, "Input should be a valid dictionary", v.clone()));
                None
            }
        },
        Kind::ListStr => {
            let items = list(v, &loc, problems)?;
            let mut ok = true;
            for (i, x) in items.iter().enumerate() {
                if !x.is_string() {
                    let mut li = loc.clone();
                    li.push(json!(i));
                    problems.push(problem("string_type", Value::Array(li), "Input should be a valid string", x.clone()));
                    ok = false;
                }
            }
            ok.then_some(Value::Array(items))
        }
        Kind::Bool => as_bool(v, l, problems).map(|x| json!(x)),
        Kind::Str | Kind::OptStr => match v {
            Value::String(_) => Some(v.clone()),
            Value::Null if kind == Kind::OptStr => Some(Value::Null),
            _ => {
                problems.push(problem("string_type", l, "Input should be a valid string", v.clone()));
                None
            }
        },
        Kind::OptDictFloat => {
            if v.is_null() {
                Some(Value::Null)
            } else {
                dict_float(v, &loc, problems)
            }
        }
        Kind::OptDictAny | Kind::DictAny => match v {
            Value::Object(_) => Some(v.clone()),
            Value::Null if kind == Kind::OptDictAny => Some(Value::Null),
            _ => {
                problems.push(problem("dict_type", l, "Input should be a valid dictionary", v.clone()));
                None
            }
        },
        Kind::ListDictAny | Kind::ListDictAnyRequired => {
            let items = list(v, &loc, problems)?;
            let mut ok = true;
            for (i, x) in items.iter().enumerate() {
                if !x.is_object() {
                    let mut li = loc.clone();
                    li.push(json!(i));
                    problems.push(problem("dict_type", Value::Array(li), "Input should be a valid dictionary", x.clone()));
                    ok = false;
                }
            }
            ok.then_some(Value::Array(items))
        }
        Kind::ListDictFloat => {
            let items = list(v, &loc, problems)?;
            let mut out = Vec::new();
            for (i, x) in items.iter().enumerate() {
                let mut li = loc.clone();
                li.push(json!(i));
                out.push(dict_float(x, &li, problems)?);
            }
            Some(Value::Array(out))
        }
        Kind::ListListFloat => {
            let items = list(v, &loc, problems)?;
            let mut out = Vec::new();
            let mut ok = true;
            for (i, x) in items.iter().enumerate() {
                let mut li = loc.clone();
                li.push(json!(i));
                match list(x, &li, problems) {
                    Some(inner) => {
                        let mut row = Vec::new();
                        for (j, y) in inner.iter().enumerate() {
                            let mut lj = li.clone();
                            lj.push(json!(j));
                            match as_float(y, Value::Array(lj), problems) {
                                Some(n) => row.push(json!(n)),
                                None => ok = false,
                            }
                        }
                        out.push(Value::Array(row));
                    }
                    None => ok = false,
                }
            }
            ok.then_some(Value::Array(out))
        }
    }
}

/// Validates `body` (the parsed JSON) against `fields`: the converted values (defaults filled in, in field order), or
/// FastAPI's 422 with every problem.
pub fn check(body: &Value, fields: &[Field]) -> Result<Map<String, Value>, ApiError> {
    let Some(obj) = body.as_object() else {
        return Err(ApiError::invalid(vec![problem("model_attributes_type", json!(["body"]), "Input should be a valid dictionary or object to extract fields from", body.clone())]));
    };
    let mut problems = Vec::new();
    let mut out = Map::new();
    for fd in fields {
        match obj.get(fd.name) {
            None if fd.required => problems.push(problem("missing", json!(["body", fd.name]), "Field required", body.clone())),
            None => {
                out.insert(fd.name.into(), fd.default.clone());
            }
            Some(v) => {
                if let Some(x) = one(fd.kind, v, vec![json!("body"), json!(fd.name)], &mut problems) {
                    out.insert(fd.name.into(), x);
                }
            }
        }
    }
    if problems.is_empty() { Ok(out) } else { Err(ApiError::invalid(problems)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coercion_matches_pydantic() {
        let fields = [f("f", Kind::Float, json!(0.0)), f("i", Kind::Int, json!(0)), f("b", Kind::Bool, json!(false)), f("l", Kind::ListListFloat, json!([]))];
        let ok = check(&json!({"f": " 1_0 ", "i": "9.0", "b": "yes", "l": [[1, "2"]]}), &fields).unwrap();
        assert_eq!(Value::Object(ok), json!({"f": 10.0, "i": 9, "b": true, "l": [[1.0, 2.0]]}));
        let bad = check(&json!({"f": null, "i": 90.5, "b": 2, "l": [1]}), &fields).unwrap_err();
        let kinds: Vec<&str> = bad.1.as_array().unwrap().iter().map(|p| p["type"].as_str().unwrap()).collect();
        assert_eq!(kinds, ["float_type", "int_from_float", "bool_parsing", "list_type"]);
        assert!(check(&json!({}), &[req("video_path", Kind::Str)]).is_err());
    }
}
