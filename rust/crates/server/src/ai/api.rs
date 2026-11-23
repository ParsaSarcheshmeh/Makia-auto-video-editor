//! HTTP routes of the AI hub that are served here (ports of their counterparts in `backend/ai/api.py`).
//!
//! Who may do what: the owner (this laptop) everything; family on the Wi-Fi may read the overview and the lists (never
//! a key) but not change providers, routes, downloads or preferences (403 "Only the laptop owner can change this").
//!
//! * overview: `GET /api/ai/overview`
//! * providers: `POST /api/ai/providers`, `PUT|DELETE /api/ai/providers/{id}`, `POST /api/ai/providers/test`
//! * routes and preferences: `PUT /api/ai/routes/{task}`, `PUT /api/ai/prefs`
//! * local models: `GET /api/ai/models`, `POST /api/ai/models/{id}/install|cancel`, `DELETE /api/ai/models/{id}`,
//!   `GET /api/ai/hf/installed`, `DELETE /api/ai/hf/install?repo=`, `GET /api/ai/hf/sections`
//! * first-time setup: `GET /api/setup/plan`, `POST /api/setup/install|stop`
//! * fixed lists: `GET /api/ai/languages`, `/api/ai/ideas/platforms`, `/api/ai/music/moods`

use std::collections::HashMap;
use std::sync::Arc;

use axum::Json;
use axum::extract::{Path, Query, Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};

use super::{catalog, clients, discover, download, engines, install, placement, router, setup, store, tables};
use crate::AppState;
use crate::media::{ApiError, is_guest};
use crate::model::{Field, Kind, f};
use crate::util::{err, py_str, py_to_float, py_truthy};

type Res = Result<Response, ApiError>;

fn owner_only(guest: bool) -> Result<(), ApiError> {
    if guest { Err(err(StatusCode::FORBIDDEN, "Only the laptop owner can change this")) } else { Ok(()) }
}

async fn body(request: Request, fields: &[Field]) -> Result<Map<String, Value>, ApiError> {
    let bytes = axum::body::to_bytes(request.into_body(), 4 * 1024 * 1024).await.map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
    crate::model::check(&crate::util::body_json(&bytes)?, fields)
}

/// Runs file-system heavy work (catalog scans, engine probes) off the async threads.
async fn blocking<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    tokio::task::spawn_blocking(work).await.expect("catalog work does not panic")
}

fn reply(v: Value) -> Res {
    Ok(Json(v).into_response())
}

fn done(r: Res) -> Response {
    r.unwrap_or_else(IntoResponse::into_response)
}

// ── overview ─────────────────────────────────────────────────────────────────────────────────────────────────────

pub async fn overview(State(st): State<Arc<AppState>>, request: Request) -> Response {
    let owner = !is_guest(&request);
    let cfg = st.cfg.clone();
    let runtime = engines::runtime_status();
    let port = st.cfg.listen.port();
    let built = blocking(move || {
        let routes = store::get_routes(&cfg);
        let providers = store::list_providers(&cfg);
        let status = catalog::status(&cfg);
        let models = status["models"].as_array().cloned().unwrap_or_default();
        let installed: Vec<String> = models.iter().filter(|m| m["installed"] == json!(true)).map(|m| py_str(&m["id"])).collect();
        let mut tasks = Vec::new();
        for (tid, info) in tables()["task_info"].as_object().into_iter().flatten() {
            let mut t = json!({"id": tid});
            if let (Some(o), Some(i)) = (t.as_object_mut(), info.as_object()) {
                o.extend(i.clone());
                o.insert("route".into(), routes.get(tid).cloned().unwrap_or(json!({})));
                o.insert("current".into(), router::describe(&cfg, tid, None));
                o.insert("providers".into(), json!(providers.iter().filter(|p| catalog::has(&p["tasks"], tid)).map(|p| p["id"].clone()).collect::<Vec<_>>()));
                o.insert(
                    "local".into(),
                    json!(models.iter().filter(|m| catalog::has(&m["tasks"], tid) && installed.contains(&py_str(&m["id"]))).map(|m| m["id"].clone()).collect::<Vec<_>>()),
                );
                o.insert("candidates".into(), json!(models.iter().filter(|m| catalog::has(&m["tasks"], tid)).map(|m| m["id"].clone()).collect::<Vec<_>>()));
            }
            tasks.push(t);
        }
        let prefs = store::get_prefs(&cfg);
        (status, providers, tasks, prefs)
    })
    .await;
    let (mut status, providers, tasks, prefs) = built;
    if !owner {
        status["models"].as_array_mut().into_iter().flatten().for_each(hide_folder);
    }
    let runtime = runtime.await;
    let serve_on = prefs.get("serve_enabled").is_some_and(py_truthy);
    let urls: Vec<String> = if serve_on && owner { crate::sharing::lan_addresses().into_iter().map(|ip| format!("http://{ip}:{port}/ai/v1")).collect() } else { Vec::new() };
    Json(json!({
        "machine": status["machine"], "models": status["models"], "providers": providers, "tasks": tasks,
        "runtime": runtime["runtime"], "downloads": download::active(), "improve": runtime["improve"],
        "prefs": {
            "keep_alive_min": prefs.get("keep_alive_min").cloned().unwrap_or(json!(5)), "serve_enabled": serve_on,
            "serve_key": if owner { prefs.get("serve_key").cloned().unwrap_or(json!("")) } else { json!("") }, "serve_urls": urls,
        },
        "is_owner": owner,
    }))
    .into_response()
}

// ── providers ────────────────────────────────────────────────────────────────────────────────────────────────────

fn provider_fields() -> Vec<Field> {
    vec![
        f("name", Kind::OptStr, Value::Null),
        f("protocol", Kind::OptStr, Value::Null),
        f("base_url", Kind::OptStr, Value::Null),
        f("api_key", Kind::OptStr, Value::Null),
        f("headers", Kind::OptDictStr, Value::Null),
        f("verify_tls", Kind::OptBool, Value::Null),
        f("timeout", Kind::OptFloat, Value::Null),
        f("enabled", Kind::OptBool, Value::Null),
        f("notes", Kind::OptStr, Value::Null),
    ]
}

/// `body.model_dump(exclude_none=True)`.
fn without_none(v: Map<String, Value>) -> Map<String, Value> {
    v.into_iter().filter(|(_, x)| !x.is_null()).collect()
}

/// A provider form, checked like ProviderBody. A timeout given as "nan" or "inf" became NaN / infinity in Python and
/// was then clamped (5 s / 30 min); JSON cannot hold those, so the text is kept for `store` to read the same way.
async fn provider_body(request: Request) -> Result<Map<String, Value>, ApiError> {
    let bytes = axum::body::to_bytes(request.into_body(), 4 * 1024 * 1024).await.map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
    let raw = crate::util::body_json(&bytes)?;
    let mut checked = crate::model::check(&raw, &provider_fields())?;
    if checked.get("timeout").is_some_and(Value::is_null)
        && let Some(given) = raw.get("timeout").filter(|t| t.is_string())
        && py_to_float(given).is_ok_and(|t| !t.is_finite())
    {
        checked.insert("timeout".into(), given.clone());
    }
    Ok(without_none(checked))
}

fn provider_error(e: store::ProviderError) -> ApiError {
    err(StatusCode::BAD_REQUEST, e.0)
}

pub async fn provider_add(State(st): State<Arc<AppState>>, request: Request) -> Response {
    let guest = is_guest(&request);
    done(async {
        let data = provider_body(request).await?;
        owner_only(guest)?;
        let cfg = st.cfg.clone();
        reply(blocking(move || store::add_provider(&cfg, &data)).await.map_err(provider_error)?)
    }
    .await)
}

pub async fn provider_update(State(st): State<Arc<AppState>>, Path(id): Path<String>, request: Request) -> Response {
    let guest = is_guest(&request);
    done(async {
        let data = provider_body(request).await?;
        owner_only(guest)?;
        let cfg = st.cfg.clone();
        reply(blocking(move || store::update_provider(&cfg, &id, &data)).await.map_err(provider_error)?)
    }
    .await)
}

pub async fn provider_delete(State(st): State<Arc<AppState>>, Path(id): Path<String>, request: Request) -> Response {
    let guest = is_guest(&request);
    done(async {
        owner_only(guest)?;
        let cfg = st.cfg.clone();
        blocking(move || store::delete_provider(&cfg, &id)).await.map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        reply(json!({"ok": true}))
    }
    .await)
}

/// Checks an address (and key) works, before or after saving: the saved provider, overridden by unsaved form values.
pub async fn provider_test(State(st): State<Arc<AppState>>, Query(q): Query<HashMap<String, String>>, request: Request) -> Response {
    let guest = is_guest(&request);
    done(async {
        let form = provider_body(request).await?;
        owner_only(guest)?;
        let id = q.get("provider_id").cloned().unwrap_or_default();
        let mut merged = if id.is_empty() { Map::new() } else { store::get_provider(&st.cfg, &id).unwrap_or_default() };
        merged.extend(form);
        let protocol = merged.get("protocol").map(py_str).unwrap_or_else(|| "openai".into());
        let base_url = match store::normalize_url(&merged.get("base_url").map(py_str).unwrap_or_default(), &protocol) {
            Ok(u) => u,
            Err(e) => return reply(json!({"ok": false, "ms": 0, "models": [], "message": e.0})),
        };
        let headers = merged.get("headers").and_then(Value::as_object).map(|h| h.iter().map(|(k, v)| (k.clone(), py_str(v))).collect()).unwrap_or_default();
        let timeout = merged.get("timeout").map_or(Ok(30.0), py_to_float).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e))?;
        let conn = clients::Conn {
            base_url,
            api_key: merged.get("api_key").map(py_str).unwrap_or_default(),
            headers,
            verify_tls: merged.get("verify_tls").is_none_or(py_truthy),
            timeout,
            protocol,
            label: merged.get("name").map(py_str).unwrap_or_default(),
        };
        reply(clients::probe(&conn).await)
    }
    .await)
}

pub async fn route_set(State(st): State<Arc<AppState>>, Path(task): Path<String>, request: Request) -> Response {
    let guest = is_guest(&request);
    done(async {
        let fields = [
            f("source", Kind::Str, json!("auto")),
            f("provider_id", Kind::Str, json!("")),
            f("model", Kind::Str, json!("")),
            f("local_model", Kind::Str, json!("")),
            f("fallback", Kind::Str, json!("")),
        ];
        let route = body(request, &fields).await?;
        owner_only(guest)?;
        let cfg = st.cfg.clone();
        reply(blocking(move || store::set_route(&cfg, &task, &route)).await.map_err(provider_error)?)
    }
    .await)
}

pub async fn prefs_set(State(st): State<Arc<AppState>>, request: Request) -> Response {
    let guest = is_guest(&request);
    done(async {
        let fields = [
            f("keep_alive_min", Kind::OptInt, Value::Null),
            f("serve_enabled", Kind::OptBool, Value::Null),
            f("rotate_serve_key", Kind::OptBool, Value::Null),
            f("model_folders", Kind::ListStr, Value::Null),
        ];
        let changes = without_none(body(request, &fields).await?);
        owner_only(guest)?;
        let cfg = st.cfg.clone();
        let prefs = blocking(move || store::set_prefs(&cfg, &changes)).await.map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        reply(json!({"keep_alive_min": prefs["keep_alive_min"], "serve_enabled": prefs["serve_enabled"]}))
    }
    .await)
}

// ── local models ─────────────────────────────────────────────────────────────────────────────────────────────────

pub async fn models_status(State(st): State<Arc<AppState>>, request: Request) -> Response {
    let guest = is_guest(&request);
    let cfg = st.cfg.clone();
    let mut status = blocking(move || catalog::status(&cfg)).await;
    if guest {
        status["models"].as_array_mut().into_iter().flatten().for_each(hide_folder);
    }
    Json(status).into_response()
}

pub async fn model_install(State(st): State<Arc<AppState>>, Path(id): Path<String>, request: Request) -> Response {
    let guest = is_guest(&request);
    done(async {
        owner_only(guest)?;
        let cfg = st.cfg.clone();
        let handle = tokio::runtime::Handle::current();
        let out = blocking(move || {
            let _rt = handle.enter();
            catalog::install(&cfg, &id)
        })
        .await;
        match out {
            Ok(v) => reply(v),
            Err(catalog::InstallError::Unknown) => Err(err(StatusCode::NOT_FOUND, "Unknown model")),
            Err(catalog::InstallError::Needs(text)) => Err(err(StatusCode::BAD_REQUEST, text)),
        }
    }
    .await)
}

pub async fn model_cancel(Path(id): Path<String>, request: Request) -> Response {
    let guest = is_guest(&request);
    done(async {
        owner_only(guest)?;
        download::cancel(&id);
        reply(json!({"ok": true}))
    }
    .await)
}

pub async fn model_remove(State(st): State<Arc<AppState>>, Path(id): Path<String>, request: Request) -> Response {
    let guest = is_guest(&request);
    done(async {
        owner_only(guest)?;
        let cfg = st.cfg.clone();
        match blocking(move || catalog::remove(&cfg, &id)).await {
            Ok(freed) => reply(json!({"freed_bytes": freed})),
            Err(_) => Err(err(StatusCode::NOT_FOUND, "Unknown model")),
        }
    }
    .await)
}

pub async fn hf_installed(State(st): State<Arc<AppState>>) -> Response {
    let cfg = st.cfg.clone();
    Json(json!({"models": blocking(move || install::entries(&cfg)).await})).into_response()
}

pub async fn hf_uninstall(State(st): State<Arc<AppState>>, Query(q): Query<HashMap<String, String>>, request: Request) -> Response {
    let guest = is_guest(&request);
    done(async {
        let Some(repo) = q.get("repo").cloned() else { return Err(crate::media::query_missing("repo")) };
        owner_only(guest)?;
        let cfg = st.cfg.clone();
        let id = if repo.starts_with("hf:") { repo.clone() } else { format!("hf:{repo}") };
        match blocking(move || install::remove(&cfg, &repo)).await {
            Ok(freed) => reply(json!({"id": id, "freed_bytes": freed})),
            Err(install::NotInstalled) => Err(err(StatusCode::NOT_FOUND, "That model is not installed")),
        }
    }
    .await)
}

pub async fn hf_sections() -> Json<Value> {
    Json(json!({"sections": tables()["hf_sections"]}))
}

// ── first-time setup ─────────────────────────────────────────────────────────────────────────────────────────────

pub async fn setup_plan(State(st): State<Arc<AppState>>, Query(q): Query<HashMap<String, String>>) -> Response {
    let language: String = q.get("language").map_or("en", String::as_str).chars().filter(|c| c.is_alphanumeric() || *c == '-').take(8).collect();
    let cfg = st.cfg.clone();
    Json(blocking(move || setup::plan(&cfg, &language)).await).into_response()
}

pub async fn setup_install(State(st): State<Arc<AppState>>, request: Request) -> Response {
    let guest = is_guest(&request);
    done(async {
        let v = body(request, &[f("ids", Kind::ListStr, json!([]))]).await?;
        owner_only(guest)?;
        let ids: Vec<String> = v["ids"].as_array().into_iter().flatten().take(40).map(|i| py_str(i).chars().take(120).collect()).collect();
        let cfg = st.cfg.clone();
        let handle = tokio::runtime::Handle::current();
        reply(blocking(move || {
            let _rt = handle.enter();
            setup::install(&cfg, &ids)
        })
        .await)
    }
    .await)
}

pub async fn setup_stop(request: Request) -> Response {
    let guest = is_guest(&request);
    done(async {
        owner_only(guest)?;
        setup::stop();
        reply(json!({"ok": true}))
    }
    .await)
}

// ── fixed lists ──────────────────────────────────────────────────────────────────────────────────────────────────

pub async fn languages() -> Json<Value> {
    Json(tables()["languages"].clone())
}

pub async fn platforms() -> Json<Value> {
    Json(tables()["platforms"].clone())
}

pub async fn music_moods() -> Json<Value> {
    Json(tables()["music_moods"].clone())
}

// ── the Hugging Face browser ─────────────────────────────────────────────────────────────────────────────────────

pub async fn hf_search(request: Request) -> Response {
    done(async {
        let fields = [
            f("query", Kind::Str, json!("")),
            f("section", Kind::Str, json!("")),
            f("author", Kind::Str, json!("")),
            f("gguf_only", Kind::Bool, json!(false)),
            f("limit", Kind::Int, json!(25)),
        ];
        let v = body(request, &fields).await?;
        let text = |k: &str| py_str(&v[k]);
        let limit = v["limit"].as_i64().unwrap_or(25).clamp(1, 60);
        reply(super::hf::search(&text("query"), limit, &text("section"), &text("author"), v["gguf_only"] == json!(true), "downloads").await)
    }
    .await)
}

fn disk_free(st: &AppState) -> f64 {
    super::machine::profile(Some(&catalog::models_dir(&st.cfg))).get("disk_free_gb").and_then(Value::as_f64).unwrap_or(0.0)
}

pub async fn hf_model(State(st): State<Arc<AppState>>, Query(q): Query<HashMap<String, String>>) -> Response {
    done(async {
        let Some(repo) = q.get("repo") else { return Err(crate::media::query_missing("repo")) };
        let info = super::hf::model_info(repo, disk_free(&st), 0.0).await;
        if info["ok"] != json!(true) {
            return Err(err(StatusCode::NOT_FOUND, info.get("error").map_or_else(|| "Not found".into(), py_str)));
        }
        reply(info)
    }
    .await)
}

pub async fn hf_ladder() -> Json<Value> {
    let ladders = super::hf::refresh_ladders(None).await;
    let families: Vec<Value> = super::hf::families().iter().map(|f| json!({"key": f.key, "note": f.note, "sizes": f.sizes})).collect();
    Json(json!({"ladders": ladders, "families": families}))
}

pub async fn hf_siblings(Query(q): Query<HashMap<String, String>>) -> Response {
    done(async {
        let Some(repo) = q.get("repo") else { return Err(crate::media::query_missing("repo")) };
        reply(super::hf::siblings(repo).await)
    }
    .await)
}

pub async fn hf_upgrades(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({"upgrades": install::upgrades(&st.cfg).await}))
}

pub async fn hf_install(State(st): State<Arc<AppState>>, request: Request) -> Response {
    let guest = is_guest(&request);
    done(async {
        let fields = [
            crate::model::req("repo", Kind::Str),
            f("choice", Kind::Str, json!("")),
            f("files", Kind::ListStr, json!([])),
            f("section", Kind::Str, json!("")),
            f("context", Kind::Int, json!(0)),
            f("thinking", Kind::OptBool, Value::Null),
        ];
        let v = body(request, &fields).await?;
        owner_only(guest)?;
        let choice = match py_str(&v["choice"]) {
            c if !c.is_empty() => c,
            _ => v["files"].as_array().and_then(|f| f.first()).map(py_str).unwrap_or_default(),
        };
        let disk = disk_free(&st);
        match install::add(&st.cfg, &py_str(&v["repo"]), &choice, &py_str(&v["section"]), v["context"].as_i64().unwrap_or(0), v["thinking"].as_bool(), disk).await {
            Ok(out) => reply(out),
            Err(install::InstallError(text)) => Err(err(StatusCode::BAD_REQUEST, text)),
        }
    }
    .await)
}

// ── models other programs keep on this computer ──────────────────────────────────────────────────────────────────

/// A guest on the home network may see that a model exists, never where its file is kept: the folder is taken out of the note.
fn hide_folder(model: &mut Value) {
    if let Some(app) = model.get("external_app").filter(|a| py_truthy(a)).map(py_str) {
        model["note"] = json!(format!("Found in {app}."));
    }
}

/// What the "Found on this computer" card shows: the model files found (as the models list shows them), the usual
/// servers that answer right now, the folders the person added and when the disk was last searched.
async fn discover_view(cfg: crate::Config) -> Value {
    let c2 = cfg.clone();
    let (models, scanned, folders) = blocking(move || {
        let status = catalog::status(&c2);
        let models: Vec<Value> = status["models"].as_array().cloned().unwrap_or_default().into_iter().filter(|m| py_str(&m["id"]).starts_with("ext:")).collect();
        (models, discover::scanned_at(&c2), store::get_prefs(&c2).get("model_folders").cloned().unwrap_or(json!([])))
    })
    .await;
    json!({"models": models, "servers": discover::servers(&cfg).await, "folders": folders, "scanned_at": scanned})
}

/// GET /api/ai/discover  — the first visit searches the disk now; later ones show the last search and refresh it in the
/// background when it is old.
pub async fn discover_list(State(st): State<Arc<AppState>>, request: Request) -> Response {
    let guest = is_guest(&request);
    let cfg = st.cfg.clone();
    let (c2, c3) = (cfg.clone(), cfg.clone());
    if blocking(move || discover::scanned_at(&c2)).await == 0 {
        let _ = blocking(move || discover::rescan(&c3)).await;
    } else if blocking(move || discover::is_stale(&c3)).await {
        let c4 = cfg.clone();
        tokio::spawn(blocking(move || discover::rescan(&c4)));
    }
    let mut view = discover_view(cfg).await;
    if guest {
        // Guests see the models, not the folders searched, the programs running here or where the files are.
        view["servers"] = json!([]);
        view["folders"] = json!([]);
        view["models"].as_array_mut().into_iter().flatten().for_each(hide_folder);
    }
    Json(view).into_response()
}

/// POST /api/ai/discover/scan  — search the disk again now.
pub async fn discover_scan(State(st): State<Arc<AppState>>, request: Request) -> Response {
    let guest = is_guest(&request);
    done(async {
        owner_only(guest)?;
        let cfg = st.cfg.clone();
        let c2 = cfg.clone();
        blocking(move || discover::rescan(&c2)).await.map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        reply(discover_view(cfg).await)
    }
    .await)
}

/// POST /api/ai/discover/server  — save a server that answers on its usual port as a provider.
pub async fn discover_add_server(State(st): State<Arc<AppState>>, request: Request) -> Response {
    let guest = is_guest(&request);
    done(async {
        let v = body(request, &[crate::model::req("base_url", Kind::Str), f("name", Kind::Str, json!(""))]).await?;
        owner_only(guest)?;
        let base = py_str(&v["base_url"]);
        // Only what the search itself found: this route never saves an address the page made up.
        let Some(found) = discover::servers(&st.cfg).await.into_iter().find(|s| s["base_url"] == json!(base)) else {
            return Err(err(StatusCode::BAD_REQUEST, "That server is not answering any more. Press Search again."));
        };
        if found["added"] == json!(true) {
            return reply(json!({"id": found["provider_id"]}));
        }
        let name = match py_str(&v["name"]).trim() {
            "" => format!("{} (this computer)", py_str(&found["app"])),
            n => n.chars().take(80).collect(),
        };
        let data: Map<String, Value> = json!({"name": name, "protocol": "openai", "base_url": base, "api_key": "", "enabled": true}).as_object().cloned().unwrap_or_default();
        let cfg = st.cfg.clone();
        reply(blocking(move || store::add_provider(&cfg, &data)).await.map_err(provider_error)?)
    }
    .await)
}

/// GET /api/ai/models/{id}/placement?ctx=&vision=  — where this model's weights would go on this computer right now.
pub async fn model_placement(State(st): State<Arc<AppState>>, Path(id): Path<String>, Query(q): Query<HashMap<String, String>>) -> Response {
    done(async {
        let cfg = st.cfg.clone();
        let (ctx, vision) = (q.get("ctx").and_then(|c| c.parse::<u64>().ok()), q.get("vision").is_none_or(|v| v != "0" && v != "false"));
        let out = blocking(move || {
            let entry = catalog::get(&cfg, &id)?;
            let installed = catalog::is_installed(&cfg, &entry);
            let mut entry = entry;
            if let Some(c) = ctx.filter(|c| *c >= 512) {
                entry["llama"]["ctx"] = json!(c);
            }
            if !vision {
                entry["files"] = json!(entry["files"].as_array().into_iter().flatten().filter(|f| f["role"] != json!("mmproj")).cloned().collect::<Vec<_>>());
            }
            let (engine_vram, engine_ram) = super::machine::engine_memory_mb();
            let budget = placement::Budget::from_profile(&super::machine::fresh_profile(Some(&catalog::models_dir(&cfg)))).reclaiming(engine_vram, engine_ram);
            let (plan, estimated) = catalog::placement_of(&cfg, &entry, installed, budget)?;
            let mut v = plan.to_json();
            v["estimated"] = json!(estimated);
            v["args"] = json!(plan.args());
            Some(v)
        })
        .await;
        match out {
            Some(v) => reply(v),
            None => Err(err(StatusCode::NOT_FOUND, "Unknown model, or not a chat model")),
        }
    }
    .await)
}

/// POST /internal/ai/launch-plan  — the Python helper asks, just before it starts llama-server, how to place a model on
/// the memory that is free at that moment: `{id, vision, min_ctx, attempt, fit_target}` -> `{ctx, args, plan}`. Only the
/// helper may ask (the key this server gave it, from this computer); `attempt` > 0 is a retry after a start that ran out of
/// memory; `fit_target` (MiB, optional) is a bigger margin to leave free on the card, and `keep_vram` (MiB, optional) is how
/// much of the engines' video memory stays where it is (a voice kept loaded beside this model is not given back), both for
/// a program that keeps something else on the card beside this model.
pub async fn launch_plan(State(st): State<Arc<AppState>>, request: Request) -> Response {
    let key = request.headers().get("x-videostudio-key").and_then(|v| v.to_str().ok()).unwrap_or_default().to_owned();
    let allowed = !is_guest(&request) && crate::same_secret(key.as_bytes(), st.worker.internal_key().as_bytes());
    done(async {
        if !allowed {
            return Err(err(StatusCode::FORBIDDEN, "Forbidden"));
        }
        let v = body(request, &[crate::model::req("id", Kind::Str), f("vision", Kind::Bool, json!(false)), f("min_ctx", Kind::Int, json!(0)), f("attempt", Kind::Int, json!(0)), f("fit_target", Kind::Int, json!(0)), f("keep_vram", Kind::Int, json!(0))]).await?;
        let cfg = st.cfg.clone();
        let out = blocking(move || {
            let mut entry = catalog::get(&cfg, &py_str(&v["id"]))?;
            let installed = catalog::is_installed(&cfg, &entry);
            let min_ctx = v["min_ctx"].as_u64().unwrap_or(0);
            let trained = entry["abilities"]["context"].as_u64().filter(|c| *c > 0).unwrap_or(u64::MAX);
            let base_ctx = entry["llama"]["ctx"].as_u64().unwrap_or(8192);
            let ctx = base_ctx.max(min_ctx.min(trained));
            entry["llama"]["ctx"] = json!(ctx);
            if v["vision"] != json!(true) {
                entry["files"] = json!(entry["files"].as_array().into_iter().flatten().filter(|f| f["role"] != json!("mmproj")).cloned().collect::<Vec<_>>());
            }
            // Other engines are stopped before this one starts, so what they still hold (they may be mid-exit) counts as free.
            let (engine_vram, engine_ram) = super::machine::engine_memory_mb();
            let engine_vram = (engine_vram - v["keep_vram"].as_u64().unwrap_or(0).min(8192) as f64).max(0.0);
            let budget = placement::Budget::from_profile(&super::machine::fresh_profile(Some(&catalog::models_dir(&cfg)))).reclaiming(engine_vram, engine_ram);
            let budget = budget.leaving(v["fit_target"].as_u64().unwrap_or(0).min(4096) as f64);
            let (plan, _) = catalog::placement_of(&cfg, &entry, installed, budget)?;
            let (ctx, extra) = placement::retry(&plan, v["attempt"].as_u64().unwrap_or(0) as u32);
            let mut args = plan.args();
            // A retry's flags replace the plan's own of the same name.
            for pair in extra.chunks(2).filter(|p| p.len() == 2) {
                if let Some(at) = args.iter().position(|a| *a == pair[0]) {
                    args.drain(at..(at + 2).min(args.len()));
                }
                args.extend(pair.iter().cloned());
            }
            Some(json!({"ok": true, "ctx": ctx, "args": args, "explicit": plan.explicit_args(), "plan": plan.to_json()}))
        })
        .await;
        reply(out.unwrap_or_else(|| json!({"ok": false})))
    }
    .await)
}
