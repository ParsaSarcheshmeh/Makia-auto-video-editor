//! The studio's Python helper: the parts still written in Python (Auto Edit, transcription, the AI features, the kids
//! corner) run in `backend/worker.py`, a child process this server starts and talks to over its stdin and stdout.
//! There is no Python server and no second port: this server takes every request and hands the ones it does not
//! answer itself to the helper.
//!
//! ```text
//!  browser ──► :8000 (this server) ──┬─ answered here: media, export, sharing, presets, the AI hub, ...
//!                                    └─ the rest ──► pipe ──► backend/worker.py (the FastAPI app, no socket)
//! ```
//!
//! **Frames.** Both directions use the same shape: 1 byte type, 4 bytes request id, 4 bytes length (big-endian), then
//! `length` bytes. A request is HEAD (JSON: method, path, query, headers, the client's address) then BODY pieces then
//! END; GONE says the browser left. The answer comes back as HEAD (status, headers), BODY pieces, END. Many requests
//! are in flight at once, told apart by their id, so a long answer (an event stream, a picture) never holds up
//! another. The helper also sends PROGRESS (a message for `/ws/progress`, published straight into the hub) and READY
//! (its app has started). See the module notes in backend/worker.py for the Python side.
//!
//! **Who is asking.** The helper is told the real address of whoever connected (`client`), so its own sharing checks
//! see a guest as a guest. Headers a client may have made up to claim another address are dropped on the way.
//! `/internal/...` paths are never passed on from outside: only this server calls them (`call`), with the key it gave
//! the helper at start.
//!
//! **Life.** Started with the server; requests that arrive while it starts wait for READY (up to `WAIT`). If it dies,
//! requests in flight are answered 502 and it is started again after a pause that doubles each time (1 s up to 30 s,
//! back to 1 s once it has run a minute). Stopping: exactly one SIGINT to its process group and up to `STOP_GRACE` to
//! stop its model engines and leave, then SIGKILL. It runs in its own process group so a Ctrl+C in a terminal reaches
//! only this server, which passes it on once.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::process::Stdio;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::Request;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use http_body_util::BodyExt;
use percent_encoding::percent_decode_str;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, watch};

use crate::media::ApiError;
use crate::progress::Hub;

/// How long a request waits for the helper to start before it is answered "still starting".
const WAIT: Duration = Duration::from_secs(120);
/// How long the helper gets to stop its engines after the SIGINT.
pub const STOP_GRACE: Duration = Duration::from_secs(15);

const HEAD: u8 = 1;
const BODY: u8 = 2;
const END: u8 = 3;
const GONE: u8 = 4;
const R_HEAD: u8 = 11;
const R_BODY: u8 = 12;
const R_END: u8 = 13;
const R_PROGRESS: u8 = 20;
const R_READY: u8 = 21;

/// Headers that belong to one connection and must not be passed on (RFC 9110 §7.6.1).
const HOP: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
];
/// Headers that claim another client address; the helper is told the real one instead.
const FORGED: &[&str] = &["x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-real-ip", "forwarded"];

/// What the helper sends back for one request.
enum Event {
    Head(u16, Vec<(String, String)>),
    Body(Bytes),
    End,
}

/// How the server reaches the helper. Cheap to clone; every clone talks to the same process.
#[derive(Clone)]
pub struct Worker {
    inner: Arc<Inner>,
}

struct Inner {
    /// Frames to the running helper (None while it is down).
    tx: Mutex<Option<mpsc::Sender<Bytes>>>,
    /// Requests waiting for their answer, by id.
    pending: Mutex<HashMap<u32, mpsc::UnboundedSender<Event>>>,
    next: AtomicU32,
    ready: watch::Receiver<bool>,
    /// False when the server runs without a helper (tests, `--no-python`).
    enabled: bool,
    /// The key the helper was given; `call` sends it so `/internal/...` routes know this server is asking.
    key: String,
    /// Where this server listens, given to the helper as the ASGI `server` address.
    listen: SocketAddr,
}

/// Owns the helper process; `shutdown` stops it.
pub struct Supervisor {
    stop: watch::Sender<bool>,
    done: Option<tokio::task::JoinHandle<()>>,
}

impl Supervisor {
    /// Stops the helper cleanly (see the module notes) and waits until it is gone.
    pub async fn shutdown(self) {
        let _ = self.stop.send(true);
        if let Some(done) = self.done {
            let _ = done.await;
        }
    }
}

/// Starts the helper (`python backend/worker.py` in `root`), or nothing when `python` is None.
/// `env` is added to its environment; `key` is the secret for `/internal/...` calls.
pub fn start(
    python: Option<PathBuf>,
    root: PathBuf,
    listen: SocketAddr,
    env: Vec<(String, String)>,
    key: String,
    hub: Arc<Hub>,
) -> (Worker, Supervisor) {
    let (ready_tx, ready) = watch::channel(false);
    let (stop, stop_rx) = watch::channel(false);
    let worker = Worker {
        inner: Arc::new(Inner {
            tx: Mutex::new(None),
            pending: Mutex::new(HashMap::new()),
            next: AtomicU32::new(1),
            ready,
            enabled: python.is_some(),
            key,
            listen,
        }),
    };
    let done = python.map(|bin| tokio::spawn(supervise(bin, root, env, worker.clone(), hub, ready_tx, stop_rx)));
    (worker, Supervisor { stop, done })
}

fn frame(kind: u8, id: u32, payload: &[u8]) -> Bytes {
    let mut out = Vec::with_capacity(9 + payload.len());
    out.push(kind);
    out.extend_from_slice(&id.to_be_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(payload);
    out.into()
}

/// Header values may hold any byte; the helper reads them as Latin-1, so each byte becomes one char and back.
fn latin1(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| b as char).collect()
}

fn from_latin1(text: &str) -> Vec<u8> {
    text.chars().map(|c| c as u32 as u8).collect()
}

impl Worker {
    /// The key the helper was given at start: the helper proves a call is its own by sending it back (see the AI hub's
    /// `/internal/ai/launch-plan`).
    pub fn internal_key(&self) -> &str {
        &self.inner.key
    }

    fn sender(&self) -> Option<mpsc::Sender<Bytes>> {
        self.inner.tx.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    async fn wait_ready(&self) -> bool {
        let mut rx = self.inner.ready.clone();
        tokio::time::timeout(WAIT, rx.wait_for(|up| *up)).await.is_ok_and(|r| r.is_ok())
    }

    /// Registers a request id and sends its HEAD; the receiver gets the answer.
    async fn open(&self, head: &Value) -> Option<(u32, mpsc::Sender<Bytes>, mpsc::UnboundedReceiver<Event>)> {
        let tx = self.sender()?;
        let id = self.inner.next.fetch_add(1, Ordering::Relaxed).max(1);
        let (etx, erx) = mpsc::unbounded_channel();
        self.inner.pending.lock().unwrap_or_else(|e| e.into_inner()).insert(id, etx);
        if tx.send(frame(HEAD, id, head.to_string().as_bytes())).await.is_err() {
            self.forget(id);
            return None;
        }
        Some((id, tx, erx))
    }

    fn forget(&self, id: u32) {
        self.inner.pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
    }

    /// Passes `req` (from `peer`) to the helper and returns its answer, streamed.
    pub async fn forward(&self, req: Request, peer: SocketAddr) -> Response {
        if !self.inner.enabled {
            return ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "This part of the studio needs its Python helper, which is not running")
                .into_response();
        }
        let path_raw = req.uri().path().to_owned();
        if path_raw.starts_with("/internal/") || req.headers().contains_key(header::UPGRADE) {
            return (StatusCode::NOT_FOUND, axum::Json(json!({"detail": "Not Found"}))).into_response();
        }
        if !*self.inner.ready.borrow() && !self.wait_ready().await {
            return ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "The studio is still starting, try again in a moment").into_response();
        }
        let (parts, body) = req.into_parts();
        let mut headers = parts.headers;
        clean(&mut headers);
        let head = json!({
            "method": parts.method.as_str(),
            "path": percent_decode_str(&path_raw).decode_utf8_lossy(),
            "raw_path": path_raw,
            "query": parts.uri.query().unwrap_or(""),
            "headers": headers.iter().map(|(k, v)| [k.as_str().to_owned(), latin1(v.as_bytes())]).collect::<Vec<_>>(),
            "client": [peer.ip().to_canonical().to_string(), peer.port()],
            "server": [self.inner.listen.ip().to_string(), self.inner.listen.port()],
        });
        let Some((id, tx, mut events)) = self.open(&head).await else {
            return ApiError::new(StatusCode::BAD_GATEWAY, "The studio's Python helper did not answer").into_response();
        };
        let guard = Guard { worker: self.clone(), id, ended: false };

        // The body goes over in pieces as it arrives, so a big one is never held whole in memory here.
        let pump_tx = tx.clone();
        tokio::spawn(async move {
            let mut body = body;
            loop {
                match body.frame().await {
                    Some(Ok(f)) => {
                        if let Ok(data) = f.into_data()
                            && !data.is_empty()
                            && pump_tx.send(frame(BODY, id, &data)).await.is_err()
                        {
                            return;
                        }
                    }
                    Some(Err(_)) => {
                        let _ = pump_tx.send(frame(GONE, id, &[])).await;
                        return;
                    }
                    None => {
                        let _ = pump_tx.send(frame(END, id, &[])).await;
                        return;
                    }
                }
            }
        });

        let (status, headers) = match events.recv().await {
            Some(Event::Head(status, headers)) => (status, headers),
            _ => {
                drop(guard);
                return ApiError::new(StatusCode::BAD_GATEWAY, "The studio's Python helper stopped while answering").into_response();
            }
        };
        let mut res = Response::new(Body::new(Answer { events, guard }));
        *res.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        for (k, v) in headers {
            if let (Ok(name), Ok(value)) = (HeaderName::from_bytes(k.as_bytes()), HeaderValue::from_bytes(&from_latin1(&v))) {
                res.headers_mut().append(name, value);
            }
        }
        for name in HOP {
            res.headers_mut().remove(*name);
        }
        res
    }

    /// A request from this server itself to an `/internal/...` route of the helper: `(status, body)`, or None when the
    /// helper is not running or does not answer within `timeout`.
    pub async fn call(&self, method: &str, path: &str, timeout: Duration) -> Option<(u16, Vec<u8>)> {
        self.call_inner(method, path, None, timeout, usize::MAX).await
    }

    /// Small, trusted JSON RPC from the front door. It never forwards caller headers or an arbitrary URL.
    pub(crate) async fn call_json(&self, path: &str, value: &Value, timeout: Duration) -> Option<(u16, Vec<u8>)> {
        let body = serde_json::to_vec(value).ok()?;
        if body.len() > 8192 { return None; }
        self.call_inner("POST", path, Some(body), timeout, 32 * 1024).await
    }

    async fn call_inner(&self, method: &str, path: &str, data: Option<Vec<u8>>, timeout: Duration, max_body: usize) -> Option<(u16, Vec<u8>)> {
        if !self.inner.enabled || !*self.inner.ready.borrow() {
            return None;
        }
        let head = json!({
            "method": method, "path": path, "raw_path": path, "query": "",
            "headers": [["host", "127.0.0.1"], ["x-videostudio-key", self.inner.key], ["content-type", "application/json"]],
            "client": ["127.0.0.1", 0],
            "server": [self.inner.listen.ip().to_string(), self.inner.listen.port()],
        });
        let (id, tx, mut events) = self.open(&head).await?;
        let mut guard = Guard { worker: self.clone(), id, ended: false };
        if let Some(data) = data {
            tx.send(frame(BODY, id, &data)).await.ok()?;
        }
        tx.send(frame(END, id, &[])).await.ok()?;
        let read = async {
            let mut status = 0;
            let mut body = Vec::new();
            while let Some(e) = events.recv().await {
                match e {
                    Event::Head(s, _) => status = s,
                    Event::Body(b) => {
                        if body.len().saturating_add(b.len()) > max_body { return None; }
                        body.extend_from_slice(&b);
                    }
                    Event::End => return Some((status, body)),
                }
            }
            None
        };
        let out = tokio::time::timeout(timeout, read).await.ok().flatten();
        guard.ended = out.is_some();
        out
    }
}

/// Drops connection-only headers (also any named in `Connection`) and any forwarding header a client made up.
fn clean(h: &mut HeaderMap) {
    let named: Vec<HeaderName> = h
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|s| s.split(','))
        .filter_map(|t| HeaderName::from_bytes(t.trim().as_bytes()).ok())
        .collect();
    for name in named {
        h.remove(name);
    }
    for name in HOP.iter().chain(FORGED) {
        h.remove(*name);
    }
}

/// Forgets a request when its answer is dropped; tells the helper the browser left if the answer was not complete.
struct Guard {
    worker: Worker,
    id: u32,
    ended: bool,
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.worker.forget(self.id);
        if !self.ended
            && let Some(tx) = self.worker.sender()
        {
            let _ = tx.try_send(frame(GONE, self.id, &[]));
        }
    }
}

/// The answer's body as it comes from the helper. A helper that dies in the middle ends it with an error, so the
/// browser sees a broken download rather than a short file that looks complete.
struct Answer {
    events: mpsc::UnboundedReceiver<Event>,
    guard: Guard,
}

impl http_body::Body for Answer {
    type Data = Bytes;
    type Error = std::io::Error;

    fn poll_frame(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<http_body::Frame<Bytes>, Self::Error>>> {
        loop {
            return match self.events.poll_recv(cx) {
                Poll::Ready(Some(Event::Body(b))) => Poll::Ready(Some(Ok(http_body::Frame::data(b)))),
                Poll::Ready(Some(Event::End)) => {
                    self.guard.ended = true;
                    Poll::Ready(None)
                }
                Poll::Ready(Some(Event::Head(..))) => continue,
                Poll::Ready(None) => Poll::Ready(Some(Err(std::io::Error::other("the Python helper stopped while answering")))),
                Poll::Pending => Poll::Pending,
            };
        }
    }
}

fn spawn(python: &PathBuf, root: &PathBuf, env: &[(String, String)]) -> std::io::Result<Child> {
    let mut cmd = Command::new(python);
    cmd.arg("backend/worker.py")
        .current_dir(root)
        .envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .kill_on_drop(true);
    // Its own process group lets one signal reach the helper and every engine it started (Unix only).
    #[cfg(unix)]
    cmd.process_group(0);
    cmd.spawn()
}

/// One SIGINT to the helper's process group: the helper and the engines it started in its own group, each exactly
/// once, as a Ctrl+C in a terminal would. Engines it starts in a session of their own (llama-server) are stopped by
/// the helper itself while it shuts down.
fn interrupt(child: &Child) {
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        // SAFETY: kill(2) on the process group we created for this child (`process_group(0)` makes its pgid = its pid).
        unsafe { libc::kill(-(pid as libc::pid_t), libc::SIGINT) };
    }
    #[cfg(not(unix))]
    let _ = child;
}

/// Writes queued frames to the helper's stdin, in order.
async fn write_frames(mut stdin: ChildStdin, mut rx: mpsc::Receiver<Bytes>) {
    while let Some(f) = rx.recv().await {
        if stdin.write_all(&f).await.is_err() {
            return;
        }
    }
}

/// Reads frames from the helper's stdout and hands each to its request, the progress hub, or the ready flag.
async fn read_frames(mut stdout: ChildStdout, worker: Worker, hub: Arc<Hub>, ready: watch::Sender<bool>) {
    let mut head = [0u8; 9];
    loop {
        if stdout.read_exact(&mut head).await.is_err() {
            return;
        }
        let kind = head[0];
        let id = u32::from_be_bytes([head[1], head[2], head[3], head[4]]);
        let len = u32::from_be_bytes([head[5], head[6], head[7], head[8]]) as usize;
        let mut payload = vec![0u8; len];
        if stdout.read_exact(&mut payload).await.is_err() {
            return;
        }
        let event = match kind {
            R_READY => {
                ready.send_replace(true);
                continue;
            }
            R_PROGRESS => {
                if let Ok(v) = serde_json::from_slice::<Value>(&payload)
                    && let (Some(task), Some(data)) = (v["task_id"].as_str(), v.get("data"))
                    && crate::progress::valid_id(task)
                    && data.is_object()
                {
                    hub.publish(task, data.clone());
                }
                continue;
            }
            R_HEAD => {
                let v: Value = serde_json::from_slice(&payload).unwrap_or_default();
                let status = v["status"].as_u64().unwrap_or(500) as u16;
                let headers = v["headers"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|p| Some((p.get(0)?.as_str()?.to_owned(), p.get(1)?.as_str()?.to_owned()))).collect())
                    .unwrap_or_default();
                Event::Head(status, headers)
            }
            R_BODY => Event::Body(payload.into()),
            R_END => Event::End,
            _ => continue,
        };
        let ended = matches!(event, Event::End);
        let mut pending = worker.inner.pending.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(tx) = pending.get(&id) {
            let _ = tx.send(event);
        }
        if ended {
            pending.remove(&id);
        }
    }
}

async fn supervise(
    python: PathBuf,
    root: PathBuf,
    env: Vec<(String, String)>,
    worker: Worker,
    hub: Arc<Hub>,
    ready: watch::Sender<bool>,
    mut stop: watch::Receiver<bool>,
) {
    let mut backoff = Duration::from_secs(1);
    loop {
        let started = Instant::now();
        match spawn(&python, &root, &env) {
            Ok(mut child) => {
                let (tx, rx) = mpsc::channel::<Bytes>(256);
                let stdin = child.stdin.take().expect("stdin is piped");
                let stdout = child.stdout.take().expect("stdout is piped");
                *worker.inner.tx.lock().unwrap_or_else(|e| e.into_inner()) = Some(tx);
                let writer = tokio::spawn(write_frames(stdin, rx));
                let reader = tokio::spawn(read_frames(stdout, worker.clone(), hub.clone(), ready.clone()));
                let stopping = tokio::select! {
                    status = child.wait() => {
                        eprintln!("videostudio: the Python helper stopped ({status:?}); starting it again in {} s", backoff.as_secs());
                        false
                    }
                    _ = stop.changed() => {
                        interrupt(&child);
                        if tokio::time::timeout(STOP_GRACE, child.wait()).await.is_err() {
                            eprintln!("videostudio: the Python helper did not stop within {} s, ending it", STOP_GRACE.as_secs());
                            let _ = child.kill().await;
                        }
                        true
                    }
                };
                ready.send_replace(false);
                *worker.inner.tx.lock().unwrap_or_else(|e| e.into_inner()) = None;
                writer.abort();
                let _ = reader.await;
                // Requests still waiting get no more answer: dropping their senders ends them with a 502 or an error.
                worker.inner.pending.lock().unwrap_or_else(|e| e.into_inner()).clear();
                if stopping {
                    return;
                }
            }
            Err(e) => eprintln!("videostudio: could not start the Python helper ({}): {e}", python.display()),
        }
        backoff =
            if started.elapsed() > Duration::from_secs(60) { Duration::from_secs(1) } else { (backoff * 2).min(Duration::from_secs(30)) };
        tokio::select! {
            _ = tokio::time::sleep(backoff) => {}
            _ = stop.changed() => return,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn made_up_forwarding_and_hop_headers_are_dropped() {
        let mut h = HeaderMap::new();
        h.insert("x-forwarded-for", HeaderValue::from_static("127.0.0.1"));
        h.insert("forwarded", HeaderValue::from_static("for=127.0.0.1"));
        h.insert("connection", HeaderValue::from_static("keep-alive, x-secret"));
        h.insert("x-secret", HeaderValue::from_static("1"));
        h.insert("transfer-encoding", HeaderValue::from_static("chunked"));
        h.insert("cookie", HeaderValue::from_static("vs_family=abc"));
        clean(&mut h);
        assert!(h.get("x-forwarded-for").is_none() && h.get("forwarded").is_none() && h.get("x-secret").is_none());
        assert!(h.get("transfer-encoding").is_none() && h.get("connection").is_none());
        assert_eq!(h.get("cookie").unwrap(), "vs_family=abc", "the PIN cookie must reach the helper");
    }

    #[test]
    fn frames_and_latin1_round_trip() {
        let f = frame(HEAD, 7, b"{}");
        assert_eq!(&f[..], &[1, 0, 0, 0, 7, 0, 0, 0, 2, b'{', b'}']);
        let raw = [b'a', 0xe9, 0xff];
        assert_eq!(from_latin1(&latin1(&raw)), raw);
    }
}
