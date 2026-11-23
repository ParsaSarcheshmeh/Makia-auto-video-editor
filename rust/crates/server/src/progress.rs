//! Progress of long tasks (exports, transcriptions, AI work), pushed to the page over `/ws/progress/<task id>`.
//!
//! How it works: whoever does the work calls `publish(task_id, json)`. The newest message per task is kept, so a page that
//! connects late (or reconnects) gets the current state at once, and then every new message as it comes. Tasks nobody
//! has touched for 30 minutes are forgotten.
//!
//! Work done in Rust publishes directly. Work done by the Python helper arrives as PROGRESS frames on its pipe
//! (worker.rs), which nothing outside this computer's two processes can write to. Messages are the JSON the helper
//! sends, with `task_id` added.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, State};
use axum::response::Response;
use tokio::sync::broadcast;

use crate::AppState;

const FORGET_AFTER: Duration = Duration::from_secs(30 * 60);

struct Task {
    last: Option<Arc<str>>,
    touched: Instant,
    tx: broadcast::Sender<Arc<str>>,
}

#[derive(Default)]
pub struct Hub {
    tasks: Mutex<HashMap<String, Task>>,
}

/// The rule Python used for task ids: 1 to 64 letters, digits, `_` or `-`.
pub fn valid_id(id: &str) -> bool {
    (1..=64).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

impl Hub {
    fn prune(map: &mut HashMap<String, Task>) {
        map.retain(|_, t| t.touched.elapsed() < FORGET_AFTER || t.tx.receiver_count() > 0);
    }

    /// Stores `data` (a JSON object) as the task's newest state, with `task_id` set, and sends it to every page watching.
    pub fn publish(&self, task_id: &str, mut data: serde_json::Value) {
        if let Some(obj) = data.as_object_mut() {
            obj.insert("task_id".into(), serde_json::Value::String(task_id.into()));
        }
        let text: Arc<str> = data.to_string().into();
        let mut map = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
        let task =
            map.entry(task_id.to_owned()).or_insert_with(|| Task { last: None, touched: Instant::now(), tx: broadcast::channel(64).0 });
        task.last = Some(text.clone());
        task.touched = Instant::now();
        let _ = task.tx.send(text);
    }

    /// The newest message (if any) and a receiver for the ones after it, taken together so nothing falls in between.
    fn watch(&self, task_id: &str) -> (Option<Arc<str>>, broadcast::Receiver<Arc<str>>) {
        let mut map = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
        Self::prune(&mut map);
        let task =
            map.entry(task_id.to_owned()).or_insert_with(|| Task { last: None, touched: Instant::now(), tx: broadcast::channel(64).0 });
        (task.last.clone(), task.tx.subscribe())
    }
}

/// GET /ws/progress/{task_id}
pub async fn socket(State(st): State<Arc<AppState>>, Path(task_id): Path<String>, ws: WebSocketUpgrade) -> Response {
    // Python replaced a malformed id with a fresh random one (so the page simply hears nothing); same here.
    let id = if valid_id(&task_id) { task_id } else { format!("task_ws_{:08x}", rand_u32()) };
    ws.on_upgrade(move |socket| follow(st, id, socket))
}

async fn follow(st: Arc<AppState>, id: String, mut socket: WebSocket) {
    let (last, mut rx) = st.progress.watch(&id);
    if let Some(text) = last
        && socket.send(Message::Text(text.as_ref().into())).await.is_err()
    {
        return;
    }
    loop {
        tokio::select! {
            msg = rx.recv() => match msg {
                Ok(text) => if socket.send(Message::Text(text.as_ref().into())).await.is_err() { return },
                // A slow page missed some messages: only the newest matters, which the next one carries.
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return,
            },
            incoming = socket.recv() => match incoming {
                // The page only sends keep-alive text; a close or an error ends the watch.
                Some(Ok(Message::Close(_))) | Some(Err(_)) | None => return,
                Some(Ok(_)) => {}
            },
        }
    }
}

/// A random-enough number for throwaway ids (not for secrets).
fn rand_u32() -> u32 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
    h.finish() as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_and_latest_state() {
        assert!(valid_id("render_ab12") && valid_id("a-b_C9"));
        assert!(!valid_id("") && !valid_id("../x") && !valid_id(&"a".repeat(65)));
        let hub = Hub::default();
        hub.publish("t1", serde_json::json!({"percent": 10}));
        hub.publish("t1", serde_json::json!({"percent": 40, "message": "Encoding"}));
        let (last, _rx) = hub.watch("t1");
        let v: serde_json::Value = serde_json::from_str(&last.unwrap()).unwrap();
        assert_eq!(v, serde_json::json!({"percent": 40, "message": "Encoding", "task_id": "t1"}));
        assert!(hub.watch("nobody").0.is_none());
    }

    #[tokio::test]
    async fn watchers_get_every_new_message() {
        let hub = Hub::default();
        let (_, mut rx) = hub.watch("t2");
        hub.publish("t2", serde_json::json!({"done": true}));
        assert!(rx.recv().await.unwrap().contains("\"done\":true"));
    }
}
