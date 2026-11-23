//! The AI hub (a port of `backend/ai/`, step by step).
//!
//! Done here: the saved providers and routes (`store`), the machine profile (`machine`), the model catalog with its
//! engines, the user's own GGUF files and Hugging Face installs (`catalog`, `tools`, `install`), resumable downloads
//! and build jobs (`download`, `unpack`), first-time setup (`setup`), who answers a task (`router`), provider checks
//! (`clients`) and the HTTP routes of all of it (`api`).
//!
//! Still in Python, and reached through it: starting and stopping the engines (llama-server, the picture and music
//! engines), and every feature that talks to a model. `engines` is the bridge: it asks Python what its engines are
//! doing and tells it when an engine was installed here.

pub mod api;
pub mod catalog;
pub mod clients;
pub mod discover;
pub mod download;
pub mod engines;
pub mod gguf;
pub mod gguf_meta;
pub mod hf;
pub mod install;
pub mod machine;
pub mod placement;
pub mod router;
pub mod setup;
pub mod store;
pub mod tools;
pub mod unpack;

use std::sync::OnceLock;

use serde_json::Value;

const TABLES: &str = include_str!("../../data/ai_tables.json");

/// The hub's fixed tables, exported from Python (`rust/scripts/export_ai_catalog.py`): task names and hints, routing
/// preferences, protocols, setup reasons, languages, platforms, music moods, Hugging Face sections.
pub fn tables() -> &'static Value {
    static T: OnceLock<Value> = OnceLock::new();
    T.get_or_init(|| serde_json::from_str(TABLES).expect("ai_tables.json is valid"))
}
