# Makia Mobile control-room release checks

**Product rule:** Pairing, choosing media and recovering or installing models must stay usable when no model is ready. Editing and export must remain locked. The phone must never silently fall back to an unassisted editor. A compatible laptop or VPS is the recommended engine. On-phone mode has its own model, does not require a paired host, and must state what it cannot do.

## Studio engine: home laptop or VPS

- [ ] Pair with a trusted HTTPS name; wrong or missing credentials, plain HTTP, cross-origin redirects and an unsupported server are rejected. Never expose the owner/admin listener.
- [ ] With control enabled but no ready model, the phone can still pair and inspect or install models. Render and chat remain locked on the phone and the server. Confirm control-disabled servers do not unlock the new phone editor.
- [ ] Enable model installation separately on the host. Choose a catalog model from the phone. Verify status follows the host from download to readiness, retry is safe, and choosing an already ready model never re-downloads its files. Reject unknown IDs and caller-supplied URLs. Check a host with installation disabled clearly tells the phone what to do.
- [ ] From Android, use the assistant on a 10–20 second fixture. Respond with a concrete edit proposal. Show the user what changes, keep the prior cut intact until they approve, and discard an ignored proposal without changing the project.
- [ ] Apply a proposal, render, reconnect while the export is still running, and save the resulting media if the host preserves the job. Check the actual saved file with a player or FFprobe.
- [ ] Test both a LAN-only trusted HTTPS endpoint and a remote VPS. Verify the local Android mode does not send clips, filenames, or inference to the host by default.

## On-phone engine

- [ ] Install only the small published model from the in-app catalog. Verify its bytes and pinned digest before calling it ready. Test low storage, a truncated download, a wrong digest, interruption and retry. A verified existing model is reused.
- [ ] Enable airplane mode after the model is installed. Run inference on a fixture that contains distinct visible subjects or shots. Review a concrete model-driven cut/reframe proposal and export it to a user-selected destination.
- [ ] Repeat with a missing, corrupted or incompatible model. The app must surface recovery and must not generate a placeholder “AI” edit.
- [ ] On a lower-memory phone, test cancellation, rotation, background/foreground, and oversized media. Do not keep a decoded full-resolution clip in memory or copy the original without telling the user.

## Capability boundaries

Mark each Studio feature as **native control**, **on-phone**, or **available only in the desktop editor** based on the verified build, not the feature catalog alone: media/library and drafts; timeline and layers; captions and presets; analysis, enhancement and compression; chat and automatic edit; model downloads and routing; images, music, effects; export, review, and sharing. Do not expose arbitrary commands, host file access, provider secrets, or owner settings as an expedient route to parity.

CI exercises the HTTPS listener with a generated fixture and no GPU or paid provider, plus Android build, unit tests, and lint. A physical device smoke test with a usable model still gates a public release.
