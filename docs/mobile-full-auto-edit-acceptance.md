# Desktop Auto Edit from Makia Mobile

Studio mode uses the desktop **Auto Edit pipeline running on the paired laptop or VPS**. It does not run the desktop models on Android. On Phone remains a smaller, offline trim workflow. A compatible verified primary model is required before Studio editing unlocks; individual stages also report their own local tool or model prerequisites.

This document is an acceptance checklist, not a claim that the current Android build exposes every desktop control.

## Host and test setup

Keep the existing authenticated HTTPS mobile listener and remote Control Room configuration. On the Studio host, enable both `VIDEOSTUDIO_REMOTE_CONTROL=1` and `VIDEOSTUDIO_REMOTE_AUTO_EDIT=1`. This does not make the unpaired desktop interface public. The host must have the required local models and a working Linux Bubblewrap namespace; do not disable isolation to get the feature to start.

From the Studio source directory, with Studio’s Python environment active, test the namespace separately:

```sh
VIDEOSTUDIO_REMOTE_AUTO_EDIT=1 PYTHONPATH=backend python -c 'from auto.mobile_adapter import readiness; print(readiness())'
```

`private_namespace_unavailable` means the host cannot start the required private worker. This check is not a model render, and it must not substitute for one. Test WSL separately from native Linux. Auto Edit currently accepts a maximum of 10 minutes, 4K, and 512 MiB. Removing a job is an explicit host action for an eligible inactive job; it never removes the source upload or a previously downloaded copy. Review annotations are read-only and in source time, not seek targets in the edited result.

## Desktop feature audit

| Area | What to verify on a test host and phone |
| --- | --- |
| Intake and setup | Pair under trusted HTTPS, show required models, upload one supported clip only after user confirmation, and match the desktop defaults and accepted option definitions. |
| Audio | Noise removal and available backends, loudness target, voice focus when its local models are installed, voice-level preview, music style/volume and ducking, sound effects. |
| Subtitles | Language and optional detection, multiple passes, AI correction/listening check, subtitle style and emphasis, timestamped review with a non-destructive keep/apply decision. |
| Timing | Opening and closing silence, internal tightening, retake flags, detected inactive moments, motion, reframing/zooms, fades and chapters. |
| Image direction and generation | Show controls for cadence, planner depth, hold time, cutaway/card layout, image size, retries, flavor, motion and lettering when the required local models are ready. Review image decisions and verify regenerated items, where exposed, stay scoped to the job. |
| Finishing | Draft/final modes, picture enhancement quality, supported background replacement and relighting, and the publishing kit (thumbnail and text) where available. Do not suggest automatic publishing. |
| Jobs and review | Track real stage state from the host, stop/retry without repeating a successful job silently, reconnect and retain the opaque job reference, show actual cuts/captions/overlays and warnings. Verify a reviewed preview and output file on the phone. |
| Release gate | For each control, distinguish editable, read-only review, host-model missing, and desktop-only. Never infer feature parity from a status string or report section. |

## Isolation and failure cases

- The public mobile listener remains separate from the owner listener. Auto Edit is opt-in; no unauthenticated or legacy endpoint can call the pipeline.
- Check missing credentials, raw HTTP, forged forwarded scheme, revoked credentials, unknown or out-of-scope job references, missing models, unrecognized properties, wrong types and oversize requests. Keep credentials, local paths, owner projects, voice profiles, learned preferences and provider configuration out of all mobile responses.
- Limit active jobs and queue depth, clip duration and file size, encode concurrency, worker execution time, output size and retention. Test cancellation, a failed stage, process restart, disk quota, cleanup, and viewing only authorized staged outputs. Reject caller-supplied paths and URLs.
- No footage or prompts should leave the host for another AI provider unless an authorized user explicitly chooses that destination. A missing local model must not silently cause cloud fallback.
- Test On Phone in airplane mode after model installation; Studio-only controls must stay in Studio. Verify actual Android movie decode/export and the host pipeline with local models before publishing a production-signed APK.

Use a short, fictional fixture (recorded or synthesized for testing) with speech, quiet gaps, a visible presenter and a known edit point. Test on both a LAN-only trusted host and a VPS before claiming both deployment paths. Keep hardware and model prerequisites beside the switches they affect.
