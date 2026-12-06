package com.makia.studio;

import android.app.AlertDialog;
import android.text.InputFilter;
import android.text.InputType;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import java.util.List;

/** The remote panel owns no file handle. Only an explicit applied proposal changes a draft. */
final class ControlRoom {
    private final MainActivity host;
    private final android.os.Handler ui = new android.os.Handler(android.os.Looper.getMainLooper());
    private AlertDialog dialog;
    private LinearLayout models, messages, remoteCard, assistantCard, phoneCard, phoneProposal;
    private TextView phoneStatus;
    private Button studioPick, phonePick, getModel, suggest;
    private java.util.concurrent.Future<?> phoneJob;
    private boolean phoneRunning;
    private TextView readiness, notice;
    private EditText prompt;
    private Button refresh, send;
    private StudioApi active;
    private StudioApi.Control capabilities;
    private int historyRows, pollCount;
    private boolean running, closed, checking;
    private final Runnable poll = this::refresh;

    ControlRoom(MainActivity host) { this.host = host; }

    void show() {
        ScrollView scroll = new ScrollView(host);
        scroll.setFillViewport(false);
        LinearLayout body = host.column();
        body.setPadding(host.dp(18), host.dp(6), host.dp(18), host.dp(18));
        scroll.addView(body);
        LinearLayout engines = host.row();
        studioPick = host.button("Studio host", host.hostSelected());
        phonePick = host.button("On phone", !host.hostSelected());
        studioPick.setOnClickListener(v -> selectEngine(false));
        phonePick.setOnClickListener(v -> selectEngine(true));
        if (!host.supportsPhone()) phonePick.setContentDescription("On phone requires Android 8.1 or newer");
        host.tool(engines, studioPick, false); host.tool(engines, phonePick, true);
        host.add(body, engines, 0);
        LinearLayout remote = remoteCard = host.card(14);
        remote.addView(host.text("01   /   LAPTOP OR VPS", 11, MainActivity.VIOLET, true));
        readiness = host.text("", 17, MainActivity.INK, true);
        readiness.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        host.add(remote, readiness, 6);
        host.add(remote, host.text("Run larger models and render on your own compatible host.", 13, MainActivity.SOFT, false), 4);
        LinearLayout buttons = host.row();
        Button pair = host.button("Connection", false);
        pair.setOnClickListener(v -> { close(); host.pair(); });
        refresh = host.button("Check host", true); refresh.setOnClickListener(v -> { pollCount = 0; refresh(); });
        host.tool(buttons, pair, false); host.tool(buttons, refresh, true);
        host.add(remote, buttons, 8);
        host.add(body, remote, 8);
        models = host.column(); host.add(body, models, 10);
        LinearLayout assistant = assistantCard = host.card(14);
        assistant.addView(host.text("02   /   HOST ASSISTANT", 11, MainActivity.VIOLET, true));
        host.add(assistant, host.text("Sends this message and edit timings, not your clip. Check a proposed edit before applying.", 13, MainActivity.SOFT, false), 5);
        messages = host.column(); host.add(assistant, messages, 4);
        prompt = host.edit("Ask about your cut", false);
        prompt.setSingleLine(false); prompt.setMaxLines(4);
        prompt.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        prompt.setFilters(new InputFilter[]{new InputFilter.LengthFilter(2000)});
        prompt.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO_EXCLUDE_DESCENDANTS);
        prompt.setSaveEnabled(false);
        prompt.setImeOptions(android.view.inputmethod.EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING);
        host.add(assistant, prompt, 7);
        send = host.button("Ask assistant", true); send.setOnClickListener(v -> ask()); host.add(assistant, send, 6);
        notice = host.text("", 12, MainActivity.SOFT, false);
        notice.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE); host.add(assistant, notice, 4);
        host.add(body, assistant, 10);

        phoneCard = host.card(14);
        phoneCard.addView(host.text("ON PHONE  /  OFFLINE HIGHLIGHTS", 11, MainActivity.VIOLET, true));
        host.add(phoneCard, host.text("Find a short section where a face is visible. It does not identify people or upload your clip. Chat and advanced exports use Studio.", 13, MainActivity.SOFT, false), 5);
        phoneStatus = host.text("", 13, MainActivity.INK, true);
        phoneStatus.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        host.add(phoneCard, phoneStatus, 8);
        getModel = host.button("Download face model (~230 KB)", false);
        getModel.setOnClickListener(v -> confirmPhoneInstall()); host.add(phoneCard, getModel, 7);
        suggest = host.button("Suggest highlight", true);
        suggest.setOnClickListener(v -> suggestPhone()); host.add(phoneCard, suggest, 6);
        phoneProposal = host.column(); host.add(phoneCard, phoneProposal, 7);
        host.add(body, phoneCard, 8);

        dialog = new AlertDialog.Builder(host.dialogContext())
                .setTitle("Control room").setView(scroll)
                .setNegativeButton("Done", null).create();
        dialog.setOnDismissListener(v -> close());
        dialog.show();
        if (dialog.getWindow() != null) {
            dialog.getWindow().addFlags(android.view.WindowManager.LayoutParams.FLAG_SECURE);
            dialog.getWindow().setSoftInputMode(android.view.WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE);
        }
        capabilities = host.hostControl();
        renderStatus();
        if (host.hostSelected()) refresh(); else verifyPhone();
    }

    void close() {
        if (closed) return;
        closed = true; ui.removeCallbacksAndMessages(null);
        if (active != null) active.cancel();
        if (phoneJob != null) phoneJob.cancel(true);
        if (prompt != null) prompt.getText().clear();
        if (dialog != null && dialog.isShowing()) dialog.dismiss();
    }

    private void renderStatus() {
        boolean studio = host.hostSelected();
        studioPick.setEnabled(host.engineSwitchAllowed() && !running && !phoneRunning);
        phonePick.setEnabled(host.engineSwitchAllowed() && host.supportsPhone() && !running && !phoneRunning);
        studioPick.setSelected(studio); phonePick.setSelected(!studio);
        host.style(studioPick, studio); host.style(phonePick, !studio);
        remoteCard.setVisibility(studio ? View.VISIBLE : View.GONE);
        models.setVisibility(studio ? View.VISIBLE : View.GONE);
        assistantCard.setVisibility(studio ? View.VISIBLE : View.GONE);
        phoneCard.setVisibility(studio ? View.GONE : View.VISIBLE);
        readiness.setText(host.controlStatus());
        getModel.setEnabled(!phoneRunning && host.supportsPhone() && !host.phoneReady());
        suggest.setEnabled(!phoneRunning && host.phoneReady() && host.activeClip() != null && host.editSnapshot().duration() > 0);
        refresh.setEnabled(host.hasHost() && !running);
        boolean ready = host.hostSelected() && capabilities != null && capabilities.ready() && !running;
        prompt.setEnabled(ready); send.setEnabled(ready);
    }

    private void selectEngine(boolean phone) {
        if (running || phoneRunning || closed || phone && !host.supportsPhone() || phone == !host.hostSelected()) return;
        ui.removeCallbacks(poll);
        host.selectPhone(phone);
        renderStatus();
        if (phone) verifyPhone(); else refresh();
    }

    private interface PhoneRequest<T> { T perform(LocalAutoEditEngine engine) throws Exception; }
    private <T> void runPhone(String pending, PhoneRequest<T> task, java.util.function.Consumer<T> success) {
        if (closed || running || phoneRunning || host.hostSelected() || !host.supportsPhone()) return;
        phoneRunning = true; phoneStatus.setText(pending); renderStatus();
        phoneJob = host.phoneExecutor().submit(() -> {
            try {
                T result = task.perform(new LocalAutoEditEngine(host.getApplicationContext()));
                ui.post(() -> {
                    if (closed) return;
                    phoneRunning = false; phoneJob = null; success.accept(result); renderStatus();
                });
            } catch (Exception | LinkageError failure) {
                ui.post(() -> {
                    if (closed) return;
                    phoneRunning = false; phoneJob = null;
                    host.setPhoneReady(false);
                    String message = failure.getMessage();
                    phoneStatus.setText(failure instanceof java.io.IOException && message != null
                            ? message : "The on-device runtime could not run this clip.");
                    renderStatus();
                });
            }
        });
    }

    private void verifyPhone() {
        host.setPhoneReady(false);
        runPhone("Checking the on-phone model…", LocalAutoEditEngine::hasModel, this::phoneVerified);
    }

    private void phoneVerified(boolean ready) {
        host.setPhoneReady(ready);
        phoneStatus.setText(ready ? "Verified model ready" : "Download the verified model to unlock editing.");
    }

    private void confirmPhoneInstall() {
        if (closed || phoneRunning || host.hostSelected()) return;
        new AlertDialog.Builder(host.dialogContext()).setTitle("Download face model?")
                .setMessage("Downloads about 230 KB from its official source and verifies the model. Your video stays on this device.")
                .setNegativeButton(android.R.string.cancel, null)
                .setPositiveButton("Download", (d, v) -> runPhone("Downloading and verifying…",
                        engine -> { engine.downloadModel(); return engine.hasModel(); }, this::phoneVerified)).show();
    }

    private void suggestPhone() {
        if (!suggest.isEnabled() || closed || host.hostSelected()) return;
        var clip = host.activeClip();
        MainActivity.EditSnapshot snapshot = host.editSnapshot();
        phoneProposal.removeAllViews();
        runPhone("Sampling local frames…", engine -> {
            if (!engine.hasModel()) throw new java.io.IOException("Download the on-phone face model first.");
            try { return new PhoneOutcome(engine.suggest(clip), ""); }
            catch (java.io.IOException failure) {
                // A valid model can produce no highlight; that must not lock normal editing.
                if (!engine.hasModel()) throw failure;
                return new PhoneOutcome(null, failure.getMessage());
            }
        }, outcome -> {
            if (outcome.suggestion() == null) {
                phoneStatus.setText(outcome.reason() == null ? "No highlight was found." : outcome.reason());
                return;
            }
            LocalAutoEditEngine.Suggestion range = outcome.suggestion();
            StudioApi.Edit original = snapshot.current();
            StudioApi.Edit proposal = new StudioApi.Edit(range.startMs(), range.endMs(), original.speed(), original.rotate(), original.mute());
            phoneStatus.setText("Highlight suggestion ready. Review it before changing your draft.");
            showProposal(phoneProposal, snapshot, proposal, false, phoneStatus);
        });
    }

    private record PhoneOutcome(LocalAutoEditEngine.Suggestion suggestion, String reason) {}
    private interface Request<T> { T perform(StudioApi api) throws Exception; }
    private <T> void run(Request<T> call, java.util.function.Consumer<T> accept) {
        if (closed || running || !host.hasHost()) return;
        StudioApi api = host.controlClient();
        active = api; running = true; renderStatus();
        host.controlExecutor().execute(() -> {
            try {
                T value = call.perform(api);
                ui.post(() -> {
                    if (closed || active != api) return;
                    active = null; running = false; checking = false; accept.accept(value); renderStatus();
                });
            } catch (Exception failure) {
                ui.post(() -> {
                    if (closed || active != api) return;
                    active = null; running = false;
                    if (checking) {
                        checking = false; capabilities = host.controlOffline(); host.updateReadiness(capabilities); host.hostInstalling(false);
                        models.removeAllViews();
                    }
                    notice.setText(MainActivity.problem(failure)); renderStatus();
                });
            }
        });
    }

    private record HostState(StudioApi.Control control, List<StudioApi.Model> models, boolean catalogFailed) {}

    private void refresh() {
        if (!host.hostSelected() || !host.hasHost() || running || closed) return;
        ui.removeCallbacks(poll);
        checking = true;
        run(api -> {
            StudioApi.Control control = StudioApi.Control.from(api.health());
            try { return new HostState(control, control.models() ? api.models() : java.util.Collections.emptyList(), false); }
            catch (Exception ignored) { return new HostState(control, java.util.Collections.emptyList(), true); }
        }, info -> {
            capabilities = info.control(); host.updateReadiness(capabilities);
            notice.setText(info.catalogFailed() ? "Host model catalog is temporarily unavailable." : "");
            renderModels(info.models());
            boolean downloading = info.models().stream().anyMatch(model -> "downloading".equals(model.status()));
            host.hostInstalling(downloading);
            if (downloading && ++pollCount < 80) ui.postDelayed(poll, 3000);
        });
    }

    private void renderModels(List<StudioApi.Model> entries) {
        models.removeAllViews();
        if (!capabilities.models()) return;
        LinearLayout block = host.card(14);
        block.addView(host.text("MODEL LIBRARY  /  HOST STORAGE", 11, MainActivity.VIOLET, true));
        if (entries.isEmpty()) host.add(block, host.text("No compatible models listed.", 13, MainActivity.SOFT, false), 5);
        for (StudioApi.Model model : entries) {
            String state = switch (model.status()) {
                case "ready" -> "Ready"; case "downloading" -> "Installing"; case "error" -> "Retry needed"; default -> "Not installed";
            };
            host.add(block, host.text(model.label(), 15, MainActivity.INK, true), 9);
            if ("downloading".equals(model.status()) && model.total() > 0)
                state += " · " + Math.round(100d * Math.min(model.done(), model.total()) / model.total()) + "%";
            host.add(block, host.text(state, 12, MainActivity.VIOLET, true), 2);
            if (!model.detail().isEmpty()) host.add(block, host.text(model.detail(), 12, MainActivity.SOFT, false), 2);
            if (capabilities.install() && ("missing".equals(model.status()) || "error".equals(model.status()))) {
                Button install = host.button("Install on host", false);
                install.setContentDescription("Install " + model.label() + " on host");
                install.setOnClickListener(v -> confirmInstall(model));
                host.add(block, install, 4);
            }
        }
        host.add(models, block, 0);
    }

    private void confirmInstall(StudioApi.Model model) {
        if (running || closed || capabilities == null || !capabilities.install()) return;
        new AlertDialog.Builder(host.dialogContext()).setTitle("Install on the host?")
                .setMessage("The host will download " + model.label() +
                        " from its configured catalog. The install can continue after you leave this screen.")
                .setNegativeButton(android.R.string.cancel, null)
                .setPositiveButton("Install", (dialog, which) -> {
                    pollCount = 0;
                    run(api -> { api.installModel(model.id()); return true; }, ok -> {
                        host.hostInstalling(true); notice.setText("Install requested. Checking the host…"); refresh();
                    });
                }).show();
    }

    private void ask() {
        if (!send.isEnabled() || running || closed || !host.hostSelected()) return;
        String question = prompt.getText().toString().trim();
        if (question.isEmpty()) { prompt.setError("Enter a question first."); return; }
        MainActivity.EditSnapshot snapshot = host.editSnapshot();
        prompt.setText("");
        append("YOU", question);
        notice.setText("The host is preparing a reply…");
        run(api -> api.chat(question, snapshot.duration(), snapshot.current()), response -> {
            notice.setText("");
            LinearLayout answer = append("HOST ASSISTANT", response.reply());
            if (response.proposal() != null) showProposal(answer, snapshot, response.proposal(), true, notice);
        });
    }

    private void showProposal(LinearLayout answer, MainActivity.EditSnapshot snapshot,
                              StudioApi.Edit proposal, boolean remote, TextView result) {
        String detail = String.format(java.util.Locale.ROOT, "%.2fs to %.2fs · %s× · %d° · %s",
                proposal.start() / 1000d, proposal.end() / 1000d, proposal.speed(), proposal.rotate(),
                proposal.mute() ? "muted" : "audio on");
        host.add(answer, host.text(detail, 13, MainActivity.VIOLET, true), 5);
        String lengths = String.format(java.util.Locale.ROOT, "Current %.2f s  →  Proposed %.2f s",
                cutSeconds(snapshot.current()), cutSeconds(proposal));
        host.add(answer, host.text(lengths, 13, MainActivity.SOFT, false), 3);
        LinearLayout decisions = host.row();
        Button apply = host.button("Apply edit", true), keep = host.button("Keep original", false);
        host.tool(decisions, apply, false); host.tool(decisions, keep, true); host.add(answer, decisions, 6);
        keep.setOnClickListener(v -> { decisions.setVisibility(View.GONE); result.setText("Original edit kept."); });
        apply.setOnClickListener(v -> {
            if (host.applyProposal(snapshot, proposal, remote)) {
                decisions.setVisibility(View.GONE); result.setText("Applied to this draft. No clip uploaded.");
            } else {
                apply.setEnabled(false); result.setText("The draft or rendering setup changed. Try again.");
            }
        });
    }

    private static double cutSeconds(StudioApi.Edit edit) {
        return ((edit.end() - edit.start()) / 1000d) / edit.speed();
    }

    private LinearLayout append(String person, String content) {
        LinearLayout bubble = host.card(10);
        bubble.addView(host.text(person, 10, MainActivity.VIOLET, true));
        TextView words = host.text(content, 14, MainActivity.INK, false);
        words.setTextIsSelectable(false);
        host.add(bubble, words, 4); host.add(messages, bubble, 7);
        if (++historyRows > 12) { messages.removeViewAt(0); historyRows--; }
        return bubble;
    }
}
