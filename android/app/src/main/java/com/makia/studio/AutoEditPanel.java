package com.makia.studio;

import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.net.Uri;
import android.os.Handler;
import android.os.Looper;
import android.os.ParcelFileDescriptor;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.Switch;
import android.widget.TextView;
import android.widget.VideoView;
import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.Locale;
import java.util.function.Consumer;

/** Guided client for a host-owned Auto Edit job. No work starts from polling. */
final class AutoEditPanel {
    private static final long PREVIEW_CAP = 48L * 1024 * 1024;
    private static final long PREVIEW_RESERVE = 24L * 1024 * 1024;
    private static final int[] LANGUAGE_LABELS = {
            R.string.auto_language_auto, R.string.auto_language_english, R.string.auto_language_persian};
    private static final String[] LANGUAGES = {"auto", "en", "fa"};
    private final MainActivity host;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final SharedPreferences checkpoint;
    private final Runnable poll = () -> refresh(false);
    private StudioApi.Control capability;
    private StudioApi.AutoJob job;
    private JSONObject review;
    private AutoOptionsForm.Schema schema;
    private JSONObject selectedOptions = new JSONObject();
    private StudioApi active;
    private AlertDialog dialog, previewDialog;
    private LinearLayout zone, actionZone;
    private TextView status, activityText, progressLabel;
    private ProgressBar progress;
    private File previewFile;
    private String visibleJob;
    private boolean running, closed, triedSchema, savingOutput;
    private int language, polls;
    private boolean captions = true, tighten, enhance, chapters, images, music;

    AutoEditPanel(MainActivity host) {
        this.host = host;
        checkpoint = host.getSharedPreferences("studio_auto_checkpoint", android.content.Context.MODE_PRIVATE);
    }

    void show(boolean check) {
        ScrollView scroll = new ScrollView(host);
        scroll.setFillViewport(false);
        LinearLayout body = host.column();
        body.setPadding(host.dp(18), host.dp(7), host.dp(18), host.dp(15));
        scroll.addView(body);
        LinearLayout lead = host.card(15);
        lead.addView(host.text("STUDIO HOST  /  GUIDED EDIT", 10, MainActivity.VIOLET, true));
        host.add(lead, host.text("Auto Edit", 27, MainActivity.INK, true), 4);
        status = host.text("", 13, MainActivity.SOFT, false);
        status.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        host.add(lead, status, 5);
        host.add(body, lead, 0);

        activityText = host.text("", 13, MainActivity.INK, false);
        activityText.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        host.add(body, activityText, 6);
        progress = new ProgressBar(host, null, android.R.attr.progressBarStyleHorizontal);
        progress.setMax(100);
        host.add(body, progress, 5, host.dp(5));
        progressLabel = host.text("", 11, MainActivity.SOFT, true);
        host.add(body, progressLabel, 2);
        zone = host.column(); host.add(body, zone, 8);
        actionZone = host.column(); host.add(body, actionZone, 6);
        dialog = new AlertDialog.Builder(host.dialogContext())
                .setView(scroll).setNegativeButton(android.R.string.cancel, null).create();
        dialog.setOnDismissListener(v -> close());
        dialog.show();
        dialog.getButton(AlertDialog.BUTTON_NEGATIVE).setText(R.string.auto_close);
        if (dialog.getWindow() != null)
            dialog.getWindow().addFlags(android.view.WindowManager.LayoutParams.FLAG_SECURE);

        capability = host.hostControl();
        visibleJob = resumeKey();
        render();
        if (check && visibleJob != null && hostMode()) refresh(true);
        else if (check && supported() && hostMode()) loadOptions(false);
    }

    void close() {
        if (closed) return;
        closed = true;
        ui.removeCallbacksAndMessages(null);
        if (active != null) active.cancel();
        if (savingOutput) android.widget.Toast.makeText(host, "Save stopped. Check the destination for an incomplete copy.", android.widget.Toast.LENGTH_LONG).show();
        if (previewDialog != null && previewDialog.isShowing()) previewDialog.dismiss();
        cleanPreview();
        if (dialog != null && dialog.isShowing()) dialog.dismiss();
    }

    private String resumeKey() {
        if (!host.hasHost() || !host.pairedOrigin().equals(checkpoint.getString("origin", ""))) return null;
        try { return StudioApi.checkedIdentifier(checkpoint.getString("job", null)); }
        catch (IOException invalid) { return null; }
    }

    private boolean supported() { return capability != null && capability.autoEdit(); }
    private boolean ready() { return supported() && capability.autoReady(); }
    private boolean hostMode() { return host.hostSelected() && host.hasHost(); }

    private void render() {
        zone.removeAllViews(); actionZone.removeAllViews();
        if (!host.hostSelected()) {
            setStatus("Auto Edit runs on Studio. On phone offers offline highlights and compatible local trims.");
            button(zone, "Switch to Studio host", true, () -> {
                host.selectPhone(false);
                if (!host.hostSelected()) return;
                visibleJob = resumeKey(); capability = host.hostControl(); render();
                if (visibleJob != null) refresh(true);
            });
            return;
        }
        if (!host.hasHost()) {
            setStatus("Pair your laptop or VPS to prepare an Auto Edit job.");
            button(zone, "Pair Studio host", true, () -> { close(); host.pair(); });
            return;
        }
        if (visibleJob == null) {
            if (!supported()) setStatus("This Studio host has not advertised the Auto Edit API.");
            else if (!ready()) setStatus("Studio Auto Edit needs a ready model and the host pipeline.");
            else setStatus("Set up the editing pass, then choose what the host should do.");
            if (supported()) setup();
            if (ready() && host.activeClip() == null)
                button(zone, "Import a video first", true, () -> { close(); host.pick(); });
            button(actionZone, "Check Studio readiness", false, this::checkCapability);
            if (!ready()) button(actionZone, "Open Studio model controls", false, () -> { close(); host.openControlRoom(); });
            return;
        }
        setStatus("Job on " + Uri.parse(host.pairedOrigin()).getAuthority() + " · host keeps running if you close this panel");
        if (job == null) {
            button(zone, "Check saved job", true, () -> refresh(true));
            button(actionZone, "Forget saved job", false, this::confirmForget);
            return;
        }
        LinearLayout card = host.card(14);
        card.addView(host.text(label(job.status()), 19, MainActivity.INK, true));
        if (!job.stage().isEmpty()) host.add(card, host.text(job.stage(), 12, MainActivity.VIOLET, true), 4);
        if (!job.message().isEmpty()) host.add(card, host.text(job.message(), 13, MainActivity.SOFT, false), 4);
        host.add(zone, card, 0);
        if ("prepared".equals(job.status())) {
            button(zone, "Start Auto Edit", true, () -> act("start"));
        }
        if (job.processing()) {
            button(zone, "Cancel host job", false, this::confirmCancel);
        }
        if (job.canRetry()) button(zone, "Retry host job", true, () -> act("retry"));
        if (job.canReview() || job.reviewing()) {
            if (review == null) button(zone, "Review edits", true, this::loadReview);
            else renderReview();
        }
        if ("completed".equals(job.status()) && !job.output().isEmpty()) {
            button(zone, "Save completed MP4", true, () -> {
                String id = job.id(), asset = job.output();
                close(); host.chooseAutoSave(id, asset);
            });
        }
        button(actionZone, "Refresh status", false, () -> refresh(true));
        if (!job.processing()) button(actionZone, "Forget job on this phone", false, this::confirmForget);
        if (!job.processing() && job.canDiscard()) button(actionZone, "Discard host job", false, this::confirmDiscard);
    }

    private void setup() {
        LinearLayout options = host.card(14);
        options.addView(host.text("01   /   OPTIONS", 11, MainActivity.VIOLET, true));
        host.add(options, host.text("The source is uploaded only when you tap Upload and prepare. Processing starts later, on your command.", 13, MainActivity.SOFT, false), 5);
        button(options, schema == null ? "Load Studio settings" :
                "Studio settings · " + selectedOptions.length() + " changed", false, this::openOptions);
        if (schema == null && triedSchema && !running) {
            Button lang = button(options, "Language · " + host.getString(LANGUAGE_LABELS[language]), false, this::chooseLanguage);
            lang.setContentDescription("Transcription language");
            switchRow(options, "Captions", captions, value -> captions = value);
            switchRow(options, "Tighten the cut", tighten, value -> tighten = value);
            switchRow(options, "Enhance video", enhance, value -> enhance = value);
            switchRow(options, "Generate chapters", chapters, value -> chapters = value);
            switchRow(options, "Add images", images, value -> images = value);
            switchRow(options, "Add music", music, value -> music = value);
        }
        host.add(zone, options, 0);
        if (host.activeClip() != null) {
            host.add(zone, host.text("Auto Edit supports up to 10 minutes, 4K, and 512 MiB.", 12, MainActivity.SOFT, false), 4);
            Button prepare = button(zone, "Upload and prepare", true, this::prepare);
            prepare.setEnabled(ready() && !running && (schema != null || triedSchema));
        }
    }

    private void openOptions() {
        if (schema != null) { showOptions(); return; }
        loadOptions(true);
    }

    private void loadOptions(boolean open) {
        run("Loading Studio settings…", api -> {
            try { return AutoOptionsForm.parse(api.autoOptions()); }
            catch (StudioApi.StatusFailure unavailable) {
                if (unavailable.code == 404) return null;
                throw unavailable;
            }
        }, fields -> {
            triedSchema = true; schema = fields; activityText.setText("");
            if (open && fields != null) showOptions();
        });
    }

    private void showOptions() {
        new AutoOptionsForm(host, schema, selectedOptions, value -> {
            selectedOptions = value; render();
        }).show();
    }

    private void chooseLanguage() {
        CharSequence[] labels = new CharSequence[LANGUAGE_LABELS.length];
        for (int i = 0; i < labels.length; i++) labels[i] = host.getString(LANGUAGE_LABELS[i]);
        new AlertDialog.Builder(host.dialogContext()).setTitle("Transcription language")
                .setSingleChoiceItems(labels, language, (choice, selected) -> {
                    language = selected; choice.dismiss(); render();
                }).setNegativeButton(android.R.string.cancel, null).show();
    }

    private void switchRow(LinearLayout card, String label, boolean checked, Consumer<Boolean> update) {
        Switch option = new Switch(host.dialogContext());
        option.setText(label); option.setChecked(checked); option.setMinimumHeight(host.dp(48));
        option.setEnabled(!running);
        option.setOnCheckedChangeListener((button, value) -> update.accept(value));
        host.add(card, option, 1);
    }

    private Button button(LinearLayout parent, String title, boolean primary, Runnable action) {
        Button button = host.button(title, primary);
        button.setEnabled(!running);
        button.setOnClickListener(v -> { if (!running && !closed) action.run(); });
        host.add(parent, button, 6);
        return button;
    }

    private void setStatus(String message) { status.setText(message); }

    private void checkCapability() {
        run("Checking Studio readiness…", api -> StudioApi.Control.from(api.health()), value -> {
            capability = value; host.updateReadiness(value); activityText.setText("");
            if (supported() && !triedSchema && schema == null) loadOptions(false);
        });
    }

    private void prepare() {
        if (!ready() || (!triedSchema && schema == null) || host.activeClip() == null || !host.engineSwitchAllowed()) return;
        MainActivity.AutoSource clip = host.autoSource();
        if (clip == null || !clip.canUpload()) {
            activityText.setText("Studio Auto Edit accepts clips up to 10 minutes, 4K and 512 MiB."); return;
        }
        StudioApi.AutoOptions fallback = new StudioApi.AutoOptions(LANGUAGES[language], captions, tighten, enhance, chapters, images, music);
        JSONObject settings = schema == null ? null : selectedOptions;
        run("Checking the Studio pipeline…", api -> {
            StudioApi.Control fresh = StudioApi.Control.from(api.health());
            if (!fresh.autoReady()) throw new PanelProblem("This server no longer has a ready Auto Edit pipeline.");
            try (InputStream in = host.getContentResolver().openInputStream(clip.uri())) {
                if (in == null) throw new IOException("The selected clip is no longer accessible.");
                JSONObject uploaded = api.upload(in, MainActivity.sourceExtension(clip.name(), host.getContentResolver().getType(clip.uri())), clip.size(), clip.limit(), bytes -> ui.post(() -> {
                    if (!closed) uploadProgress("Uploading source", bytes, clip.size());
                }));
                String path = uploaded.optString("file_path");
                return settings == null ? api.prepareAuto(path, fallback) : api.prepareAuto(path, settings);
            }
        }, prepared -> { review = null; acceptJob(prepared); });
    }

    private void act(String action) {
        if (visibleJob == null) return;
        String id = visibleJob;
        ui.removeCallbacks(poll);
        run("Sending request to Studio…", api -> api.autoAction(id, action), updated -> {
            if (!"export".equals(action)) review = null;
            polls = 0;
            acceptJob(updated);
        });
    }

    private void refresh(boolean manual) {
        if (visibleJob == null || running || closed || !hostMode()) return;
        String id = visibleJob;
        if (manual) polls = 0;
        ui.removeCallbacks(poll);
        run(manual ? "Checking job status…": "", api -> api.autoState(id), this::acceptJob);
    }

    private void acceptJob(StudioApi.AutoJob value) {
        job = value; visibleJob = value.id();
        checkpoint.edit().putString("origin", host.pairedOrigin()).putString("job", value.id()).apply();
        activityText.setText("");
        showProgress(value.progress(), value.processing());
        if (value.processing() && ++polls <= 240) ui.postDelayed(poll, 2200);
    }

    private String label(String state) {
        return switch (state) {
            case "prepared" -> "Ready to start"; case "queued" -> "Queued on Studio";
            case "running" -> "Studio is editing"; case "exporting" -> "Studio is exporting";
            case "review_ready" -> "Ready for review"; case "completed" -> "MP4 ready to save";
            case "cancelled" -> "Cancelled"; case "failed" -> "Studio could not finish"; default -> state;
        };
    }

    private void confirmCancel() {
        new AlertDialog.Builder(host.dialogContext()).setTitle("Cancel the Studio job?")
                .setMessage("This asks Studio to stop the current process. Closing Auto Edit only stops checking status.")
                .setNegativeButton(android.R.string.cancel, null)
                .setPositiveButton("Cancel job", (d, which) -> act("cancel")).show();
    }

    private void confirmDiscard() {
        if (job == null || !job.canDiscard() || job.processing()) return;
        String id = job.id();
        new AlertDialog.Builder(host.dialogContext()).setTitle("Discard this Studio job?")
                .setMessage("Studio will remove this job’s generated files and review data. The source upload and copies saved on your phone are not deleted. Save the MP4 first if you want to keep it.")
                .setNegativeButton(android.R.string.cancel, null)
                .setPositiveButton("Discard job", (d, which) -> run("Discarding the Studio job…", api -> {
                    api.discardAuto(id); return true;
                }, discarded -> {
                    forget();
                    activityText.setText(R.string.auto_discarded);
                })).show();
    }

    private void forget() {
        checkpoint.edit().clear().apply();
        job = null; visibleJob = null; review = null;
        activityText.setText(""); showProgress(-1, false); render();
    }

    private void confirmForget() {
        new AlertDialog.Builder(host.dialogContext()).setTitle("Forget the saved job on this phone?")
                .setMessage("This removes only the saved job reference in Makia. It does not delete server media.")
                .setNegativeButton(android.R.string.cancel, null)
                .setPositiveButton("Forget", (d, which) -> forget()).show();
    }

    private void loadReview() {
        String id = visibleJob;
        run("Opening Studio review…", api -> {
            JSONObject doc = api.autoReview(id);
            if (!id.equals(doc.optString("job_id"))) throw new PanelProblem("Studio returned the wrong job review.");
            return doc;
        }, document -> {
            review = document; activityText.setText("");
        });
    }

    private void renderReview() {
        LinearLayout block = host.card(14);
        block.addView(host.text("02   /   REVIEW", 11, MainActivity.VIOLET, true));
        String title = clipText(review.optString("title"), 120);
        if (!title.isEmpty()) host.add(block, host.text(title, 18, MainActivity.INK, true), 4);
        double seconds = review.optDouble("duration", 0);
        if (Double.isFinite(seconds) && seconds > 0 && seconds <= 21600)
            host.add(block, host.text(String.format(Locale.ROOT, "%.1f seconds", seconds), 12, MainActivity.SOFT, false), 3);
        String preview = "preview".equals(review.optString("preview_asset")) ? "preview" : null;
        if (preview != null) button(block, "Open edited preview", true, () -> preview(preview));
        boolean sourceTime = "source".equals(review.optString("time_base"));
        addReviewList(block, "Captions", review.optJSONArray("captions"),
                review.optInt("captions_total", 0), sourceTime);
        if (sourceTime) {
            addReviewList(block, "Cuts", review.optJSONArray("cuts"), review.optInt("cuts_total", 0), true);
            addReviewList(block, "Overlays", review.optJSONArray("overlays"), review.optInt("overlays_total", 0), true);
            addReviewList(block, "Review flags", review.optJSONArray("flags"), review.optInt("flags_total", 0), true);
        }
        host.add(block, host.text("Review is read-only. The preview shows the actual visual edits generated by Studio.", 12, MainActivity.SOFT, false), 5);
        host.add(zone, block, 6);
        if (job.canExport() && "review_ready".equals(job.status())) button(zone, "Export this reviewed edit", true, this::confirmExport);
    }

    private void addReviewList(LinearLayout block, String heading, JSONArray list, int reported, boolean sourceTime) {
        if (list == null || list.length() == 0) return;
        int shown = Math.min(80, list.length());
        int total = Math.max(shown, Math.min(10000, reported));
        String count = total == shown ? String.valueOf(shown) : shown + " of " + total;
        button(block, heading + " · " + count, false, () -> {
            ScrollView scroller = new ScrollView(host);
            LinearLayout rows = host.column(); rows.setPadding(host.dp(19), 0, host.dp(19), host.dp(14));
            if (sourceTime) host.add(rows, host.text("Timestamps refer to the source clip, not the edited preview.", 12, MainActivity.SOFT, false), 0);
            for (int i = 0; i < shown; i++) {
                JSONObject item = list.optJSONObject(i);
                if (item == null) continue;
                double from = item.optDouble("start", item.optDouble("t", -1)), to = item.optDouble("end", -1);
                String text = clipText(item.optString("text", item.optString("label", item.optString("kind", ""))), 360);
                if (from >= 0 && from <= 21600 && Double.isFinite(from)) {
                    String times = to > from && to <= 21600
                            ? String.format(Locale.ROOT, "%.2f s  –  %.2f s", from, to)
                            : String.format(Locale.ROOT, "%.2f s", from);
                    host.add(rows, host.text(times, 12, MainActivity.VIOLET, true), 9);
                }
                if (!text.isEmpty()) host.add(rows, host.text(text, 15, MainActivity.INK, false), 3);
            }
            scroller.addView(rows);
            new AlertDialog.Builder(host.dialogContext()).setTitle(heading).setView(scroller)
                    .setNegativeButton(R.string.auto_close, null).show();
        });
    }

    private void confirmExport() {
        if (review == null || job == null || !job.canExport()) return;
        new AlertDialog.Builder(host.dialogContext()).setTitle("Export this reviewed edit?")
                .setMessage("Studio will make the reviewed MP4 available to save. This does not overwrite your source.")
                .setNegativeButton(android.R.string.cancel, null)
                .setPositiveButton("Export", (d, which) -> act("export")).show();
    }

    private void preview(String asset) {
        String id = visibleJob;
        run("Downloading a temporary preview…", api -> {
            File file = File.createTempFile("studio-auto-preview-", ".mp4", host.getCacheDir());
            boolean complete = false;
            try (OutputStream out = new FileOutputStream(file)) {
                long cap = Math.min(PREVIEW_CAP, file.getUsableSpace() - PREVIEW_RESERVE);
                if (cap < 65536) throw new PanelProblem("Not enough free space to preview this edit.");
                if (api.autoAsset(id, asset, out, -1, cap, null) < 8)
                    throw new PanelProblem("Studio returned an empty preview.");
                out.flush(); complete = true; return file;
            } finally { if (!complete) file.delete(); }
        }, this::showPreview);
    }

    private void showPreview(File file) {
        previewFile = file; activityText.setText("");
        VideoView video = new VideoView(host);
        video.setLayoutParams(new ViewGroup.LayoutParams(-1, host.dp(290)));
        android.widget.MediaController player = new android.widget.MediaController(host);
        player.setAnchorView(video);
        video.setMediaController(player);
        video.setOnErrorListener((mp, what, extra) -> { activityText.setText("Android could not play this Studio preview."); return true; });
        video.setVideoPath(file.getAbsolutePath());
        previewDialog = new AlertDialog.Builder(host.dialogContext()).setTitle("Edited preview").setView(video)
                .setNegativeButton(R.string.auto_close, null).create();
        previewDialog.setOnDismissListener(d -> { video.stopPlayback(); cleanPreview(); });
        previewDialog.show();
        if (previewDialog.getWindow() != null)
            previewDialog.getWindow().addFlags(android.view.WindowManager.LayoutParams.FLAG_SECURE);
    }

    private void cleanPreview() {
        File file = previewFile; previewFile = null;
        if (file != null) file.delete();
    }

    void save(String id, String asset, Uri target) {
        if (!hostMode() || visibleJob == null || !visibleJob.equals(id) || target == null) return;
        if (!"output".equals(asset)) return;
        savingOutput = true;
        run("Saving Studio MP4…", api -> {
            ParcelFileDescriptor descriptor = host.getContentResolver().openFileDescriptor(target, "wt");
            if (descriptor == null) throw new IOException("Android could not open the chosen output.");
            try (OutputStream out = new ParcelFileDescriptor.AutoCloseOutputStream(descriptor)) {
                long cap = host.safeDiskBudget(descriptor);
                if (cap <= 0) throw new IOException("Not enough free space to save the Studio MP4.");
                long count = api.autoAsset(id, asset, out, -1, cap, null);
                if (count <= 8) throw new PanelProblem("Studio returned an incomplete MP4.");
                out.flush();
            }
            return true;
        }, saved -> {
            savingOutput = false;
            activityText.setText("Studio MP4 saved to the selected destination."); showProgress(100, false);
        });
    }

    private void uploadProgress(String note, long done, long total) {
        activityText.setText(note + " · " + (done / (1024 * 1024)) + " MiB");
        showProgress(total > 0 ? (int) Math.min(100, Math.round(100d * done / total)) : -1, true);
    }

    private void showProgress(int value, boolean active) {
        boolean motion = android.animation.ValueAnimator.areAnimatorsEnabled();
        progress.setIndeterminate(active && value < 0 && motion);
        progress.setVisibility(value >= 0 || active && motion ? View.VISIBLE : View.GONE);
        if (value >= 0) progress.setProgress(value, motion);
        progressLabel.setText(value < 0 ? "" : host.getString(R.string.auto_percent, value));
    }

    private static final class PanelProblem extends IOException {
        PanelProblem(String message) { super(message); }
    }

    private interface Work<T> { T call(StudioApi api) throws Exception; }
    private <T> void run(String pending, Work<T> task, Consumer<T> result) {
        if (!hostMode() || running || closed) return;
        StudioApi api = host.controlClient();
        running = true; active = api; render();
        if (!pending.isEmpty()) activityText.setText(pending);
        host.controlExecutor().execute(() -> {
            try {
                T value = task.call(api);
                ui.post(() -> {
                    if (closed || active != api) {
                        if (value instanceof File file) file.delete();
                        return;
                    }
                    active = null; running = false;
                    result.accept(value); render();
                });
            } catch (Exception failure) {
                ui.post(() -> {
                    if (closed || active != api) return;
                    active = null; running = false; savingOutput = false;
                    String safe = failure instanceof PanelProblem ? clipText(failure.getMessage(), 240) : "";
                    String message = safe.isEmpty() ? MainActivity.problem(failure) : safe;
                    if ("Saving Studio MP4…".equals(pending)) message += " Check the destination for an incomplete copy.";
                    activityText.setText(message);
                    showProgress(-1, false); render();
                });
            }
        });
    }

    private static String clipText(String source, int max) {
        if (source == null || source.isEmpty()) return "";
        return source.length() > max ? source.substring(0, max) : source;
    }
}
