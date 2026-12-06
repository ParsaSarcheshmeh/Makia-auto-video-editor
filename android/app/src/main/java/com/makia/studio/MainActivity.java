package com.makia.studio;

import android.animation.ValueAnimator;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.content.res.ColorStateList;
import android.content.res.Configuration;
import android.view.ContextThemeWrapper;
import android.view.ViewGroup;
import android.media.MediaMetadataRetriever;
import android.media.MediaPlayer;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.ParcelFileDescriptor;
import android.system.Os;
import android.system.OsConstants;
import android.system.StructStatVfs;
import android.provider.OpenableColumns;
import android.text.InputType;
import android.view.Gravity;
import android.view.View;
import android.view.WindowInsets;
import android.view.animation.DecelerateInterpolator;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;
import com.google.zxing.integration.android.IntentIntegrator;
import com.google.zxing.integration.android.IntentResult;
import android.widget.Toast;
import android.widget.VideoView;

import org.json.JSONObject;
import java.io.IOException;
import java.io.File;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class MainActivity extends Activity {
    static final int INK = 0, SOFT = 1, LIME = 2, VIOLET = 3;
    private static final int[] APPEARANCE_LABELS = {R.string.studio_system, R.string.studio_light, R.string.studio_dark};
    private StudioAppearance.Mode appearance;
    private boolean wallpaperColors;
    private StudioAppearance.Colors colors;
    private FrameLayout frame;
    private MotionArtwork artwork;
    private Button appearanceButton, clearDraftButton, roomButton, qualityButton, autoButton;
    private int qualityIndex;
    private static final String[] QUALITIES = {"Original size", "Balanced", "Compact"};
    private static final String[] COMPRESSION = {"", "balanced", "compact"};
    private StudioApi.Control remoteControl;
    private ControlRoom controlRoom;
    private AutoEditPanel autoPanel;
    private AutoSave autoSave;
    private record AutoSave(String origin, String job, String asset) {}
    private final ExecutorService controlIo = Executors.newSingleThreadExecutor();
    private final ExecutorService phoneIo = Executors.newSingleThreadExecutor();
    private TextView engineGate;
    private boolean phoneSelected, phoneReady, hostInstalling;
    private int hostEpoch;
    private TextView draftState;
    private SharedPreferences draftPrefs;
    private Uri draftGrant;
    private boolean draftUnavailable, reopenedDraft;
    private final Runnable draftWrite = this::persistDraft;

    private static final int PICK = 10, SAVE = 11, LOCAL_SAVE = 12, AUTO_SAVE = 13;
    private static final long MAX_UPLOAD = 1024L * 1024 * 1024;
    private static final long MIN_SPAN = 50;
    private static final float[] SPEEDS = {.5f, 1f, 1.5f, 2f};
    private static final String[] MODES = {"Provider", "VPS", "Home laptop"};
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private final ExecutorService previews = Executors.newSingleThreadExecutor();
    private LinearLayout content, empty, editor, output;
    private FrameLayout stage;
    private TextView nodeName, nodeDetail, state, clipName, clipMeta, range, progressLabel, resultInfo;
    private Button export, pick, toggle, muteButton, turnButton, speedButton, stop, save, fullButton;
    private VideoView video;
    private MediaPlayer player;
    private TrimTimeline timeline;
    private SeekBar inBar, outBar;
    private ProgressBar meter;
    private boolean syncing, busy, connected, saving, destroyed, fullUi;
    private int mode = 2, generation, speedIndex = 1, rotation;
    private volatile int mediaGen;
    private long duration, trimIn, trimOut, uploadedSize = -1L, outputSize = -1L, uploadLimit = MAX_UPLOAD;
    private long resume;
    private boolean mute;
    private Uri mediaUri;
    private String fileName, uploadedPath, outputPath, outputName, address = "", token = "", pin = "";
    /** What a scanned QR code carried, until the pairing form has been filled in. */
    private String scannedAddress, scannedToken, scannedPin;
    private StudioApi working;
    private java.util.concurrent.Future<?> localWork;
    private PendingLocal pendingLocal;
    private record PendingLocal(Uri clip, EditSnapshot edit, LocalTrimExporter.Plan plan) {}
    private SharedPreferences prefs;
    private PairVault pairVault;

    @Override public void onCreate(Bundle bundle) {
        super.onCreate(bundle);
        prefs = getSharedPreferences("studio_endpoint_addresses", MODE_PRIVATE);
        pairVault = new PairVault(getSharedPreferences("studio_pairing", MODE_PRIVATE));
        draftPrefs = getSharedPreferences(LocalDraft.PREFS, MODE_PRIVATE);
        var appearancePrefs = getSharedPreferences("studio_appearance", MODE_PRIVATE);
        appearance = StudioAppearance.Mode.read(appearancePrefs.getString("mode", "SYSTEM"));
        // Earlier previews stored SYSTEM only when the user explicitly selected "Material You / System".
        wallpaperColors = appearancePrefs.getBoolean("wallpaper_colors",
                appearancePrefs.contains("mode") && appearance == StudioAppearance.Mode.SYSTEM);
        if (!appearancePrefs.contains("wallpaper_colors"))
            appearancePrefs.edit().putBoolean("wallpaper_colors", wallpaperColors).apply();
        colors = StudioAppearance.resolve(this, appearance, wallpaperColors);
        if (bundle != null) {
            mode = Math.max(0, Math.min(MODES.length - 1, bundle.getInt("mode", 2)));
            String previousUri = bundle.getString("clip");
            mediaUri = LocalDraft.source(previousUri);
            fileName = bundle.getString("name");
            trimIn = bundle.getLong("in");
            trimOut = bundle.getLong("out");
            mute = bundle.getBoolean("mute");
            speedIndex = bundle.getInt("speed", 1);
            rotation = bundle.getInt("rotation");
            resume = bundle.getLong("resume");
        }
        LocalDraft draft = LocalDraft.read(draftPrefs);
        if (draft != null) {
            if (hasReadGrant(draft.uri())) {
                draftGrant = draft.uri();
                if (mediaUri == null || draft.uri().equals(mediaUri)) {
                    reopenedDraft = true;
                    if (mediaUri == null) {
                        mediaUri = draft.uri();
                        trimIn = draft.start(); trimOut = draft.end(); resume = draft.playhead();
                        mute = draft.mute(); speedIndex = draft.speed(); rotation = draft.rotate();
                    }
                }
            } else if (mediaUri == null || draft.uri().equals(mediaUri)) {
                mediaUri = null;
                draftUnavailable = true;
            }
        }
        speedIndex = Math.max(0, Math.min(SPEEDS.length - 1, speedIndex));
        build();
        if (mediaUri != null) loadPreview(true);
        updateConnection(); refreshDraftState();
        restorePairing();
        controlIo.execute(this::pruneAutoPreviews);
    }

    @Override public void onSaveInstanceState(Bundle b) {
        super.onSaveInstanceState(b); b.putInt("mode", mode);
        if (mediaUri != null) b.putString("clip", mediaUri.toString());
        b.putString("name", fileName); b.putLong("in", trimIn); b.putLong("out", trimOut);
        b.putBoolean("mute", mute); b.putInt("speed", speedIndex); b.putInt("rotation", rotation);
        b.putLong("resume", video == null || player == null ? resume : video.getCurrentPosition());
    }

    private void build() {
        frame = new FrameLayout(this);
        frame.setBackgroundColor(colors.background());
        frame.setOnApplyWindowInsetsListener((v, insets) -> {
            if (Build.VERSION.SDK_INT >= 30) {
                android.graphics.Insets px = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
                frame.setPadding(px.left, px.top, px.right, px.bottom);
            } else {
                frame.setPadding(insets.getSystemWindowInsetLeft(), insets.getSystemWindowInsetTop(),
                        insets.getSystemWindowInsetRight(), insets.getSystemWindowInsetBottom());
            }
            return insets;
        });

        ScrollView scroller = new ScrollView(this);
        scroller.setFillViewport(true); scroller.setClipToPadding(false);
        scroller.setVerticalScrollBarEnabled(false);
        frame.addView(scroller, new FrameLayout.LayoutParams(-1, -1));
        content = column();
        content.setPadding(dp(19), dp(12), dp(19), dp(24));
        scroller.addView(content, new ScrollView.LayoutParams(-1, -2));

        LinearLayout mast = row();
        LinearLayout markWords = column();
        TextView kicker = text(getString(R.string.studio_header_kicker), 10, VIOLET, true);
        TextView title = text(getString(R.string.app_name), 30, INK, true);
        title.setLetterSpacing(-.055f);
        LinearLayout brand = row();
        android.widget.ImageView mark = new android.widget.ImageView(this);
        mark.setId(R.id.studio_brand_mark);
        mark.setImageResource(R.drawable.studio_icon);
        mark.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO);
        brand.addView(mark, new LinearLayout.LayoutParams(dp(21), dp(21)));
        LinearLayout.LayoutParams label = new LinearLayout.LayoutParams(-2, -2);
        label.setMarginStart(dp(7));
        brand.addView(kicker, label);
        markWords.addView(brand); markWords.addView(title);
        mast.addView(markWords, new LinearLayout.LayoutParams(0, -2, 1));
        Button link = button("Connect computer", false);
        link.setContentDescription("Connect your computer"); link.setOnClickListener(v -> pair());
        mast.addView(link, new LinearLayout.LayoutParams(-2, dp(48)));
        add(content, mast, 0);
        add(content, text("Watch a shared video, trim a clip, or let Auto Edit do it all.", 13, SOFT, false), 2);
        LinearLayout look = row();
        appearanceButton = button(getString(R.string.studio_appearance), false);
        appearanceButton.setOnClickListener(v -> showAppearance());
        look.addView(appearanceButton);
        roomButton = button("Control room", false);
        roomButton.setOnClickListener(v -> openControlRoom());
        LinearLayout.LayoutParams roomSpace = new LinearLayout.LayoutParams(-2, -2);
        roomSpace.setMarginStart(dp(8)); look.addView(roomButton, roomSpace);
        add(content, look, 5);

        // The simple-user front door: both of these work without pairing a token. Pairing (the card below) is
        // only needed to render from this screen's trim tools; anything can always be opened in a browser.
        LinearLayout startHere = card(14);
        startHere.addView(text("START HERE — NO PAIRING NEEDED", 11, VIOLET, true));
        add(startHere, text("Watch a video someone shared, or open the full editor in your browser.", 13, SOFT, false), 5);
        Button watchShared = button("▶  Watch a shared video", true);
        watchShared.setOnClickListener(v -> openSharedLink());
        add(startHere, watchShared, 10, dp(54));
        Button openBrowser = button("Open Makia in my browser", false);
        openBrowser.setOnClickListener(v -> openBrowserStudio());
        add(startHere, openBrowser, 8, dp(54));
        add(content, startHere, 14);

        LinearLayout node = card(14);
        LinearLayout labels = row();
        nodeName = text("YOUR COMPUTER — OPTIONAL", 11, VIOLET, true);
        state = text("●  NOT PAIRED", 10, SOFT, true);
        labels.addView(nodeName, new LinearLayout.LayoutParams(0, -2, 1)); labels.addView(state);
        node.addView(labels);
        nodeDetail = text("Not connected — tap to scan the QR code on your computer", 14, INK, false);
        add(node, nodeDetail, 5); add(content, node, 17);
        fullButton = button("Open the full studio ↗", false);
        fullButton.setOnClickListener(v -> openFullStudio());
        fullButton.setVisibility(View.GONE);
        add(content, fullButton, 0);
        node.setContentDescription("Connect your computer"); node.setOnClickListener(v -> pair());
        node.setFocusable(true);

        engineGate = text("", 12, VIOLET, true);
        engineGate.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        engineGate.setOnClickListener(v -> openControlRoom());
        engineGate.setFocusable(true); engineGate.setMinimumHeight(dp(32));
        add(content, engineGate, 5);
        autoButton = button("Auto Edit on Studio", false);
        autoButton.setOnClickListener(v -> openAutoEdit(true));
        add(content, autoButton, 5);

        stage = new FrameLayout(this);
        stage.setBackground(shape(0xFF100F15, colors.stroke(), 20));
        stage.setClipToOutline(true);
        empty = column(); empty.setGravity(Gravity.CENTER_VERTICAL);
        empty.setPadding(dp(18), dp(12), dp(16), dp(12));
        artwork = new MotionArtwork(this);
        stage.addView(artwork, new FrameLayout.LayoutParams(-1, -1));
        empty.addView(text("YOUR VIDEO", 10, VIOLET, true));
        add(empty, text("Pick a video to trim", 27, INK, true), 5);
        add(empty, text("Tap Import video below. Nothing is uploaded until you render.", 12, SOFT, false), 7);
        stage.addView(empty, new FrameLayout.LayoutParams(-1, -1));

        video = new VideoView(this);
        FrameLayout.LayoutParams vp = new FrameLayout.LayoutParams(-1, -1, Gravity.CENTER);
        stage.addView(video, vp);
        video.setVisibility(View.GONE);
        video.setContentDescription("Local source preview");
        video.setOnPreparedListener(p -> {
            player = p;
            applyPreview();
            if (resume > 0) video.seekTo((int) Math.min(Integer.MAX_VALUE, resume));
        });
        video.setOnErrorListener((p, w, e) -> {
            player = null; updatePlay();
            toast("Android cannot preview this codec. You can still trim and render it on the server.");
            return true;
        });
        video.setOnCompletionListener(p -> { video.seekTo((int) trimIn); timeline.playhead = trimIn; timeline.invalidate(); updatePlay(); });
        add(content, stage, 16, dp(205));

        LinearLayout importRow = row();
        pick = button(getString(R.string.studio_import_video), true); pick.setOnClickListener(v -> pick());
        importRow.addView(pick, new LinearLayout.LayoutParams(0, dp(52), 1));
        toggle = button("▶  Play", false); toggle.setOnClickListener(v -> togglePreview());
        LinearLayout.LayoutParams secondary = new LinearLayout.LayoutParams(-2, dp(52));
        secondary.leftMargin = dp(8); importRow.addView(toggle, secondary);
        toggle.setVisibility(View.GONE);
        add(content, importRow, 10);
        LinearLayout draftRow = row();
        draftState = text("", 12, SOFT, false);
        draftState.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        draftRow.addView(draftState, new LinearLayout.LayoutParams(0, -2, 1));
        clearDraftButton = button(getString(R.string.studio_draft_clear), false);
        clearDraftButton.setOnClickListener(v -> confirmClearDraft());
        draftRow.addView(clearDraftButton);
        add(content, draftRow, 4);

        editor = card(13);
        LinearLayout trackTitle = row();
        clipName = text("TRIM YOUR VIDEO", 11, VIOLET, true);
        range = text("00:00 — 00:00", 11, LIME, true); range.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        trackTitle.addView(clipName, new LinearLayout.LayoutParams(0, -2, 1)); trackTitle.addView(range);
        editor.addView(trackTitle);
        clipMeta = text("", 13, INK, false); clipMeta.setSingleLine(true); clipMeta.setEllipsize(android.text.TextUtils.TruncateAt.END);
        add(editor, clipMeta, 5);
        timeline = new TrimTimeline(this);
        timeline.change = (ms, handle) -> changeTime(ms, handle);
        add(editor, timeline, 8, dp(101));
        add(editor, text("Drag either handle to trim. Tap the strip to seek.", 11, SOFT, false), 4);
        inBar = slider("Trim start", 1);
        outBar = slider("Trim end", 2);
        LinearLayout fine = row();
        LinearLayout in = column(); in.addView(text("IN", 10, SOFT, true)); in.addView(inBar, new LinearLayout.LayoutParams(-1, dp(45)));
        LinearLayout out = column(); out.addView(text("OUT", 10, SOFT, true)); out.addView(outBar, new LinearLayout.LayoutParams(-1, dp(45)));
        fine.addView(in, new LinearLayout.LayoutParams(0, -2, 1)); fine.addView(out, new LinearLayout.LayoutParams(0, -2, 1));
        add(editor, fine, 8);
        LinearLayout tools = row();
        muteButton = button("Audio on", false); muteButton.setOnClickListener(v -> { if (!editingReady() || busy || saving) return; mute = !mute; applyPreview(); updateToolLabels(); scheduleDraft(); pulse(v); });
        speedButton = button("1× speed", false); speedButton.setOnClickListener(v -> { if (!editingReady() || busy || saving) return; speedIndex = (speedIndex + 1) % SPEEDS.length; applyPreview(); updateToolLabels(); scheduleDraft(); pulse(v); });
        turnButton = button("Rotate 0°", false); turnButton.setOnClickListener(v -> { if (!editingReady() || busy || saving) return; rotation = (rotation + 90) % 360; applyPreview(); updateToolLabels(); scheduleDraft(); pulse(v); });
        tool(tools, muteButton, false); tool(tools, speedButton, true); tool(tools, turnButton, true);
        add(editor, tools, 4);
        add(content, editor, 12); editor.setVisibility(View.GONE);

        output = card(14);
        output.addView(text("FINISH", 11, VIOLET, true));
        progressLabel = text("Connect your computer above, then render your cut here.", 13, SOFT, false);
        add(output, progressLabel, 5);
        qualityButton = button("Output quality · Original size", false);
        qualityButton.setOnClickListener(v -> pickQuality());
        add(output, qualityButton, 6);
        meter = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        meter.setMax(100); meter.setProgressTintList(ColorStateList.valueOf(colors.action()));
        add(output, meter, 8, dp(8)); meter.setVisibility(View.GONE);
        LinearLayout actions = row();
        export = button("Render MP4  ↗", true); export.setOnClickListener(v -> export());
        actions.addView(export, new LinearLayout.LayoutParams(0, dp(52), 1));
        stop = button("Stop waiting", false); stop.setOnClickListener(v -> cancelWork());
        LinearLayout.LayoutParams wait = new LinearLayout.LayoutParams(-2, dp(52)); wait.leftMargin = dp(8);
        actions.addView(stop, wait); stop.setVisibility(View.GONE);
        add(output, actions, 10);
        resultInfo = text("", 12, SOFT, false); resultInfo.setVisibility(View.GONE); add(output, resultInfo, 6);
        save = button("↓  Save MP4 to phone", false); save.setOnClickListener(v -> save());
        add(output, save, 8, dp(49)); save.setVisibility(View.GONE);
        add(content, output, 12); output.setVisibility(View.GONE);

        setContentView(frame);
        frame.requestApplyInsets();
        applyAppearance();
        animateIn(mast, 0); animateIn(node, 20); animateIn(stage, 45);
        fromPairLink(getIntent());
    }

    /**
     * A QR code from the desktop's Share tab (`makia://pair?o=<https origin>&t=<token>`): fill the pair form in and open
     * it, so the phone never types the 64-character token. Any other link is ignored, and a bad one says so instead of
     * leaving the form half filled.
     */
    private void fromPairLink(android.content.Intent intent) {
        android.net.Uri link = intent == null ? null : intent.getData();
        if (link == null || !"makia".equals(link.getScheme()) || !"pair".equals(link.getHost())) return;
        try {
            PairLink code = PairLink.parse(link.toString());
            scannedAddress = code.origin;
            scannedToken = code.token;
            scannedPin = code.pin;
        } catch (IllegalArgumentException bad) {
            toast(bad.getMessage());
            return;
        }
        pair();
    }

    /** Opens the desktop editor in a WebView, using a one-time session cookie instead of keeping the token in the page. */
    /** One place where a verified pairing becomes the live connection: the pair dialog and the launch restore. */
    private void applyPaired(int pairedMode, String pairedAddress, String pairedToken, String pairedPin,
                             long max, boolean full, StudioApi.Control control) {
        mode = Math.max(0, Math.min(MODES.length - 1, pairedMode));
        address = pairedAddress;
        token = pairedToken;
        pin = pairedPin == null ? "" : pairedPin;
        uploadLimit = max > 0 ? Math.min(max, MAX_UPLOAD) : MAX_UPLOAD;
        connected = true;
        hostEpoch++;
        hostInstalling = false;
        qualityIndex = 0;
        remoteControl = control;
        fullUi = full;
        prefs.edit().putString("address_" + mode, address).apply();
    }

    /** Reconnect to the remembered computer so Android killing the app does not force re-typing the token. */
    private void restorePairing() {
        if (pairVault == null) return;
        String[] saved = pairVault.load();
        if (saved == null) return;
        int savedMode = 2;
        try {
            savedMode = Integer.parseInt(saved[2]);
        } catch (RuntimeException ignored) {
        }
        final int restoreMode = Math.max(0, Math.min(MODES.length - 1, savedMode));
        final String restoreAddress = saved[0];
        final String restoreToken = saved[1];
        final String restorePin = saved.length > 3 ? saved[3] : "";
        address = restoreAddress;
        token = restoreToken;
        pin = restorePin;
        mode = restoreMode;
        io.execute(() -> {
            try {
                StudioApi api = new StudioApi(new Endpoint(restoreAddress), restoreToken, restorePin);
                JSONObject health = api.health();
                long max = health.optLong("max_upload_bytes", MAX_UPLOAD);
                boolean full = health.optBoolean("full_ui", false);
                StudioApi.Control control = StudioApi.Control.from(health);
                ui.post(() -> {
                    if (destroyed || !restoreAddress.equals(address) || !restoreToken.equals(token)) return;
                    applyPaired(restoreMode, restoreAddress, restoreToken, restorePin, max, full, control);
                    updateConnection();
                });
            } catch (Exception ignored) {
                // Unreachable or no longer trusted: stay unconnected, keep the address for the form.
            }
        });
    }

    /** Opens a URL in the phone's own browser — how the studio is meant to be used without this app. */
    private void openExternal(String url) {
        try {
            startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(url)));
        } catch (android.content.ActivityNotFoundException unsupported) {
            toast("No browser found on this device.");
        }
    }

    /**
     * A pasted studio or share address, made openable: a bare `192.168.1.5:8000` gets http:// in front of it,
     * http/https and a real host are required, and anything else is refused in plain words. This path never
     * carries the pairing token — it is for browsers, which is why plain http on the home network is fine here
     * while the token API above stays https-only.
     */
    static String browserUrl(String raw) {
        String value = raw == null ? "" : raw.trim();
        if (value.isEmpty()) throw new IllegalArgumentException("Paste a link first.");
        if (!value.contains("://")) value = "http://" + value;
        java.net.URI uri;
        try {
            uri = java.net.URI.create(value);
        } catch (IllegalArgumentException bad) {
            throw new IllegalArgumentException("That does not look like a link. Paste the whole address, e.g. http://192.168.1.5:8000");
        }
        String scheme = uri.getScheme();
        if (scheme == null || !("http".equalsIgnoreCase(scheme) || "https".equalsIgnoreCase(scheme)) || uri.getHost() == null)
            throw new IllegalArgumentException("That does not look like a link. Paste the whole address, e.g. http://192.168.1.5:8000");
        return value;
    }

    private void openSharedLink() {
        if (busy || saving) { toast("Finish or stop the current transfer first."); return; }
        LinearLayout form = column(); form.setPadding(dp(18), dp(8), dp(18), 0);
        form.addView(text("Paste a link someone sent you — a shared video, or the studio address. It opens in your browser: no pairing, no account.", 13, SOFT, false));
        EditText link = edit("http://192.168.1.5:8000/watch/…", false);
        add(form, link, 12);
        TextView notice = text("The link works on the same Wi-Fi as the computer that made it.", 12, SOFT, false);
        add(form, notice, 11);
        AlertDialog box = new AlertDialog.Builder(dialogContext()).setTitle("Watch a shared video").setView(form)
                .setNegativeButton("Cancel", null).setPositiveButton("Open in browser", null).create();
        box.show();
        box.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v -> {
            try {
                String url = browserUrl(link.getText().toString());
                box.dismiss();
                openExternal(url);
            } catch (IllegalArgumentException invalid) {
                notice.setText(invalid.getMessage());
                notice.setTextColor(errorColor());
            }
        });
    }

    private void openBrowserStudio() {
        if (busy || saving) { toast("Finish or stop the current transfer first."); return; }
        LinearLayout form = column(); form.setPadding(dp(18), dp(8), dp(18), 0);
        form.addView(text("Open the full Makia editor in your phone's browser. The address is on your computer under Share → Home Wi-Fi.", 13, SOFT, false));
        EditText addressField = edit("http://192.168.1.5:8000", false);
        addressField.setText(prefs.getString("browser_address", ""));
        add(form, addressField, 12);
        TextView notice = text("No pairing code needed. On home Wi-Fi the studio may ask for the family PIN.", 12, SOFT, false);
        add(form, notice, 11);
        AlertDialog box = new AlertDialog.Builder(dialogContext()).setTitle("Makia in my browser").setView(form)
                .setNegativeButton("Cancel", null).setPositiveButton("Open in browser", null).create();
        box.show();
        box.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v -> {
            try {
                String url = browserUrl(addressField.getText().toString());
                prefs.edit().putString("browser_address", url).apply();
                box.dismiss();
                openExternal(url);
            } catch (IllegalArgumentException invalid) {
                notice.setText(invalid.getMessage());
                notice.setTextColor(errorColor());
            }
        });
    }

    private int errorColor() {
        return colors.dark() ? 0xFFF87171 : 0xFFB91C1C;
    }

    @Override protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        fromPairLink(intent);
    }

    private void openFullStudio() {
        if (!connected || !fullUi || busy || saving) return;
        StudioApi api = new StudioApi(new Endpoint(address), token, pin);
        toast("Opening the studio…");
        io.execute(() -> {
            try {
                String cookie = api.sessionCookie();
                ui.post(() -> {
                    if (destroyed) return;
                    Intent intent = new Intent(this, WebActivity.class);
                    intent.putExtra(WebActivity.ORIGIN, address);
                    intent.putExtra(WebActivity.COOKIE, cookie);
                    intent.putExtra(WebActivity.PIN, pin);
                    startActivity(intent);
                });
            } catch (Exception failure) {
                ui.post(() -> { if (!destroyed) toast(problem(failure)); });
            }
        });
    }

    private void openAutoEdit(boolean check) {
        if (autoPanel != null) autoPanel.close();
        if (controlRoom != null) controlRoom.close();
        autoPanel = new AutoEditPanel(this); autoPanel.show(check);
    }

    record AutoSource(Uri uri, String name, long size, long limit, long duration) {
        boolean canUpload() { return size <= limit && duration <= 600_000; }
    }

    AutoSource autoSource() {
        return mediaUri == null ? null :
                new AutoSource(mediaUri, fileName, uploadedSize, Math.min(uploadLimit, 512L * 1024 * 1024), duration);
    }
    String pairedOrigin() { return address; }

    void chooseAutoSave(String job, String asset) {
        if (!connected || !hostSelected() || busy || saving) return;
        try { StudioApi.checkedIdentifier(job); StudioApi.checkedIdentifier(asset); }
        catch (IOException invalid) { return; }
        autoSave = new AutoSave(address, job, asset);
        Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                .setType("video/mp4").putExtra(Intent.EXTRA_TITLE, "Makia-Auto-Edit.mp4");
        try { startActivityForResult(i, AUTO_SAVE); }
        catch (android.content.ActivityNotFoundException unsupported) {
            autoSave = null; toast("Android has no file picker for MP4 output.");
        }
    }

    private void pruneAutoPreviews() {
        File[] files = getCacheDir().listFiles((directory, name) -> name.matches("studio-auto-preview-[0-9]+\\.mp4"));
        if (files == null) return;
        long stale = System.currentTimeMillis() - 15 * 60_000L;
        for (File file : files) if (file.lastModified() > 0 && file.lastModified() < stale) file.delete();
    }

    void openControlRoom() {
        if (autoPanel != null) autoPanel.close();
        if (controlRoom != null) controlRoom.close();
        controlRoom = new ControlRoom(this); controlRoom.show();
    }

    boolean hasHost() { return connected; }
    boolean hostSelected() { return !phoneSelected; }
    void selectPhone(boolean enabled) { if (!busy && !saving) { phoneSelected = enabled && supportsPhone(); refreshControls(); } }
    boolean engineSwitchAllowed() { return !busy && !saving; }
    boolean supportsPhone() { return Build.VERSION.SDK_INT >= 27; }
    boolean phoneReady() { return phoneReady; }
    void setPhoneReady(boolean ready) { phoneReady = ready; refreshControls(); }
    Uri activeClip() { return mediaUri; }
    ExecutorService phoneExecutor() { return phoneIo; }
    StudioApi.Control hostControl() { return remoteControl; }
    StudioApi.Control controlOffline() { return new StudioApi.Control(false, false, false, false, false, false, false); }
    StudioApi controlClient() { return new StudioApi(new Endpoint(address), token, pin); }
    ExecutorService controlExecutor() { return controlIo; }
    void updateReadiness(StudioApi.Control state) { remoteControl = state; refreshControls(); }
    void hostInstalling(boolean value) { hostInstalling = value; refreshControls(); }
    boolean editingReady() { return phoneSelected ? phoneReady : connected && remoteControl != null && remoteControl.ready(); }
    String controlStatus() {
        if (phoneSelected) return phoneReady ? "On this phone · ready" : "On this phone · download the small model first (in Advanced tools)";
        if (!connected) return "Tap here to connect your computer";
        if (remoteControl == null || (!remoteControl.assistant() && !remoteControl.models()))
            return "Connected, but this Makia version is too old for phone control — update the computer app";
        return remoteControl.ready() ? "Computer connected · ready to render" :
                hostInstalling ? "Computer connected · preparing…" : "Computer connected · still preparing";
    }

    record EditSnapshot(int source, int host, long duration, StudioApi.Edit current) {}
    EditSnapshot editSnapshot() {
        long known = mediaUri == null ? 0 : duration;
        return new EditSnapshot(mediaGen, hostEpoch, known, new StudioApi.Edit(
                known > 0 ? trimIn : 0, known > 0 ? trimOut : 0, SPEEDS[speedIndex], rotation, mute));
    }

    boolean applyProposal(EditSnapshot expected, StudioApi.Edit edit, boolean remote) {
        if (busy || saving || mediaUri == null || duration <= 0 || !editingReady() ||
                hostSelected() != remote || !expected.equals(editSnapshot()) ||
                edit.start() < 0 || edit.end() > duration || edit.end() - edit.start() < Math.min(MIN_SPAN, duration)) return false;
        int accepted = -1;
        for (int i = 0; i < SPEEDS.length; i++) if (SPEEDS[i] == edit.speed()) accepted = i;
        if (accepted < 0 || (edit.rotate() != 0 && edit.rotate() != 90 && edit.rotate() != 180 && edit.rotate() != 270)) return false;
        trimIn = edit.start(); trimOut = edit.end(); mute = edit.mute(); rotation = edit.rotate(); speedIndex = accepted;
        resume = trimIn; timeline.playhead = trimIn;
        if (player != null) video.seekTo((int) trimIn);
        applyPreview(); updateToolLabels(); updateRange(); scheduleDraft();
        return true;
    }

    private void updateConnection() {
        fullButton.setVisibility(connected ? View.VISIBLE : View.GONE);
        state.setText(connected ? "●  CONNECTED" : "●  NOT CONNECTED");
        fullButton.setText(connected && !fullUi ? "Full studio isn't enabled on this computer" : "Open the full studio ↗");
        fullButton.setEnabled(connected && fullUi);
        state.setTextColor(color(connected ? LIME : SOFT));
        nodeDetail.setText(connected ? MODES[mode] + "   ·   " + Uri.parse(address).getAuthority() : "Not connected — tap to scan the QR code on your computer");
        refreshControls();
    }

    void pair() {
        if (busy || saving) { toast("Finish or stop the current transfer first."); return; }
        LinearLayout form = column(); form.setPadding(dp(18), dp(8), dp(18), 0);
        TextView info = text("Scan the QR code on your computer (Makia → Share → Pair with phone), or paste its address and pairing code here. Your clips leave this phone only when you render.", 13, SOFT, false);
        form.addView(info);
        LinearLayout modes = row();
        Button[] options = new Button[MODES.length]; int[] pick = {mode};
        // What was typed stays per slot: tapping another slot to compare must not wipe a pasted 64-character code.
        String[] typedUrl = new String[MODES.length]; String[] typedKey = new String[MODES.length];
        for (int i = 0; i < MODES.length; i++) {
            typedUrl[i] = prefs.getString("address_" + i, "");
            typedKey[i] = "";
        }
        typedUrl[mode] = !address.isEmpty() ? address : scannedAddress != null ? scannedAddress : typedUrl[mode];
        if (!token.isEmpty()) typedKey[mode] = token;
        else if (scannedToken != null) typedKey[mode] = scannedToken;
        EditText url = edit("https://studio.example.com", false);
        EditText key = edit("Studio pairing token", true);
        url.setText(typedUrl[mode]);
        key.setText(typedKey[mode]);
        Button scan = button("Scan QR code", false);
        int[] slots = {2, 1, 0};
        for (int position = 0; position < slots.length; position++) {
            int i = slots[position];
            int j = i; Button item = button(MODES[i], i == pick[0]); options[i] = item;
            item.setTextSize(12);
            item.setOnClickListener(v -> {
                typedUrl[pick[0]] = url.getText().toString();
                typedKey[pick[0]] = key.getText().toString();
                pick[0] = j;
                for (int k = 0; k < options.length; k++) style(options[k], k == j);
                url.setText(typedUrl[j]);
                key.setText(typedKey[j]);
            });
            tool(modes, item, position > 0);
        }
        add(form, scan, 10); add(form, modes, 14); add(form, url, 12); add(form, key, 8);
        TextView notice = text("Only connect over HTTPS to a computer you trust. The code is remembered on this phone, encrypted.", 12, SOFT, false);
        add(form, notice, 11);
        AlertDialog.Builder builder = new AlertDialog.Builder(dialogContext()).setTitle("Connect your computer").setView(form)
                .setNegativeButton("Cancel", null).setPositiveButton("Connect", null);
        if (connected || (pairVault != null && pairVault.hasSaved())) {
            builder.setNeutralButton("Forget computer", (dialog, which) -> {
                pairVault.clear();
                connected = false; address = ""; token = ""; pin = ""; remoteControl = null; fullUi = false;
            });
        }
        AlertDialog box = builder.create();
        box.show();
        scan.setOnClickListener(v -> {
            box.dismiss();
            new IntentIntegrator(this)
                    .setDesiredBarcodeFormats(IntentIntegrator.QR_CODE)
                    .setPrompt("Scan the QR code shown in Makia on your computer")
                    .setBeepEnabled(false)
                    .setOrientationLocked(false)
                    .initiateScan();
        });
        box.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v -> {
            Endpoint e; String t;
            try { e = new Endpoint(url.getText().toString()); t = Endpoint.validateToken(key.getText().toString()); }
            catch (IllegalArgumentException invalid) { notice.setText(invalid.getMessage()); notice.setTextColor(errorColor()); return; }
            int proposed = pick[0];
            String p = scannedAddress != null && scannedToken != null &&
                    scannedAddress.equals(e.toString()) && scannedToken.equals(t) ? scannedPin : "";
            Button submit = (Button) v;
            if (!submit.isEnabled()) return;
            submit.setEnabled(false); notice.setText(R.string.check_pairing); notice.setTextColor(color(SOFT));
            StudioApi api = new StudioApi(e, t, p);
            box.setOnDismissListener(ignored -> api.cancel());
            io.execute(() -> {
                try {
                    JSONObject health = api.health();
                    long max = health.optLong("max_upload_bytes", MAX_UPLOAD);
                    fullUi = health.optBoolean("full_ui", false);
                    StudioApi.Control nextControl = StudioApi.Control.from(health);
                    ui.post(() -> {
                        if (!box.isShowing() || destroyed) return;
                        if (!address.equals(e.toString()) || !token.equals(t)) resetRemote();
                        scannedAddress = null; scannedToken = null; scannedPin = null;
                        applyPaired(proposed, e.toString(), t, p, max, fullUi, nextControl);
                        pairVault.save(address, token, pin, mode);
                        updateConnection(); box.dismiss(); toast("Computer connected");
                    });
                } catch (Exception failure) {
                    ui.post(() -> { if (box.isShowing() && !destroyed) {
                        notice.setText(problem(failure)); notice.setTextColor(errorColor()); submit.setEnabled(true);
                    } });
                }
            });
        });
    }

    EditText edit(String hint, boolean secret) {
        EditText e = new EditText(this); e.setHint(hint); e.setTextColor(colors.ink()); e.setHintTextColor(colors.muted());
        e.setSingleLine(true); e.setTextSize(15);
        e.setInputType(InputType.TYPE_CLASS_TEXT | (secret ? InputType.TYPE_TEXT_VARIATION_PASSWORD : InputType.TYPE_TEXT_VARIATION_URI));
        e.setImportantForAutofill(secret ? View.IMPORTANT_FOR_AUTOFILL_NO : View.IMPORTANT_FOR_AUTOFILL_AUTO);
        if (secret) {
            e.setSaveEnabled(false);
            e.setImeOptions(android.view.inputmethod.EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING);
        }
        e.setPadding(dp(12), dp(9), dp(12), dp(9)); e.setBackground(shape(colors.panel(), colors.stroke(), 10)); return e;
    }

    void pick() {
        if (busy || saving) return;
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("video/*");
        i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
        try { startActivityForResult(i, PICK); }
        catch (android.content.ActivityNotFoundException unsupported) { toast("No video picker found on this device."); }
    }

    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        IntentResult scan = IntentIntegrator.parseActivityResult(request, result, data);
        if (scan != null) {
            String contents = scan.getContents();
            if (contents == null) return;
            try {
                PairLink code = PairLink.parse(contents);
                scannedAddress = code.origin;
                scannedToken = code.token;
                scannedPin = code.pin;
                pair();
            } catch (IllegalArgumentException bad) {
                toast(bad.getMessage());
            }
            return;
        }
        if (request == AUTO_SAVE) {
            AutoSave previous = autoSave; autoSave = null;
            if (previous != null && result == RESULT_OK && data != null && data.getData() != null &&
                    connected && hostSelected() && address.equals(previous.origin())) {
                Uri target = LocalDraft.source(data.getData().toString());
                if (target != null) {
                    openAutoEdit(false);
                    autoPanel.save(previous.job(), previous.asset(), target);
                }
            }
            return;
        }
        if (request == LOCAL_SAVE) {
            PendingLocal pending = pendingLocal; pendingLocal = null;
            if (result == RESULT_OK && pending != null && data != null && data.getData() != null)
                writeLocal(pending, data.getData());
            return;
        }
        if (result != RESULT_OK || data == null || data.getData() == null) return;
        if (request == PICK) {
            if (busy || saving) return;
            Uri next = LocalDraft.source(data.getData().toString());
            if (next == null) { toast(getString(R.string.studio_draft_bad_source)); return; }
            Uri old = draftGrant;
            try { getContentResolver().takePersistableUriPermission(next, Intent.FLAG_GRANT_READ_URI_PERMISSION); }
            catch (SecurityException ignored) { /* A provider can grant access for this session only. */ }
            draftGrant = hasReadGrant(next) ? next : null;
            draftUnavailable = reopenedDraft = false;
            mediaUri = next; fileName = null; trimIn = trimOut = duration = resume = 0;
            mute = false; speedIndex = 1; rotation = 0;
            ui.removeCallbacks(draftWrite);
            if (draftGrant != null) persistDraft();
            else draftPrefs.edit().clear().apply();
            if (old != null && !old.equals(draftGrant)) releaseReadGrant(old);
            resetRemote(); loadPreview(false); refreshDraftState();
        } else if (request == SAVE && outputPath != null && connected) {
            download(data.getData());
        }
    }

    private void loadPreview(boolean restore) {
        int mark = ++mediaGen;
        Uri uri = mediaUri;
        final boolean verifyReadable = reopenedDraft;
        player = null; timeline.frames(null);
        stage.getChildAt(0).setVisibility(View.GONE);
        empty.setVisibility(View.GONE); video.setVisibility(View.VISIBLE);
        toggle.setVisibility(View.VISIBLE); editor.setVisibility(View.VISIBLE); output.setVisibility(View.VISIBLE);
        pick.setText(R.string.replace_clip); clipMeta.setText(R.string.reading_clip);
        refreshControls(); updateToolLabels();
        try { video.setVideoURI(uri); } catch (RuntimeException ignored) { }
        previews.execute(() -> {
            if (verifyReadable) {
                try (ParcelFileDescriptor probe = getContentResolver().openFileDescriptor(uri, "r")) {
                    if (probe == null) throw new IOException("No file");
                } catch (IOException | RuntimeException unavailable) {
                    ui.post(() -> { if (!destroyed && mark == mediaGen) unavailableDraft(); });
                    return;
                }
            }
            long bytes = -1, ms = 0;
            String name = fileName;
            try (Cursor c = getContentResolver().query(uri,
                    new String[]{OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE}, null, null, null)) {
                if (c != null && c.moveToFirst()) { if (!c.isNull(0)) name = c.getString(0); if (!c.isNull(1)) bytes = c.getLong(1); }
            } catch (RuntimeException ignored) {}
            if (name == null) name = "Video clip";
            try (MediaMetadataRetriever reader = new MediaMetadataRetriever()) {
                reader.setDataSource(this, uri);
                String meta = reader.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION);
                if (meta != null) ms = Long.parseLong(meta);
                final long readyMs = ms, readySize = bytes;
                final String readyName = name;
                ui.post(() -> ready(mark, readyName, readySize, readyMs, restore));
                if (ms <= 0 || Build.VERSION.SDK_INT < 27) return;
                Bitmap[] thumbs = new Bitmap[8];
                for (int j = 0; j < thumbs.length; j++) {
                    if (Thread.currentThread().isInterrupted() || mark != mediaGen) return;
                    try { thumbs[j] = reader.getScaledFrameAtTime(ms * 1000L * (2 * j + 1) / 16,
                            MediaMetadataRetriever.OPTION_CLOSEST_SYNC, 128, 82); }
                    catch (RuntimeException ignored) { }
                }
                ui.post(() -> { if (!destroyed && mark == mediaGen) timeline.frames(thumbs); });
            } catch (Exception ignored) {
                final String readyName = name; final long readySize = bytes, readyMs = ms;
                ui.post(() -> ready(mark, readyName, readySize, readyMs, restore));
            }
        });
    }

    private void ready(int mark, String name, long bytes, long ms, boolean restore) {
        if (destroyed || mark != mediaGen) return;
        fileName = name; uploadedSize = bytes; duration = ms > 0 ? Math.min(ms, Integer.MAX_VALUE) : 0;
        if (restore && duration == 0) {
            // Keep saved cut boundaries if metadata is temporarily unavailable.
        } else if (restore && trimOut > trimIn && trimOut <= duration) {
            trimIn = Math.max(0, trimIn);
        } else { trimIn = 0; trimOut = duration; }
        if (duration > 0) resume = Math.min(duration, Math.max(0, resume));
        clipMeta.setText(duration > 0 ? getString(R.string.name_with_detail, fileName, time(duration)) : getString(R.string.unknown_duration, fileName));
        updateRange(); refreshControls();
        if (duration == 0) showProgress(trimOut > trimIn
                ? "Local duration is unavailable. The saved trim will be sent to the server."
                : "Could not read local duration. Render the whole clip remotely.", -2);
        else showProgress(connected ? "Ready to upload and render this cut." : "Connect your computer above, then render your cut here.", -2);
        scheduleDraft();
        animateIn(editor, 15); animateIn(output, 40);
    }

    private SeekBar slider(String label, int handle) {
        SeekBar bar = new SeekBar(this); bar.setContentDescription(label); bar.setMax(1000);
        bar.setProgressTintList(ColorStateList.valueOf(colors.action())); bar.setThumbTintList(ColorStateList.valueOf(colors.detail()));
        bar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar v, int progress, boolean user) {
                if (user && !syncing && duration > 0) changeTime(duration * progress / 1000, handle);
            }
            @Override public void onStartTrackingTouch(SeekBar v) {}
            @Override public void onStopTrackingTouch(SeekBar v) { persistDraft(); }
        });
        return bar;
    }

    private void changeTime(long mark, int handle) {
        // Trimming previews locally, so it works before any model is ready; rendering is gated at export.
        if (duration <= 0 || busy || saving) return;
        if (handle == 1) trimIn = Math.min(Math.max(0, mark), Math.max(0, trimOut - MIN_SPAN));
        if (handle == 2) trimOut = Math.max(Math.min(duration, mark), Math.min(duration, trimIn + MIN_SPAN));
        long position = handle == 1 ? trimIn : handle == 2 ? trimOut : mark;
        if (player != null) video.seekTo((int) position);
        timeline.playhead = position; resume = position;
        updateRange(); scheduleDraft();
    }

    private void updateRange() {
        range.setText(getString(R.string.trim_range, timecode(trimIn), timecode(trimOut)));
        timeline.duration = duration; timeline.start = trimIn; timeline.end = trimOut; timeline.invalidate();
        syncing = true;
        inBar.setProgress(duration == 0 ? 0 : (int) (trimIn * 1000 / duration));
        outBar.setProgress(duration == 0 ? 1000 : (int) (trimOut * 1000 / duration));
        if (Build.VERSION.SDK_INT >= 30) {
            inBar.setStateDescription(timecode(trimIn)); outBar.setStateDescription(timecode(trimOut));
        }
        syncing = false;
    }

    private void applyPreview() {
        if (player == null) return;
        try {
            player.setVolume(mute ? 0f : 1f, mute ? 0f : 1f);
            if (player.isPlaying()) player.setPlaybackParams(player.getPlaybackParams().setSpeed(SPEEDS[speedIndex]));
        } catch (RuntimeException ignored) {}
        // VideoView's Surface may stay untransformed on some Android versions; the server always applies export rotation.
        video.setRotation(rotation);
    }

    private void updateToolLabels() {
        muteButton.setText(mute ? "Muted" : "Audio on");
        speedButton.setText(String.format(Locale.ROOT, "%s× speed", SPEEDS[speedIndex] == 1f ? "1" :
                SPEEDS[speedIndex] == 2f ? "2" : Float.toString(SPEEDS[speedIndex])));
        turnButton.setText(getString(R.string.rotate_angle, rotation));
    }

    private void togglePreview() {
        if (player == null) return;
        if (video.isPlaying()) { video.pause(); updatePlay(); return; }
        long pos = video.getCurrentPosition();
        if (duration > 0 && (pos < trimIn || pos >= trimOut)) video.seekTo((int) trimIn);
        video.start(); applyPreview(); updatePlay();
        ui.removeCallbacks(tick); ui.post(tick);
    }

    private final Runnable tick = new Runnable() {
        @Override public void run() {
            if (player == null || destroyed) return;
            long pos = video.getCurrentPosition();
            if (duration > 0 && pos >= trimOut) { video.pause(); video.seekTo((int) trimIn); pos = trimIn; }
            timeline.playhead = pos; timeline.invalidate(); updatePlay();
            if (video.isPlaying()) ui.postDelayed(this, 110);
        }
    };
    private void updatePlay() { toggle.setText(video.isPlaying() ? "Ⅱ  Pause" : "▶  Play"); }

    private void pickQuality() {
        if (busy || !hostSelected() || !editingReady() || !remoteControl.compression()) return;
        new AlertDialog.Builder(dialogContext()).setTitle("Output size")
                .setSingleChoiceItems(QUALITIES, qualityIndex, (choice, position) -> {
                    qualityIndex = position; refreshControls(); choice.dismiss();
                }).setNegativeButton(android.R.string.cancel, null).show();
    }

    private void export() {
        if (!editingReady()) { if (hostSelected()) pair(); else openControlRoom(); return; }
        if (mediaUri == null || busy || saving) return;
        if (!hostSelected()) { planLocal(); return; }
        if (uploadedSize > uploadLimit) { showProgress("This clip exceeds the server’s upload limit.", -2); return; }
        busy = true; saving = false; generation++;
        int id = generation;
        Uri from = mediaUri;
        String name = fileName;
        String prior = uploadedPath;
        long size = uploadedSize, start = trimIn, end = trimOut, limit = uploadLimit;
        boolean silent = mute;
        float speed = SPEEDS[speedIndex]; int turn = rotation;
        String compression = remoteControl.compression() ? COMPRESSION[qualityIndex] : "";
        StudioApi api = new StudioApi(new Endpoint(address), token, pin);
        working = api;
        outputPath = null; outputName = null; outputSize = -1;
        refreshControls(); showProgress(prior == null ? "Uploading source to your render node…" : "Starting remote render…", -1);
        io.execute(() -> {
            try {
                StudioApi.Control latest = StudioApi.Control.from(api.health());
                if (!latest.ready() || (!compression.isEmpty() && !latest.compression())) {
                    post(id, () -> updateReadiness(latest));
                    throw new IOException(latest.ready() ? "This server no longer supports the selected output quality."
                            : "This server has no compatible ready editing model.");
                }
                String source = prior;
                if (source == null) {
                    try (InputStream in = getContentResolver().openInputStream(from)) {
                        if (in == null) throw new IOException("The selected clip is no longer accessible.");
                        String ext = sourceExtension(name, getContentResolver().getType(from));
                        source = StudioApi.mediaHandle(api.upload(in, ext, size, limit, sent -> post(id, () ->
                                showProgress("Uploading  ·  " + bytes(sent), percent(sent, size)))).optString("file_path"));
                    }
                    String stored = source;
                    post(id, () -> uploadedPath = stored);
                }
                post(id, () -> showProgress("Rendering on your server…", -1));
                String task = api.export(source, start, end, silent, speed, turn, compression).getString("task_id");
                long deadline = android.os.SystemClock.elapsedRealtime() + 30 * 60_000L;
                for (long delay = 250L; android.os.SystemClock.elapsedRealtime() < deadline; delay = Math.min(1800, delay + 190)) {
                    JSONObject j = api.task(task);
                    if (j.optBoolean("done")) {
                        if (!j.isNull("error") && !j.optString("error", "").isEmpty())
                            throw new IOException("The server could not render this cut. Check formats or server logs.");
                        String path = StudioApi.mediaHandle(j.optString("output_path"));
                        String suggested = j.optString("output_name", "Makia-cut.mp4");
                        long written = j.optLong("size_bytes", -1);
                        post(id, () -> {
                            busy = false;
                            working = null;
                            outputPath = path;
                            outputName = safeName(suggested);
                            outputSize = written;
                            showProgress("Render complete.", 100);
                            refreshControls();
                        });
                        return;
                    }
                    int amount = j.isNull("percent") ? -1 : Math.max(0, Math.min(100, j.optInt("percent", -1)));
                    post(id, () -> showProgress("Rendering on your server" + (amount >= 0 ? "  ·  " + amount + "%" : "…"), amount));
                    Thread.sleep(delay);
                }
                throw new IOException("Stopped waiting after 30 minutes. The server may still be rendering.");
            } catch (Exception failure) { fail(id, failure); }
        });
    }

    private void planLocal() {
        if (duration <= 0 || trimOut <= trimIn) {
            showProgress("Local export needs a readable video timeline.", -2); return;
        }
        if (mute || rotation != 0 || SPEEDS[speedIndex] != 1f) {
            showProgress("On-phone export supports trim only. Switch to Studio for audio, speed or rotation changes.", -2); return;
        }
        EditSnapshot target = editSnapshot();
        Uri clip = mediaUri;
        busy = true;
        generation++;
        int id = generation;
        refreshControls();
        showProgress("Checking on-phone trim boundaries…", -1);
        localWork = phoneIo.submit(() -> {
            try {
                requirePhoneModel(id);
                LocalTrimExporter.Plan plan = new LocalTrimExporter(getApplicationContext())
                        .plan(clip, target.current().start(), target.current().end());
                post(id, () -> {
                    localWork = null; busy = false; refreshControls();
                    showProgress("Review the local trim before choosing a destination.", -2);
                    if (!hostSelected() && target.equals(editSnapshot())) reviewLocal(new PendingLocal(clip, target, plan));
                });
            } catch (Exception | LinkageError failure) { localFailed(id, failure); }
        });
    }

    private void requirePhoneModel(int id) throws IOException {
        if (new LocalAutoEditEngine(getApplicationContext()).hasModel()) return;
        post(id, () -> setPhoneReady(false));
        throw new IOException("Download the verified on-phone model before editing or exporting.");
    }

    private void reviewLocal(PendingLocal pending) {
        String summary = String.format(Locale.ROOT,
                "Requested: %.3f–%.3f s%nActual MP4: %.3f–%.3f s%n%nOn-phone export follows video keyframes and preserves compatible audio. Makia does not upload this clip; choose a local destination to keep the file on your phone.",
                pending.edit().current().start() / 1000d, pending.edit().current().end() / 1000d,
                pending.plan().startMs() / 1000d, pending.plan().endMs() / 1000d);
        new AlertDialog.Builder(dialogContext()).setTitle("Review local MP4")
                .setMessage(summary).setNegativeButton(android.R.string.cancel, null)
                .setPositiveButton("Choose destination", (d, which) -> {
                    if (busy || hostSelected() || !editingReady() || !pending.edit().equals(editSnapshot())) return;
                    pendingLocal = pending;
                    Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                            .setType("video/mp4").putExtra(Intent.EXTRA_TITLE, "Makia-local-cut.mp4");
                    try { startActivityForResult(i, LOCAL_SAVE); }
                    catch (android.content.ActivityNotFoundException unsupported) {
                        pendingLocal = null; showProgress("Android has no file picker for saving the local MP4.", -2);
                    }
                }).show();
    }

    private void writeLocal(PendingLocal pending, Uri returned) {
        Uri target = LocalDraft.source(returned.toString());
        if (target == null || pending.clip().equals(target) || busy || hostSelected() || !editingReady() ||
                !pending.edit().equals(editSnapshot())) {
            showProgress("The draft or destination changed. No video was written.", -2); return;
        }
        busy = saving = true;
        generation++;
        int id = generation;
        refreshControls();
        showProgress("Writing MP4 on this phone…", -1);
        localWork = phoneIo.submit(() -> {
            try {
                requirePhoneModel(id);
                LocalTrimExporter exporter = new LocalTrimExporter(getApplicationContext());
                StudioApi.Edit edit = pending.edit().current();
                LocalTrimExporter.Plan current = exporter.plan(pending.clip(), edit.start(), edit.end());
                if (!current.equals(pending.plan())) throw new IOException("The source changed. Review the trim again.");
                if (Thread.currentThread().isInterrupted()) throw new IOException("Local export was stopped.");
                exporter.export(pending.clip(), target, edit.start(), edit.end());
                if (Thread.currentThread().isInterrupted()) throw new IOException("Local export was stopped.");
                post(id, () -> {
                    localWork = null; busy = saving = false;
                    showProgress("MP4 saved on this phone. No clip uploaded.", 100); refreshControls();
                });
            } catch (Exception | LinkageError failure) {
                // A document provider can alias an existing file. Never delete it automatically.
                localFailed(id, failure);
            }
        });
    }

    private void localFailed(int id, Throwable error) {
        post(id, () -> {
            localWork = null; busy = saving = false;
            String message = error instanceof IOException ? error.getMessage() : null;
            showProgress(message == null ? "Could not export this clip on the phone." : message, -2);
            refreshControls();
        });
    }

    private void save() {
        if (outputPath == null || !connected || busy || saving) return;
        if (outputSize > StudioApi.MAX_DOWNLOAD) {
            showProgress("This export is above the app’s 2 GiB save limit. Retrieve it on the render node.", -2);
            return;
        }
        Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("video/mp4");
        i.putExtra(Intent.EXTRA_TITLE, outputName);
        try { startActivityForResult(i, SAVE); }
        catch (android.content.ActivityNotFoundException unsupported) { toast("No file picker found on this device."); }
    }

    private void download(Uri target) {
        generation++;
        int id = generation;
        String path = outputPath;
        long size = outputSize;
        StudioApi api = new StudioApi(new Endpoint(address), token, pin);
        busy = true; saving = true; working = api;
        refreshControls(); showProgress("Saving MP4 to this phone…", -1);
        io.execute(() -> {
            try {
                ParcelFileDescriptor descriptor = getContentResolver().openFileDescriptor(target, "wt");
                if (descriptor == null) throw new IOException("Android could not open the file for saving.");
                try (OutputStream out = new ParcelFileDescriptor.AutoCloseOutputStream(descriptor)) {
                    long cap = safeDiskBudget(descriptor);
                    if (cap <= 0 || size > cap)
                        throw new IOException("The downloaded file exceeds the available space or app limit.");
                    long written = api.download(path, out, size, cap, received -> post(id, () ->
                            showProgress("Saving  ·  " + bytes(received), percent(received, size))));
                    if (written <= 0 || (size >= 0 && written != size)) throw new IOException("The downloaded file is incomplete.");
                    out.flush();
                }
            } catch (Exception failure) {
                try {
                    if (android.provider.DocumentsContract.isDocumentUri(this, target))
                        android.provider.DocumentsContract.deleteDocument(getContentResolver(), target);
                } catch (Exception ignored) {}
                fail(id, failure); return;
            }
            post(id, () -> { busy = false; saving = false; working = null; showProgress("Saved to your phone.", 100); refreshControls(); });
        });
    }

    long safeDiskBudget(ParcelFileDescriptor pfd) {
        final long reserve = 32L * 1024 * 1024;
        try {
            if (!OsConstants.S_ISREG(Os.fstat(pfd.getFileDescriptor()).st_mode)) return StudioApi.MAX_DOWNLOAD;
            StructStatVfs fs = Os.fstatvfs(pfd.getFileDescriptor());
            if (fs.f_bavail < 0 || fs.f_frsize <= 0) return StudioApi.MAX_DOWNLOAD;
            if (fs.f_bavail > (StudioApi.MAX_DOWNLOAD + reserve) / fs.f_frsize) return StudioApi.MAX_DOWNLOAD;
            return Math.min(StudioApi.MAX_DOWNLOAD, Math.max(0, fs.f_bavail * fs.f_frsize - reserve));
        } catch (android.system.ErrnoException unsupported) {
            return StudioApi.MAX_DOWNLOAD;
        }
    }

    private void post(int expected, Runnable r) {
        ui.post(() -> { if (!destroyed && expected == generation) r.run(); });
    }
    private void fail(int id, Exception e) {
        post(id, () -> { busy = false; saving = false; working = null; showProgress(problem(e), -2); refreshControls(); });
    }

    private boolean hasReadGrant(Uri uri) {
        for (android.content.UriPermission permission : getContentResolver().getPersistedUriPermissions())
            if (permission.isReadPermission() && permission.getUri().equals(uri)) return true;
        return false;
    }

    private void releaseReadGrant(Uri uri) {
        try { getContentResolver().releasePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION); }
        catch (SecurityException ignored) { /* Access already expired. */ }
    }

    private void scheduleDraft() {
        if (draftGrant == null || !draftGrant.equals(mediaUri)) return;
        ui.removeCallbacks(draftWrite);
        ui.postDelayed(draftWrite, 350);
    }

    private void persistDraft() {
        if (draftGrant == null || !draftGrant.equals(mediaUri) || draftUnavailable) return;
        new LocalDraft(draftGrant, trimIn, trimOut, resume, mute, speedIndex, rotation).save(draftPrefs);
    }

    private void refreshDraftState() {
        boolean show = draftUnavailable || mediaUri != null;
        draftState.setVisibility(show ? View.VISIBLE : View.GONE);
        clearDraftButton.setVisibility(show ? View.VISIBLE : View.GONE);
        if (!show) return;
        draftState.setText(draftUnavailable ? R.string.studio_draft_missing
                : draftGrant == null ? R.string.studio_draft_temporary
                : reopenedDraft ? R.string.studio_draft_restored : R.string.studio_draft_saved);
    }

    private void confirmClearDraft() {
        if (busy || saving || (mediaUri == null && !draftUnavailable)) return;
        new AlertDialog.Builder(dialogContext()).setTitle(R.string.studio_draft_clear)
                .setMessage(R.string.studio_draft_clear_note)
                .setNegativeButton(android.R.string.cancel, null)
                .setPositiveButton(R.string.studio_draft_clear, (dialog, which) -> {
                    if (busy || saving) return;
                    Uri old = draftGrant;
                    draftGrant = null; draftUnavailable = reopenedDraft = false;
                    draftPrefs.edit().clear().apply();
                    if (old != null) releaseReadGrant(old);
                    resetClip();
                }).show();
    }

    private void unavailableDraft() {
        draftUnavailable = true;
        resetClip();
    }

    private void resetClip() {
        ++mediaGen;
        ui.removeCallbacks(tick); ui.removeCallbacks(draftWrite);
        video.stopPlayback(); player = null; mediaUri = null; fileName = null;
        duration = trimIn = trimOut = resume = 0; uploadedSize = -1; speedIndex = 1; rotation = 0; mute = false;
        timeline.frames(null); timeline.playhead = 0; updateRange(); updateToolLabels();
        artwork.setVisibility(View.VISIBLE); empty.setVisibility(View.VISIBLE);
        video.setVisibility(View.GONE); editor.setVisibility(View.GONE); output.setVisibility(View.GONE);
        toggle.setVisibility(View.GONE); pick.setText(R.string.studio_import_video);
        resetRemote(); refreshDraftState();
    }

    private void resetRemote() {
        uploadedPath = null; outputPath = null; outputName = null; outputSize = -1;
        if (meter != null) showProgress("Ready for a new render.", -2);
        refreshControls();
    }

    private void cancelWork() {
        StudioApi api = working;
        if (localWork != null) {
            ++generation;
            boolean writing = saving;
            localWork.cancel(true); localWork = null; busy = saving = false;
            showProgress(writing ? "Local export stopped. Check the destination for an incomplete copy."
                    : "Local trim planning stopped.", -2); refreshControls(); return;
        }
        if (api == null) return;
        generation++; working = null; api.cancel();
        boolean wasSaving = saving;
        busy = false; saving = false;
        showProgress(wasSaving ? "Save stopped." : "Stopped waiting. An accepted render may continue on the server.", -2);
        refreshControls();
    }

    private void refreshControls() {
        if (pick == null || export == null) return;
        pick.setEnabled(!busy && !saving);
        if (clearDraftButton != null) clearDraftButton.setEnabled(!busy && !saving);
        boolean canEdit = editingReady() && !busy;
        // Trimming is local preview work and stays available unpaired; only rendering needs a ready model.
        // The finish button therefore stays tappable and routes to the setup it needs, instead of going dead.
        export.setEnabled(mediaUri != null && !busy && !saving);
        export.setText(!canEdit ? (hostSelected() ? "Connect your computer to render" : "Set up on-phone editing") : hostSelected() ? "Render MP4  ↗" : "Save local trim");
        qualityButton.setVisibility(hostSelected() && remoteControl != null && remoteControl.compression() ? View.VISIBLE : View.GONE);
        qualityButton.setEnabled(canEdit);
        qualityButton.setText("Output quality · " + QUALITIES[qualityIndex]);
        stop.setVisibility(busy ? View.VISIBLE : View.GONE);
        save.setVisibility(outputPath != null && !busy ? View.VISIBLE : View.GONE);
        resultInfo.setVisibility(outputPath != null && !busy ? View.VISIBLE : View.GONE);
        if (outputPath != null) resultInfo.setText(outputSize > 0 ? getString(R.string.name_with_detail, outputName, bytes(outputSize)) : outputName);
        boolean canTrim = duration > 0 && !busy && !saving;
        inBar.setEnabled(canTrim); outBar.setEnabled(canTrim);
        timeline.setEnabled(canTrim);
        muteButton.setEnabled(canEdit); speedButton.setEnabled(canEdit); turnButton.setEnabled(canEdit);
        if (engineGate != null) engineGate.setText(controlStatus());
    }

    private void showProgress(String label, int percent) {
        progressLabel.setText(label);
        boolean motion = ValueAnimator.areAnimatorsEnabled();
        if (percent == -2 || (percent < 0 && !motion)) {
            meter.setIndeterminate(false);
            meter.setVisibility(View.GONE); // The status text still reports the waiting stage.
        } else {
            meter.setVisibility(View.VISIBLE);
            meter.setIndeterminate(percent < 0);
            if (percent >= 0) meter.setProgress(percent, motion);
        }
    }

    @Override protected void onPause() {
        super.onPause();
        if (controlRoom != null) controlRoom.close();
        if (autoPanel != null) autoPanel.close();
        if (player != null) {
            resume = video.getCurrentPosition();
            if (video.isPlaying()) { video.pause(); updatePlay(); }
        }
        ui.removeCallbacks(tick);
        ui.removeCallbacks(draftWrite);
        persistDraft();
    }
    @Override protected void onDestroy() {
        destroyed = true; mediaGen++; generation++;
        if (working != null) working.cancel();
        if (localWork != null) localWork.cancel(true);
        previews.shutdownNow(); io.shutdownNow(); controlIo.shutdownNow(); phoneIo.shutdownNow(); ui.removeCallbacksAndMessages(null);
        if (video != null) video.stopPlayback();
        super.onDestroy();
    }

    static String problem(Exception e) {
        if (e instanceof javax.net.ssl.SSLException)
            return "TLS verification failed. Use a valid certificate trusted by the phone.";
        if (e instanceof java.net.UnknownHostException)
            return "The server hostname could not be resolved on this network.";
        if (e instanceof java.net.SocketTimeoutException)
            return "The server did not respond in time.";
        if (e instanceof java.net.ConnectException)
            return "Could not reach the studio. Check the address, and that Makia is running there.";
        String s = e.getMessage();
        if (s != null && (s.startsWith("Studio returned") || s.startsWith("The server") || s.startsWith("This server") ||
                s.startsWith("The clip") || s.startsWith("Transfer exceeded") || s.startsWith("Redirect blocked") ||
                s.startsWith("Android could not") || s.startsWith("The downloaded") || s.startsWith("The selected") ||
                s.startsWith("Stopped waiting"))) return s;
        return "Could not finish the request. Check the network and Studio setup.";
    }

    static String time(long ms) { long s = ms / 1000; return String.format(Locale.ROOT, "%02d:%02d", s / 60, s % 60); }
    private static String timecode(long ms) { return time(ms) + String.format(Locale.ROOT, ".%02d", ms % 1000 / 10); }
    private static int percent(long done, long total) { return total > 0 ? (int) Math.min(100L, done * 100L / total) : -1; }
    private static String bytes(long size) { return size > 0 ? String.format(Locale.ROOT, "%.1f MB", size / 1048576d) : "0 MB"; }
    static String sourceExtension(String name, String mime) {
        if (name != null && name.lastIndexOf('.') >= 0) {
            String ext = name.substring(name.lastIndexOf('.') + 1).toLowerCase(Locale.ROOT);
            if (ext.matches("mp4|mov|mkv|webm|m4v")) return ext;
        }
        if (mime == null) return "";
        return switch (mime.toLowerCase(Locale.ROOT)) {
            case "video/mp4" -> "mp4";
            case "video/quicktime" -> "mov";
            case "video/x-m4v" -> "m4v";
            case "video/webm" -> "webm";
            case "video/x-matroska" -> "mkv";
            default -> "";
        };
    }
    private static String safeName(String input) {
        String n = input.replaceAll("[^A-Za-z0-9._ -]", "_").replaceAll("^\\.+", "");
        if (n.length() > 100) n = n.substring(0, 100);
        if (n.isEmpty()) return "Makia-cut.mp4";
        return n.toLowerCase(Locale.ROOT).endsWith(".mp4") ? n : n + ".mp4";
    }

    private GradientDrawable shape(int fill, int stroke, int radius) {
        GradientDrawable d = new GradientDrawable(); d.setColor(fill); d.setCornerRadius(dp(radius));
        if (stroke != 0) d.setStroke(dp(1), stroke); return d;
    }
    LinearLayout row() { LinearLayout l = new LinearLayout(this); l.setGravity(Gravity.CENTER_VERTICAL); return l; }
    LinearLayout column() { LinearLayout l = new LinearLayout(this); l.setOrientation(LinearLayout.VERTICAL); return l; }
    LinearLayout card(int pad) {
        LinearLayout l = column(); l.setPadding(dp(pad), dp(pad), dp(pad), dp(pad));
        l.setTag(R.id.studio_panel_role, Boolean.TRUE); l.setBackground(glass(false, 19)); return l;
    }
    TextView text(String text, int size, int color, boolean bold) {
        TextView v = new TextView(this); v.setText(text); v.setTextSize(size); v.setTag(R.id.studio_text_role, color); v.setTextColor(color(color));
        v.setTypeface(Typeface.create(bold ? "sans-serif-medium" : "sans-serif", Typeface.NORMAL)); return v;
    }
    Button button(String label, boolean primary) {
        Button b = new Button(this); b.setText(label); b.setAllCaps(false); b.setTextSize(14); b.setMinWidth(dp(48)); b.setMinHeight(dp(48));
        b.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        b.setPadding(dp(10), 0, dp(10), 0); b.setElevation(0); b.setStateListAnimator(null);
        style(b, primary); return b;
    }
    void style(Button b, boolean primary) {
        b.setTag(R.id.studio_button_role, primary);
        int normal = primary ? colors.actionInk() : colors.ink();
        b.setTextColor(new ColorStateList(new int[][]{new int[]{-android.R.attr.state_enabled}, new int[]{}},
                new int[]{StudioAppearance.mix(normal, primary ? colors.action() : colors.panel(), .60f), normal}));
        b.setBackground(new RippleDrawable(ColorStateList.valueOf(primary ?
                (0x28000000 | (normal & 0xFFFFFF)) : (0x28000000 | (colors.action() & 0xFFFFFF))),
                glass(primary, 15), shape(Color.WHITE, 0, 15)));
    }

    private GradientDrawable glass(boolean primary, int radius) {
        int top = primary ? StudioAppearance.mix(colors.actionInk(), colors.action(), .055f) : colors.glassTop();
        int bottom = primary ? colors.action() : colors.glassBottom();
        GradientDrawable d = new GradientDrawable(GradientDrawable.Orientation.TL_BR, new int[]{top, bottom});
        d.setCornerRadius(dp(radius));
        if (!primary) d.setStroke(dp(1), colors.stroke());
        return d;
    }

    private int color(int role) {
        return switch (role) {
            case SOFT -> colors.muted();
            case LIME -> colors.action();
            case VIOLET -> colors.detail();
            default -> colors.ink();
        };
    }

    android.content.Context dialogContext() {
        return new ContextThemeWrapper(this, colors.dark()
                ? android.R.style.Theme_Material_Dialog_Alert : android.R.style.Theme_Material_Light_Dialog_Alert);
    }

    private void showAppearance() {
        CharSequence[] choices = new CharSequence[APPEARANCE_LABELS.length];
        for (int i = 0; i < choices.length; i++) choices[i] = getString(APPEARANCE_LABELS[i]);
        var themeContext = dialogContext();
        var wallpaper = new android.widget.Switch(themeContext);
        wallpaper.setId(R.id.studio_wallpaper_toggle);
        wallpaper.setText(Build.VERSION.SDK_INT >= 31 ? R.string.studio_wallpaper : R.string.studio_wallpaper_unavailable);
        wallpaper.setEnabled(Build.VERSION.SDK_INT >= 31);
        wallpaper.setChecked(Build.VERSION.SDK_INT >= 31 && wallpaperColors);
        wallpaper.setMinimumHeight(dp(52));
        wallpaper.setPaddingRelative(dp(24), 0, dp(24), 0);
        wallpaper.setOnCheckedChangeListener((control, checked) -> {
            wallpaperColors = checked;
            getSharedPreferences("studio_appearance", MODE_PRIVATE).edit().putBoolean("wallpaper_colors", checked).apply();
            applyAppearance();
        });
        new AlertDialog.Builder(themeContext).setTitle(R.string.studio_appearance)
                .setView(wallpaper)
                .setSingleChoiceItems(choices, appearance.ordinal(), (dialog, which) -> {
                    dialog.dismiss();
                    appearance = StudioAppearance.Mode.values()[which];
                    getSharedPreferences("studio_appearance", MODE_PRIVATE).edit().putString("mode", appearance.name()).apply();
                    applyAppearance();
                    pulse(appearanceButton);
                }).setNegativeButton(android.R.string.cancel, null).show();
    }

    @Override public void onConfigurationChanged(Configuration configuration) {
        super.onConfigurationChanged(configuration);
        if (appearance == StudioAppearance.Mode.SYSTEM && frame != null) applyAppearance();
    }

    private void applyAppearance() {
        colors = StudioAppearance.resolve(this, appearance, wallpaperColors);
        frame.setBackgroundColor(colors.background());
        int flags = View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR | View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR;
        View decor = getWindow().getDecorView();
        int previous = decor.getSystemUiVisibility();
        decor.setSystemUiVisibility(colors.dark() ? previous & ~flags : previous | flags);
        getWindow().setBackgroundDrawable(new android.graphics.drawable.ColorDrawable(colors.background()));
        getWindow().setStatusBarColor(colors.background());
        getWindow().setNavigationBarColor(colors.background());
        recolor(frame);
        stage.setBackground(shape(0xFF100F15, colors.stroke(), 20));
        artwork.appearance(colors);
        timeline.appearance(colors);
        meter.setProgressTintList(ColorStateList.valueOf(colors.action()));
        meter.setIndeterminateTintList(ColorStateList.valueOf(colors.detail()));
        for (SeekBar bar : new SeekBar[]{inBar, outBar}) {
            bar.setProgressTintList(ColorStateList.valueOf(colors.action()));
            bar.setThumbTintList(ColorStateList.valueOf(colors.detail()));
        }
        String selection = getString(R.string.studio_theme_state, getString(APPEARANCE_LABELS[appearance.ordinal()]));
        if (Build.VERSION.SDK_INT >= 31 && wallpaperColors)
            selection = getString(R.string.studio_theme_state_wallpaper, selection);
        if (Build.VERSION.SDK_INT >= 30) {
            appearanceButton.setContentDescription(getString(R.string.studio_appearance));
            appearanceButton.setStateDescription(selection);
        } else appearanceButton.setContentDescription(getString(R.string.studio_appearance) + ", " + selection);
        updateConnection();
    }

    private void recolor(View view) {
        if (view instanceof Button button && view.getTag(R.id.studio_button_role) instanceof Boolean primary)
            style(button, primary);
        else if (view instanceof TextView text && view.getTag(R.id.studio_text_role) instanceof Integer role)
            text.setTextColor(color(role));
        if (view.getTag(R.id.studio_panel_role) != null) view.setBackground(glass(false, 19));
        if (view instanceof ViewGroup parent)
            for (int i = 0; i < parent.getChildCount(); i++) recolor(parent.getChildAt(i));
    }

    private void pulse(View view) {
        if (!ValueAnimator.areAnimatorsEnabled()) return;
        view.animate().cancel();
        view.setScaleX(.97f); view.setScaleY(.97f);
        view.animate().scaleX(1f).scaleY(1f).setDuration(145)
                .setInterpolator(new DecelerateInterpolator(1.7f)).start();
    }
    void tool(LinearLayout l, Button button, boolean gap) {
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(0, dp(48), 1);
        if (gap) p.leftMargin = dp(5); l.addView(button, p);
    }
    void add(LinearLayout parent, View v, int margin) { add(parent, v, margin, -2); }
    void add(LinearLayout parent, View v, int margin, int height) {
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(-1, height); p.topMargin = dp(margin); parent.addView(v, p);
    }
    int dp(float n) { return Math.round(n * getResources().getDisplayMetrics().density); }
    private void toast(String s) { Toast.makeText(this, s, Toast.LENGTH_SHORT).show(); }
    private void animateIn(View v, long offset) {
        if (!ValueAnimator.areAnimatorsEnabled()) return;
        v.setAlpha(0f); v.setTranslationY(dp(8));
        v.animate().alpha(1).translationY(0).setStartDelay(offset).setDuration(235)
                .setInterpolator(new DecelerateInterpolator(1.8f)).start();
    }
}
