package com.makia.studio;

import android.app.AlertDialog;
import android.content.Intent;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.EditText;
import android.widget.TextView;

import org.junit.Test;
import org.junit.runner.RunWith;
import org.robolectric.Robolectric;
import org.robolectric.RobolectricTestRunner;
import org.robolectric.annotation.Config;
import org.robolectric.shadows.ShadowAlertDialog;

import static org.junit.Assert.*;
import static org.robolectric.Shadows.shadowOf;

@RunWith(RobolectricTestRunner.class)
@Config(sdk = 35)
public class MainActivityTest {
    @Test public void launchesNativeEditorAndOpensSystemVideoPicker() {
        try (var controller = Robolectric.buildActivity(MainActivity.class).setup()) {
            MainActivity screen = controller.get();
            View root = screen.findViewById(android.R.id.content);
            assertNotNull(text(root, "Makia Auto Video Mobile"));
            assertEquals("Makia Auto Video Mobile", screen.getApplicationInfo().loadLabel(screen.getPackageManager()).toString());
            assertTrue(screen.getPackageManager().getApplicationIcon(screen.getApplicationInfo())
                    instanceof android.graphics.drawable.AdaptiveIconDrawable);
            android.widget.ImageView mark = root.findViewById(R.id.studio_brand_mark);
            assertNotNull(mark.getDrawable());
            assertEquals(View.IMPORTANT_FOR_ACCESSIBILITY_NO, mark.getImportantForAccessibility());
            assertNotNull(text(root, "●  NOT CONNECTED"));
            View importButton = text(root, screen.getString(R.string.studio_import_video));
            assertTrue(importButton instanceof Button);
            importButton.performClick();

            Intent picker = shadowOf(screen).getNextStartedActivity();
            assertEquals(Intent.ACTION_OPEN_DOCUMENT, picker.getAction());
            assertEquals("video/*", picker.getType());
            assertTrue(picker.hasCategory(Intent.CATEGORY_OPENABLE));
        }
    }

    @Test public void homePairingStillRejectsCleartextBeforeAnyRequest() {
        try (var controller = Robolectric.buildActivity(MainActivity.class).setup()) {
            MainActivity screen = controller.get();
            View root = screen.findViewById(android.R.id.content);
            text(root, "Connect computer").performClick();
            AlertDialog dialog = ShadowAlertDialog.getLatestAlertDialog();
            assertNotNull(dialog);
            View form = dialog.getWindow().getDecorView();
            text(form, "Home laptop").performClick();
            EditText url = input(form, "https://studio.example.com");
            assertNotNull(url);
            url.setText("http://192.168.1.10:8000");
            input(form, "Studio pairing token").setText("not-an-actual-studio-token");
            dialog.getButton(AlertDialog.BUTTON_POSITIVE).performClick();

            assertNotNull(text(form, "Enter a trusted HTTPS address, with no path, e.g. https://studio.example.com."));
            assertTrue(dialog.isShowing());
            assertTrue(screen.getSharedPreferences("studio_endpoint_addresses", 0).getAll().isEmpty());
            dialog.dismiss();
        }
    }

    @Test @org.robolectric.annotation.GraphicsMode(org.robolectric.annotation.GraphicsMode.Mode.NATIVE)
    @Config(sdk = 35, qualifiers = "w390dp-h840dp-notnight-mdpi")
    public void appearanceSwitchesLiveAndPersistsWithoutReplacingEditor() throws Exception {
        try (var controller = Robolectric.buildActivity(MainActivity.class).setup()) {
            MainActivity screen = controller.get();
            View root = screen.findViewById(android.R.id.content);
            View title = text(root, "Makia Auto Video Mobile"), appearance = text(root, "Appearance");
            assertNotNull(title);
            for (StudioAppearance.Mode mode : StudioAppearance.Mode.values()) {
                var color = StudioAppearance.resolve(screen, mode);
                assertTrue(StudioAppearance.contrast(color.action(), color.actionInk()) >= 4.5);
                assertTrue(StudioAppearance.contrast(color.muted(), color.panel()) >= 4.5);
            }
            choose(appearance, 1);
            assertSame(title, text(root, "Makia Auto Video Mobile"));
            assertEquals("Light selected", appearance.getStateDescription().toString());
            assertEquals(StudioAppearance.resolve(screen, StudioAppearance.Mode.LIGHT).ink(), ((TextView) title).getCurrentTextColor());
            render(root, "Makia-Auto-Video-Mobile-Light.png");
            choose(appearance, 2);
            assertSame(title, text(root, "Makia Auto Video Mobile"));
            assertEquals("Dark selected", appearance.getStateDescription().toString());
            assertEquals(StudioAppearance.resolve(screen, StudioAppearance.Mode.DARK).ink(), ((TextView) title).getCurrentTextColor());
            render(root, "Makia-Auto-Video-Mobile-Dark.png");
            assertEquals("DARK", screen.getSharedPreferences("studio_appearance", 0).getString("mode", ""));
            controller.recreate();
            screen = controller.get();
            root = screen.findViewById(android.R.id.content);
            assertEquals("Dark selected", text(root, "Appearance").getStateDescription().toString());
            choose(text(root, "Appearance"), 0);
            org.robolectric.RuntimeEnvironment.setQualifiers("+night");
            screen.onConfigurationChanged(screen.getResources().getConfiguration());
            assertTrue(StudioAppearance.resolve(screen, StudioAppearance.Mode.SYSTEM).dark());
            assertEquals(StudioAppearance.resolve(screen, StudioAppearance.Mode.SYSTEM).ink(),
                    ((TextView) text(root, "Makia Auto Video Mobile")).getCurrentTextColor());
            render(root, "Makia-Auto-Video-Mobile-System.png");
        }
    }

    @Test @Config(sdk = 35)
    public void wallpaperIsOptInIndependentOfLightAndDark() {
        try (var controller = Robolectric.buildActivity(MainActivity.class).setup()) {
            MainActivity activity = controller.get();
            View root = activity.findViewById(android.R.id.content);
            View edit = text(root, "Appearance");
            edit.performClick();
            var popup = ShadowAlertDialog.getLatestAlertDialog();
            var wallpaper = (android.widget.Switch) popup.findViewById(R.id.studio_wallpaper_toggle);
            assertNotNull(wallpaper);
            assertFalse(wallpaper.isChecked());
            assertEquals(StudioAppearance.resolve(activity, StudioAppearance.Mode.SYSTEM, false).ink(),
                    ((TextView) text(root, "Makia Auto Video Mobile")).getCurrentTextColor());
            wallpaper.performClick();
            assertTrue(wallpaper.isChecked());
            assertTrue(activity.getSharedPreferences("studio_appearance", 0).getBoolean("wallpaper_colors", false));
            popup.dismiss();
            choose(edit, 1);
            assertEquals("Light selected, wallpaper colors on", edit.getStateDescription().toString());
            assertEquals(StudioAppearance.resolve(activity, StudioAppearance.Mode.LIGHT, true).ink(),
                    ((TextView) text(root, "Makia Auto Video Mobile")).getCurrentTextColor());
            controller.recreate();
            View restored = text(controller.get().findViewById(android.R.id.content), "Appearance");
            assertEquals("Light selected, wallpaper colors on", restored.getStateDescription().toString());
        }
    }

    @Test @Config(sdk = 35)
    public void explicitOldMaterialYouSelectionMigratesButAbsentPreferenceDoesNot() {
        try (var controller = Robolectric.buildActivity(MainActivity.class)) {
            MainActivity activity = controller.get();
            activity.getSharedPreferences("studio_appearance", 0).edit().putString("mode", "SYSTEM").apply();
            controller.setup();
            assertTrue(activity.getSharedPreferences("studio_appearance", 0).getBoolean("wallpaper_colors", false));
        }
    }

    @Test @Config(sdk = 35)
    public void fullStudioWindowRefusesCleartextAndMissingSession() {
        Intent cleartext = new Intent();
        cleartext.putExtra(WebActivity.ORIGIN, "http://192.168.1.10:8000");
        cleartext.putExtra(WebActivity.COOKIE, "vs_remote=not-a-real-session");
        try (var controller = Robolectric.buildActivity(WebActivity.class, cleartext).setup()) {
            assertTrue(controller.get().isFinishing());
        }
        Intent missing = new Intent();
        missing.putExtra(WebActivity.ORIGIN, "https://studio.example.com");
        try (var controller = Robolectric.buildActivity(WebActivity.class, missing).setup()) {
            assertTrue(controller.get().isFinishing());
        }
    }


    @Test public void browserUrlAcceptsLanBareAndSharedAddresses() {
        assertEquals("http://192.168.1.5:8000", MainActivity.browserUrl("192.168.1.5:8000"));
        assertEquals("http://192.168.1.5:8000/watch/abc", MainActivity.browserUrl(" http://192.168.1.5:8000/watch/abc "));
        assertEquals("https://studio.example.com", MainActivity.browserUrl("https://studio.example.com"));
        for (String bad : new String[]{"", "  ", "ftp://x.test/v", "javascript:alert(1)", "://no-host"}) {
            try {
                MainActivity.browserUrl(bad);
                fail("accepted " + bad);
            } catch (IllegalArgumentException expected) { }
        }
    }

    @Test public void sharedLinkOpensInThePhoneBrowserWithoutPairing() {
        try (var controller = Robolectric.buildActivity(MainActivity.class).setup()) {
            MainActivity screen = controller.get();
            View root = screen.findViewById(android.R.id.content);
            text(root, "▶  Watch a shared video").performClick();
            AlertDialog dialog = ShadowAlertDialog.getLatestAlertDialog();
            assertNotNull(dialog);
            View form = dialog.getWindow().getDecorView();
            input(form, "http://192.168.1.5:8000/watch/…").setText("http://192.168.1.5:8000/watch/abc123");
            dialog.getButton(AlertDialog.BUTTON_POSITIVE).performClick();
            Intent opened = shadowOf(screen).getNextStartedActivity();
            assertEquals(Intent.ACTION_VIEW, opened.getAction());
            assertEquals("http://192.168.1.5:8000/watch/abc123", opened.getDataString());
            assertTrue(screen.getSharedPreferences("studio_endpoint_addresses", 0).getAll().isEmpty());
        }
    }

    @Test public void studioInBrowserRemembersTheAddressAndOpensIt() {
        try (var controller = Robolectric.buildActivity(MainActivity.class).setup()) {
            MainActivity screen = controller.get();
            View root = screen.findViewById(android.R.id.content);
            text(root, "Open Makia in my browser").performClick();
            AlertDialog dialog = ShadowAlertDialog.getLatestAlertDialog();
            assertNotNull(dialog);
            View form = dialog.getWindow().getDecorView();
            input(form, "http://192.168.1.5:8000").setText("192.168.1.5:8000");
            dialog.getButton(AlertDialog.BUTTON_POSITIVE).performClick();
            Intent opened = shadowOf(screen).getNextStartedActivity();
            assertEquals(Intent.ACTION_VIEW, opened.getAction());
            assertEquals("http://192.168.1.5:8000", opened.getDataString());
            assertEquals("http://192.168.1.5:8000",
                    screen.getSharedPreferences("studio_endpoint_addresses", 0).getString("browser_address", ""));
        }
    }

    private static void choose(View button, int item) {
        button.performClick();
        shadowOf(ShadowAlertDialog.getLatestAlertDialog()).clickOnItem(item);
    }

    private static void render(View v, String name) throws java.io.IOException {
        String directory = System.getenv("POCKET_SCREEN_DIR");
        if (directory == null) return;
        int width = 390, height = 840;
        v.measure(View.MeasureSpec.makeMeasureSpec(width, View.MeasureSpec.EXACTLY),
                View.MeasureSpec.makeMeasureSpec(height, View.MeasureSpec.EXACTLY));
        v.layout(0, 0, width, height);
        shadowOf(android.os.Looper.getMainLooper()).idleFor(java.time.Duration.ofMillis(400));
        android.graphics.Bitmap image = android.graphics.Bitmap.createBitmap(width, height, android.graphics.Bitmap.Config.ARGB_8888);
        v.draw(new android.graphics.Canvas(image));
        java.nio.file.Path output = java.nio.file.Path.of(directory); java.nio.file.Files.createDirectories(output);
        try (var stream = java.nio.file.Files.newOutputStream(output.resolve(name))) {
            assertTrue(image.compress(android.graphics.Bitmap.CompressFormat.PNG, 100, stream));
        } finally { image.recycle(); }
    }

    @Test public void restoresGrantedDraftOnColdLaunchAndClearRevokesOnlyItsGrant() throws Exception {
        android.net.Uri source = android.net.Uri.parse("content://test.documents/video/one");
        android.net.Uri other = android.net.Uri.parse("content://test.documents/video/other");
        var app = org.robolectric.RuntimeEnvironment.getApplication();
        var prefs = app.getSharedPreferences(LocalDraft.PREFS, 0);
        var file = java.io.File.createTempFile("synthetic-clip", ".mp4", app.getCacheDir());
        java.nio.file.Files.write(file.toPath(), new byte[]{1, 2, 3});
        var provider = new android.content.ContentProvider() {
            @Override public boolean onCreate() { return true; }
            @Override public String getType(android.net.Uri uri) { return "video/mp4"; }
            @Override public android.database.Cursor query(android.net.Uri uri, String[] columns, String where, String[] args, String order) { return null; }
            @Override public android.net.Uri insert(android.net.Uri uri, android.content.ContentValues values) { return null; }
            @Override public int delete(android.net.Uri uri, String where, String[] args) { return 0; }
            @Override public int update(android.net.Uri uri, android.content.ContentValues values, String where, String[] args) { return 0; }
            @Override public android.os.ParcelFileDescriptor openFile(android.net.Uri uri, String mode) throws java.io.FileNotFoundException {
                return android.os.ParcelFileDescriptor.open(file, android.os.ParcelFileDescriptor.MODE_READ_ONLY);
            }
        };
        var providerInfo = new android.content.pm.ProviderInfo();
        providerInfo.authority = source.getAuthority(); providerInfo.exported = true;
        provider.attachInfo(app, providerInfo);
        org.robolectric.shadows.ShadowContentResolver.registerProviderInternal(source.getAuthority(), provider);
        app.getContentResolver().takePersistableUriPermission(source, Intent.FLAG_GRANT_READ_URI_PERMISSION);
        app.getContentResolver().takePersistableUriPermission(other, Intent.FLAG_GRANT_READ_URI_PERMISSION);
        new LocalDraft(source, 750, 5300, 2200, true, 2, 90).save(prefs);
        try (var controller = Robolectric.buildActivity(MainActivity.class).setup()) {
            MainActivity screen = controller.get();
            View root = screen.findViewById(android.R.id.content);
            assertNotNull(text(root, "Local draft restored"));
            assertNotNull(text(root, "Muted"));
            assertNotNull(text(root, "1.5× speed"));
            assertNotNull(text(root, "Rotate 90°"));
            assertNotNull(text(root, "Clear draft"));
            assertEquals(750L, LocalDraft.read(prefs).start());
            assertEquals(5300L, LocalDraft.read(prefs).end());
            // A restored clip can be trimmed and its finish button routes to connecting — it is never dead.
            assertTrue(text(root, "Connect your computer to render").isEnabled());
            text(root, "Clear draft").performClick();
            ShadowAlertDialog.getLatestAlertDialog().getButton(AlertDialog.BUTTON_POSITIVE).performClick();
            shadowOf(android.os.Looper.getMainLooper()).idle();
            assertNull(LocalDraft.read(prefs));
            assertEquals(View.VISIBLE, text(root, screen.getString(R.string.studio_import_video)).getVisibility());
            var permissions = screen.getContentResolver().getPersistedUriPermissions();
            assertFalse(permissions.stream().anyMatch(grant -> grant.getUri().equals(source)));
            assertTrue(permissions.stream().anyMatch(grant -> grant.getUri().equals(other)));
            assertTrue(file.exists());
        } finally { java.nio.file.Files.deleteIfExists(file.toPath()); }
    }

    @Test public void revokedDraftIsExplainedAndNeverSubmitsAClip() {
        var app = org.robolectric.RuntimeEnvironment.getApplication();
        var prefs = app.getSharedPreferences(LocalDraft.PREFS, 0);
        new LocalDraft(android.net.Uri.parse("content://test.documents/revoked"), 10, 20, 12, false, 1, 0).save(prefs);
        try (var controller = Robolectric.buildActivity(MainActivity.class).setup()) {
            MainActivity screen = controller.get();
            View root = screen.findViewById(android.R.id.content);
            assertNotNull(text(root, "The draft clip is unavailable. Import it again to start a new cut."));
            assertFalse(text(root, "Connect your computer to render").isEnabled());
            assertNull(LocalDraft.source("file:///etc/passwd"));
            assertNull(LocalDraft.source("https://example.test/clip.mp4"));
            assertEquals(java.util.Set.of("source", "start", "end", "playhead", "mute", "speed", "rotation"), prefs.getAll().keySet());
        }
    }

    @Test @org.robolectric.annotation.GraphicsMode(org.robolectric.annotation.GraphicsMode.Mode.NATIVE)
    @Config(sdk = 35, qualifiers = "w390dp-h840dp-night-mdpi")
    public void controlRoomIsAvailableBeforePairingButChatAndEditAreGated() throws Exception {
        try (var controller = Robolectric.buildActivity(MainActivity.class).setup()) {
            var screen = controller.get();
            var root = screen.findViewById(android.R.id.content);
            assertFalse(screen.editingReady());
            assertNotNull(text(root, "Tap here to connect your computer"));
            assertFalse(text(root, "Connect your computer to render").isEnabled());
            text(root, "Control room").performClick();
            var panel = ShadowAlertDialog.getLatestAlertDialog();
            assertNotNull(panel);
            View panelRoot = panel.getWindow().getDecorView();
            assertFalse(text(panelRoot, "Ask assistant").isEnabled());
            assertTrue(text(root, screen.getString(R.string.studio_import_video)).isEnabled());
            render(panelRoot, "Makia-Auto-Video-Mobile-Control-Room.png");
            text(panelRoot, "On phone").performClick();
            assertFalse(screen.hostSelected());
            assertFalse(screen.editingReady());
            assertFalse(text(panelRoot, "Suggest highlight").isEnabled());
        }
    }

    @Test @org.robolectric.annotation.GraphicsMode(org.robolectric.annotation.GraphicsMode.Mode.NATIVE)
    @Config(sdk = 35, qualifiers = "w390dp-h840dp-night-mdpi")
    public void autoEditOffersPairingButNeverStartsAnUnpairedJob() throws Exception {
        try (var controller = Robolectric.buildActivity(MainActivity.class).setup()) {
            var screen = controller.get();
            var root = screen.findViewById(android.R.id.content);
            text(root, "Auto Edit on Studio").performClick();
            var panel = ShadowAlertDialog.getLatestAlertDialog();
            assertNotNull(panel);
            var body = panel.getWindow().getDecorView();
            assertNotNull(text(body, "Pair Studio host"));
            assertNull(text(body, "Upload and prepare"));
            render(body, "Makia-Auto-Edit-Entry-simulated.png");
            panel.dismiss();
            screen.selectPhone(true);
            text(root, "Auto Edit on Studio").performClick();
            body = ShadowAlertDialog.getLatestAlertDialog().getWindow().getDecorView();
            assertNotNull(text(body, "Switch to Studio host"));
            assertNull(text(body, "Upload and prepare"));
        }
    }

    private static View text(View current, String label) {
        if (current instanceof TextView && label.contentEquals(((TextView) current).getText())) return current;
        if (current instanceof ViewGroup) {
            ViewGroup group = (ViewGroup) current;
            for (int i = 0; i < group.getChildCount(); i++) {
                View found = text(group.getChildAt(i), label);
                if (found != null) return found;
            }
        }
        return null;
    }
    private static EditText input(View current, String hint) {
        if (current instanceof EditText && hint.contentEquals(((EditText) current).getHint())) return (EditText) current;
        if (current instanceof ViewGroup) {
            ViewGroup group = (ViewGroup) current;
            for (int i = 0; i < group.getChildCount(); i++) {
                EditText found = input(group.getChildAt(i), hint);
                if (found != null) return found;
            }
        }
        return null;
    }
}
