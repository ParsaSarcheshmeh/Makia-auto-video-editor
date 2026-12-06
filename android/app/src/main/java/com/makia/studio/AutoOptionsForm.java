package com.makia.studio;

import android.app.AlertDialog;
import android.text.Editable;
import android.text.InputType;
import android.text.TextWatcher;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Switch;
import android.widget.TextView;
import org.json.JSONArray;
import org.json.JSONObject;

import java.util.LinkedHashMap;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;

/** Native editor for the bounded primitive options admitted by the host schema. */
final class AutoOptionsForm {
    record Choice(String title, Object value) {}
    record Field(String key, String label, String group, String kind, Object initial,
                 double min, double max, double step, List<Choice> choices,
                 String requiresKey, Object requiresValue, String help) {}
    record Schema(List<Field> fields, List<String> unavailable) {}

    private final MainActivity host;
    private final Schema schema;
    private final Consumer<JSONObject> submit;
    private final Map<String, Object> values = new LinkedHashMap<>();
    private final Map<String, Field> fields = new LinkedHashMap<>();
    private final Map<String, View> panels = new LinkedHashMap<>();
    private final Map<String, EditText> inputs = new LinkedHashMap<>();

    AutoOptionsForm(MainActivity host, Schema schema, JSONObject previous, Consumer<JSONObject> submit) {
        this.host = host; this.schema = schema; this.submit = submit;
        for (Field field : schema.fields()) {
            fields.put(field.key(), field);
            Object saved = previous.opt(field.key());
            values.put(field.key(), valid(field, saved) ? saved : field.initial());
        }
    }

    static Schema parse(JSONObject doc) throws java.io.IOException {
        if (!(doc.opt("schema") instanceof Number version) || version.doubleValue() != 1)
            throw new java.io.IOException("Unsupported Auto Edit settings schema.");
        JSONArray controls = doc.optJSONArray("controls");
        if (controls == null || controls.length() > 112) throw new java.io.IOException("Invalid Studio settings schema.");
        Map<String, Field> accepted = new LinkedHashMap<>();
        for (int i = 0; i < controls.length(); i++) {
            JSONObject item = controls.optJSONObject(i);
            if (item == null) continue;
            String key = item.optString("key"), kind = item.optString("kind");
            if (!key.matches("[a-z][a-z0-9_.]{0,63}") || !kind.matches("boolean|enum|number|integer|color")
                    || accepted.containsKey(key)) continue;
            double min = item.optDouble("min", 0), max = item.optDouble("max", 0), step = item.optDouble("step", 0);
            if (!Double.isFinite(min) || !Double.isFinite(max) || !Double.isFinite(step) ||
                    min > max || step < 0 || Math.max(Math.abs(min), Math.abs(max)) > 1_000_000) continue;
            List<Choice> choices = new ArrayList<>();
            JSONArray supported = item.optJSONArray("choices");
            if (supported != null) for (int j = 0; j < Math.min(30, supported.length()); j++) {
                JSONObject choice = supported.optJSONObject(j);
                if (choice == null || !primitive(choice.opt("value"))) continue;
                Object value = choice.opt("value");
                choices.add(new Choice(text(choice.optString("label", String.valueOf(value)), 80), value));
            }
            JSONObject requires = item.optJSONObject("requires");
            String requiresKey = requires == null ? "" : requires.optString("key");
            Object requiresValue = requires == null ? null : requires.opt("value");
            if (requires != null && (!requiresKey.matches("[a-z][a-z0-9_.]{0,63}") || !primitive(requiresValue))) continue;
            Field field = new Field(key, text(item.optString("label", key), 90),
                    text(item.optString("group", "Studio settings"), 80), kind, item.opt("default"),
                    min, max, step, Collections.unmodifiableList(choices), requiresKey, requiresValue,
                    text(item.optString("help"), 160));
            if (valid(field, field.initial())) accepted.put(key, field);
        }
        List<String> unavailable = new ArrayList<>();
        JSONArray omitted = doc.optJSONArray("unavailable");
        if (omitted != null) for (int i = 0; i < Math.min(40, omitted.length()); i++) {
            JSONObject item = omitted.optJSONObject(i);
            if (item == null || item.optString("label").isEmpty()) continue;
            unavailable.add(text(item.optString("label"), 90) + " · " + text(item.optString("reason"), 150));
        }
        if (accepted.isEmpty()) throw new java.io.IOException("Studio provided no compatible settings.");
        return new Schema(new ArrayList<>(accepted.values()), unavailable);
    }

    void show() {
        ScrollView scroll = new ScrollView(host);
        LinearLayout column = host.column(); column.setPadding(host.dp(19), host.dp(5), host.dp(19), host.dp(14));
        scroll.addView(column);
        Map<String, LinearLayout> groups = new LinkedHashMap<>();
        for (Field field : schema.fields()) {
            LinearLayout section = groups.get(field.group());
            if (section == null) {
                section = host.card(12); groups.put(field.group(), section);
                section.addView(host.text(field.group(), 15, MainActivity.VIOLET, true));
                host.add(column, section, 9);
            }
            LinearLayout panel = host.column();
            panels.put(field.key(), panel);
            host.add(section, panel, 6);
            draw(panel, field);
        }
        if (!schema.unavailable().isEmpty()) {
            LinearLayout notes = host.card(12);
            notes.addView(host.text("Not offered by this host", 15, MainActivity.VIOLET, true));
            for (String item : schema.unavailable())
                host.add(notes, host.text(item, 12, MainActivity.SOFT, false), 4);
            host.add(column, notes, 9);
        }
        refreshDependencies();
        AlertDialog dialog = new AlertDialog.Builder(host.dialogContext()).setTitle("Studio settings")
                .setView(scroll).setNegativeButton(android.R.string.cancel, null)
                .setPositiveButton("Save settings", null).create();
        dialog.show();
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v -> {
            for (Map.Entry<String, EditText> input : inputs.entrySet()) {
                Field field = fields.get(input.getKey());
                if (available(field) && !valid(field, values.get(field.key()))) {
                    input.getValue().setError(field.kind().equals("color") ? "Enter #RRGGBB" :
                            "Enter a value from " + field.min() + " to " + field.max());
                    input.getValue().requestFocus(); return;
                }
            }
            JSONObject selections = new JSONObject();
            try {
                for (Field field : schema.fields()) {
                    Object selected = values.get(field.key());
                    if (available(field) && valid(field, selected) && !same(field.initial(), selected))
                        selections.put(field.key(), selected);
                }
            } catch (Exception invalid) { return; }
            submit.accept(selections);
            dialog.dismiss();
        });
    }

    private void draw(LinearLayout panel, Field field) {
        Object value = values.get(field.key());
        if (field.kind().equals("boolean")) {
            Switch toggle = new Switch(host.dialogContext());
            toggle.setText(field.label()); toggle.setChecked(Boolean.TRUE.equals(value)); toggle.setMinimumHeight(host.dp(48));
            toggle.setOnCheckedChangeListener((view, enabled) -> {
                values.put(field.key(), enabled); refreshDependencies();
            });
            host.add(panel, toggle, 0);
        } else if (field.kind().equals("enum")) {
            Button picker = host.button(field.label() + " · " + choiceTitle(field, value), false);
            picker.setOnClickListener(v -> {
                CharSequence[] labels = new CharSequence[field.choices().size()];
                int selected = -1;
                for (int i = 0; i < labels.length; i++) {
                    Choice option = field.choices().get(i); labels[i] = option.title();
                    if (same(option.value(), values.get(field.key()))) selected = i;
                }
                new AlertDialog.Builder(host.dialogContext()).setTitle(field.label())
                        .setSingleChoiceItems(labels, selected, (d, index) -> {
                            Choice option = field.choices().get(index); values.put(field.key(), option.value());
                            picker.setText(host.getString(R.string.auto_setting_named, field.label(), option.title()));
                            refreshDependencies(); d.dismiss();
                        }).setNegativeButton(android.R.string.cancel, null).show();
            });
            host.add(panel, picker, 0);
        } else {
            TextView label = host.text(field.label(), 13, MainActivity.INK, true);
            host.add(panel, label, 0);
            EditText input = host.edit(field.kind().equals("color") ? "#RRGGBB" :
                    field.min() + "–" + field.max(), false);
            input.setId(View.generateViewId()); label.setLabelFor(input.getId());
            if (!field.kind().equals("color"))
                input.setInputType(InputType.TYPE_CLASS_NUMBER | InputType.TYPE_NUMBER_FLAG_SIGNED |
                        (field.kind().equals("integer") ? 0 : InputType.TYPE_NUMBER_FLAG_DECIMAL));
            else input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
            input.setFilters(new android.text.InputFilter[]{new android.text.InputFilter.LengthFilter(18)});
            input.setText(String.valueOf(value));
            inputs.put(field.key(), input);
            input.addTextChangedListener(new TextWatcher() {
                @Override public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
                @Override public void onTextChanged(CharSequence s, int start, int before, int count) {}
                @Override public void afterTextChanged(Editable value) {
                    Object parsed = value.toString().trim();
                    if (!field.kind().equals("color")) {
                        try {
                            if (field.kind().equals("integer")) parsed = Integer.valueOf(parsed.toString());
                            else parsed = Double.valueOf(parsed.toString().replace(',', '.'));
                        } catch (NumberFormatException malformed) { parsed = null; }
                    }
                    values.put(field.key(), parsed); refreshDependencies();
                }
            });
            host.add(panel, input, 3);
        }
        if (!field.help().isEmpty()) host.add(panel, host.text(field.help(), 11, MainActivity.SOFT, false), 2);
    }

    private void refreshDependencies() {
        for (Field field : schema.fields()) {
            View panel = panels.get(field.key());
            if (panel != null) panel.setVisibility(available(field) ? View.VISIBLE : View.GONE);
        }
    }

    private boolean available(Field field) {
        Field cursor = field;
        for (int depth = 0; depth <= fields.size(); depth++) {
            if (cursor.requiresKey().isEmpty()) return true;
            if (!same(cursor.requiresValue(), values.get(cursor.requiresKey()))) return false;
            cursor = fields.get(cursor.requiresKey());
            if (cursor == null) return false;
        }
        return false;
    }

    private static String choiceTitle(Field field, Object value) {
        for (Choice choice : field.choices()) if (same(choice.value(), value)) return choice.title();
        return field.label();
    }

    private static boolean same(Object a, Object b) {
        if (a instanceof Number x && b instanceof Number y) return x.doubleValue() == y.doubleValue();
        return a != null && a.equals(b);
    }

    private static boolean primitive(Object value) {
        return value instanceof Boolean || value instanceof String text && text.length() <= 80 ||
                value instanceof Number number && Double.isFinite(number.doubleValue());
    }

    static boolean valid(Field field, Object value) {
        return switch (field.kind()) {
            case "boolean" -> value instanceof Boolean;
            case "enum" -> field.choices().stream().anyMatch(choice -> same(choice.value(), value));
            case "color" -> value instanceof String color && color.matches("#[0-9a-fA-F]{6}");
            default -> value instanceof Number numeric && Double.isFinite(numeric.doubleValue()) &&
                    numeric.doubleValue() >= field.min() && numeric.doubleValue() <= field.max() &&
                    (!field.kind().equals("integer") || Math.rint(numeric.doubleValue()) == numeric.doubleValue());
        };
    }

    private static String text(String value, int cap) { return value.length() <= cap ? value : value.substring(0, cap); }
}
