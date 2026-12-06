package com.makia.studio;

import org.json.JSONObject;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.robolectric.RobolectricTestRunner;
import org.robolectric.annotation.Config;
import static org.junit.Assert.*;

@RunWith(RobolectricTestRunner.class)
@Config(sdk = 35)
public class AutoOptionsFormTest {
    @Test public void acceptsTypedOptionsAndRejectsMalformedFields() throws Exception {
        JSONObject schema = new JSONObject("""
            {"schema":1,"controls":[
              {"key":"quality","label":"Quality","group":"Video","kind":"enum","default":"standard",
               "choices":[{"value":"standard","label":"Standard"},{"value":"high","label":"High"}]},
              {"key":"light.exposure","label":"Exposure","group":"Light","kind":"number","min":0,"max":2,
               "step":0.1,"default":1,"requires":{"key":"relight","value":"custom"}},
              {"key":"tone","label":"Tone","kind":"color","default":"#FF1133"},
              {"key":"../../desktop","kind":"boolean","default":true}],
             "unavailable":[{"key":"face","label":"Face tracking","reason":"Host model required"}]}
            """);
        var parsed = AutoOptionsForm.parse(schema);
        assertEquals(3, parsed.fields().size());
        assertEquals("relight", parsed.fields().get(1).requiresKey());
        assertTrue(AutoOptionsForm.valid(parsed.fields().get(0), "high"));
        assertFalse(AutoOptionsForm.valid(parsed.fields().get(0), "arbitrary"));
        assertFalse(AutoOptionsForm.valid(parsed.fields().get(1), Double.NaN));
        assertFalse(AutoOptionsForm.valid(parsed.fields().get(1), 2.01));
        assertTrue(AutoOptionsForm.valid(parsed.fields().get(2), "#ff0011"));
        assertFalse(AutoOptionsForm.valid(parsed.fields().get(2), "red"));
        assertThrows(java.io.IOException.class, () -> AutoOptionsForm.parse(new JSONObject().put("schema", 2)));
    }
}
