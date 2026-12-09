from __future__ import annotations

import streamlit as st

_HTML = """<div class="browser-storage-bridge" aria-hidden="true"></div>"""

_CSS = """
.browser-storage-bridge { display: none; height: 0; overflow: hidden; }
"""

_JS = r"""
export default function(component) {
  const { data, setTriggerValue } = component;
  if (!window.__queryTimeCopyShortcutGuard) {
    window.addEventListener('keydown', event => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'c') {
        event.stopImmediatePropagation();
      }
    }, true);
    window.__queryTimeCopyShortcutGuard = true;
  }
  const storageKey = data.storage_key;
  if (data.mode === 'load') {
    const loadMarker = `__queryTimeStorageLoaded:${storageKey}`;
    if (window[loadMarker]) return;
    window[loadMarker] = true;
    let value = { version: 1, inputs: {}, materials: [], last_result: null };
    try {
      const stored = window.localStorage.getItem(storageKey);
      if (stored) value = JSON.parse(stored);
    } catch (error) {
      value = { version: 1, inputs: {}, materials: [], last_result: null };
    }
    setTriggerValue('loaded', value);
    return;
  }
  try {
    window.localStorage.setItem(storageKey, JSON.stringify(data.value));
  } catch (error) {
    // Keep the app usable when browser storage is unavailable or full.
  }
}
"""

_BROWSER_STORAGE = st.components.v2.component(
    "query_time_story_material_storage",
    html=_HTML,
    css=_CSS,
    js=_JS,
)


def load_browser_state(storage_key: str):
    return _BROWSER_STORAGE(
        data={"mode": "load", "storage_key": storage_key},
        key="story-material-browser-storage",
        height=0,
        on_loaded_change=lambda: None,
    )


def save_browser_state(storage_key: str, value: dict):
    return _BROWSER_STORAGE(
        data={"mode": "save", "storage_key": storage_key, "value": value},
        key="story-material-browser-storage",
        height=0,
        on_loaded_change=lambda: None,
    )
