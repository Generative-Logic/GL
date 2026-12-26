# Generative Logic: A deterministic reasoning and knowledge generation engine.
# Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
# Licensed under the Business Source License 1.1 — see the LICENSE file.
# Production use requires a commercial license — see https://generative-logic.com/license.
# Contributions require CLA — see CONTRIBUTING.md.

"""Page-local common-notation definitions opened by a right click."""
import json
import re


_COMMON_DEF_PATTERN = re.compile(r'data-common-definition="([0-9a-f]+)"')


def embed_common_definitions(page, definitions):
    """
    @brief Embed only the common-definition popup payloads used by one page.

    @details Definitions are already rendered with the hovered application's
    actual arguments. Payloads referenced inside a displayed title are included
    too. JSON is escaped against script termination without altering formulas.

    @param page Complete generated HTML page.
    @param definitions Stable popup identifier to rendered title/body records.
    @return Page with one local JSON payload before its closing body tag.
    @invariant Every annotated compact has its own available definition.
    """
    pending = list(dict.fromkeys(_COMMON_DEF_PATTERN.findall(page)))
    if not pending:
        return page
    selected = {}
    while pending:
        key = pending.pop()
        if key in selected:
            continue
        assert key in definitions, f'Common definition payload missing: {key}'
        selected[key] = definitions[key]
        pending.extend(_COMMON_DEF_PATTERN.findall(definitions[key]['title'] + definitions[key]['body']))
    assert page.count('</body>') == 1
    payload = json.dumps(selected, ensure_ascii=False).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    return page.replace('</body>', f'<script>window.GL_COMMON_DEFINITIONS = {payload};</script></body>')


SCRIPT = r'''<style>
.common-compact { cursor: context-menu; }
#common-definition-popup { width:min(56rem,calc(100vw - 2rem)); max-width:calc(100vw - 2rem); max-height:80vh; box-sizing:border-box; overflow:auto; border:1px solid var(--gl-rule-strong); border-radius:.8rem; background:var(--gl-surface); color:var(--gl-text); padding:1.25rem; }
#common-definition-popup::backdrop { background:#0006; }
#common-definition-popup .definition-actions { display:flex; justify-content:space-between; align-items:center; gap:1rem; }
#common-definition-popup .definition-formula { margin:1rem 0; overflow:auto; padding:.3rem; }
#common-definition-popup button { cursor:pointer; font:inherit; }
</style><script>
document.addEventListener('contextmenu', function(event) {
  const compact = event.target.closest('.common-compact[data-common-definition]');
  if (!compact) return;
  event.preventDefault();
  const definition = window.GL_COMMON_DEFINITIONS[compact.dataset.commonDefinition];
  if (!definition) throw new Error('Missing common definition for ' + compact.dataset.commonDefinition);
  let dialog = document.getElementById('common-definition-popup');
  if (!dialog) {
    dialog = document.createElement('dialog');
    dialog.id = 'common-definition-popup';
    dialog.setAttribute('aria-label', 'Expanded definition');
    document.body.appendChild(dialog);
    dialog.addEventListener('click', function(e) { if (e.target === dialog) {const r=dialog.getBoundingClientRect(); if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom) dialog.close();} });
  }
  dialog.innerHTML = '<div class="definition-actions"><strong>Definition</strong><button type="button">Close</button></div>'
    + '<div class="definition-formula readable-grey">' + definition.title + '</div>'
    + '<div class="reader-label">Means:</div><div class="definition-formula readable-grey">' + definition.body + '</div>';
  dialog.querySelector('button').onclick = function() { dialog.close(); };
  if (!dialog.open) dialog.showModal();
  dialog.querySelector('button').focus();
});
</script>'''
